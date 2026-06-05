#!/usr/bin/env python3
import argparse
import ast
import warnings
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import namelist
from genesis import genesis as genesis_core
from thermo import calc_thermo
from track import env_wind


COMPONENTS = ("nu", "mu", "rho", "sigma", "tcgp")
SPATIAL_MEAN_RAW_COMPONENTS = ("nu", "mu", "rho", "sigma", "tcgp")
SPATIAL_MEAN_WEIGHTED_COMPONENTS = ("nu_weighted", "mu_weighted", "rho_weighted", "sigma_weighted", "tcgp_weighted")
SPATIAL_MEAN_PAIRS = {"nu": "nu_weighted", "mu": "mu_weighted", "rho": "rho_weighted", "sigma": "sigma_weighted", "tcgp": "tcgp_weighted"}
MONTHLY_SPATIAL_COMPONENTS = COMPONENTS + ("nu_weighted", "mu_weighted", "rho_weighted", "sigma_weighted", "tcgp_weighted")
MONTHLY_SPATIAL_PAIRS = {"nu": "nu_weighted", "mu": "mu_weighted", "rho": "rho_weighted", "sigma": "sigma_weighted", "tcgp": "tcgp_weighted"}
MONTHLY_REGIONS = (
    ("region_100E_130E_20S_5S", 100.0, 130.0, -20.0, -5.0),
    ("region_130E_160E_20S_5S", 130.0, 160.0, -20.0, -5.0),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose spatial distributions and monthly variability of "
            "nu, mu, rho, sigma, and tcgp using the current namelist weights."
        )
    )
    parser.add_argument(
        "--thermo",
        default=calc_thermo.get_fn_thermo(),
        help="Thermodynamic NetCDF containing vmax and rh_mid.",
    )
    parser.add_argument(
        "--env-wind",
        default=env_wind.get_env_wnd_fn(),
        help="Monthly environmental-wind NetCDF used to derive xi and shear.",
    )
    parser.add_argument(
        "--outdir",
        default=str(Path(namelist.output_directory) / namelist.exp_name / "tcgp_component_diagnostics"),
        help="Directory for output plots and NetCDF.",
    )
    parser.add_argument(
        "--lat-min",
        type=float,
        default=-45.0,
        help="Minimum latitude used for the domain-average monthly cycle.",
    )
    parser.add_argument(
        "--lat-max",
        type=float,
        default=-3.0,
        help="Maximum latitude used for the domain-average monthly cycle.",
    )
    parser.add_argument(
        "--plot-lat-min",
        type=float,
        default=-50.0,
        help="Minimum latitude shown in spatial PNGs.",
    )
    parser.add_argument(
        "--plot-lat-max",
        type=float,
        default=0.0,
        help="Maximum latitude shown in spatial PNGs.",
    )
    parser.add_argument(
        "--plot-lon-min",
        type=float,
        default=90.0,
        help="Minimum longitude shown in spatial PNGs.",
    )
    parser.add_argument(
        "--plot-lon-max",
        type=float,
        default=180.0,
        help="Maximum longitude shown in spatial PNGs.",
    )
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="Skip the SH land mask and use only the latitude band for the monthly-cycle average.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Only write NetCDF diagnostics and skip plot generation.",
    )
    parser.add_argument(
        "--with-cartopy-features",
        action="store_true",
        help="Draw coastlines and borders. Leave off on network-isolated compute nodes.",
    )
    parser.add_argument("--w-nu", type=float, default=float(namelist.tcgp_weights["nu"]), help="Custom exponent for nu in tcgp.")
    parser.add_argument("--w-mu", type=float, default=float(namelist.tcgp_weights["mu"]), help="Custom exponent for mu in tcgp.")
    parser.add_argument("--w-rho", type=float, default=float(namelist.tcgp_weights["rho"]), help="Custom exponent for rho in tcgp.")
    parser.add_argument("--w-sigma", type=float, default=float(namelist.tcgp_weights["sigma"]), help="Custom exponent for sigma in tcgp.")
    parser.add_argument(
        "--tcgp-weight-scale",
        type=float,
        default=float(getattr(namelist, "tcgp_weight_scale", 1.0)),
        help="Overall multiplicative scale applied to weighted tcgp.",
    )
    return parser.parse_args()


def _import_plot_libs():
    try:
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return None, None, None, None

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ModuleNotFoundError:
        ccrs = None
        cfeature = None

    return plt, ccrs, cfeature, mcolors


def _standardize_latlon(obj):
    rename = {}
    if "latitude" in obj.dims or "latitude" in obj.coords:
        rename["latitude"] = "lat"
    if "longitude" in obj.dims or "longitude" in obj.coords:
        rename["longitude"] = "lon"
    return obj.rename(rename) if rename else obj


def _normalise_time_like_genesis(da):
    if "time" not in da.coords:
        return da

    da = da.copy()
    t = da["time"].values
    if np.issubdtype(t.dtype, np.datetime64):
        import pandas as pd

        ti = pd.DatetimeIndex(t)
        new_t = pd.to_datetime(
            {"year": ti.year, "month": ti.month, "day": np.full(len(ti), 15, dtype=int)},
            utc=False,
        ).values.astype("datetime64[ns]")
        return da.assign_coords(time=new_t)

    new_t = []
    for x in t:
        try:
            new_t.append(x.replace(day=15, hour=0, minute=0, second=0, microsecond=0))
        except Exception:
            new_t.append(x)
    return da.assign_coords(time=np.array(new_t, dtype=object))


def _resolve_mask(no_mask):
    if no_mask:
        return None

    mask_path = REPO_ROOT / "land" / "SH.nc"
    if not mask_path.exists():
        return None

    ds_mask = xr.open_dataset(mask_path)
    try:
        return _standardize_latlon(ds_mask["basin"]).astype(float).load()
    finally:
        ds_mask.close()


def _build_domain_mask(reference, lat_min, lat_max, basin_mask):
    lat_band = (reference["lat"] >= lat_min) & (reference["lat"] <= lat_max)
    lat_band = lat_band.broadcast_like(reference.isel(time=0, drop=True))

    if basin_mask is None:
        return lat_band

    interp_mask = basin_mask.interp(lat=reference["lat"], lon=reference["lon"], method="nearest")
    interp_mask = interp_mask.fillna(0).astype(bool)
    return interp_mask & lat_band


def _area_mean(da, domain_mask):
    weights = xr.DataArray(
        np.cos(np.deg2rad(da["lat"])),
        coords={"lat": da["lat"]},
        dims=("lat",),
    ).broadcast_like(da.isel(time=0, drop=True))
    masked_weights = weights.where(domain_mask, 0.0)
    denom = masked_weights.sum(dim=("lat", "lon"))
    return ((da.where(domain_mask) * masked_weights).sum(dim=("lat", "lon"))) / denom


def _region_mask(reference, lon_min, lon_max, lat_min, lat_max):
    lon = reference["lon"]
    lat = reference["lat"]
    lon_mask = (lon >= lon_min) & (lon <= lon_max)
    lat_mask = (lat >= lat_min) & (lat <= lat_max)
    return lon_mask.broadcast_like(reference.isel(time=0, drop=True)) & lat_mask.broadcast_like(reference.isel(time=0, drop=True))


def build_monthly_region_dataset(ds):
    monthly = {}
    for region_name, lon_min, lon_max, lat_min, lat_max in MONTHLY_REGIONS:
        mask = _region_mask(ds["tcgp"], lon_min, lon_max, lat_min, lat_max)
        for name in MONTHLY_SPATIAL_COMPONENTS:
            key = f"{region_name}_{name}"
            monthly[key] = _area_mean(ds[name], mask).groupby("time.month").mean().sel(month=np.arange(1, 13))
    return xr.Dataset(monthly)


def build_weighted_monthly_region_dataset(ds):
    weights = ast.literal_eval(ds.attrs["tcgp_weights"])

    weighted_ds = xr.Dataset(
        {
            "nu_weighted": ds["nu"] ** weights["nu"],
            "mu_weighted": ds["mu"] ** weights["mu"],
            "rho_weighted": ds["rho"] ** weights["rho"],
            "sigma_weighted": ds["sigma"] ** weights["sigma"],
            "tcgp_weighted": ds["tcgp_weighted"],
        }
    )
    weighted_monthly = {}
    for region_name, lon_min, lon_max, lat_min, lat_max in MONTHLY_REGIONS:
        mask = _region_mask(ds["tcgp"], lon_min, lon_max, lat_min, lat_max)
        for name in weighted_ds.data_vars:
            weighted_monthly[f"{region_name}_{name}"] = _area_mean(weighted_ds[name], mask).groupby("time.month").mean().sel(month=np.arange(1, 13))
    return xr.Dataset(weighted_monthly)


def _prepare_plot_field(field, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max):
    subset = field.sortby("lat")
    subset = subset.sel(lat=slice(plot_lat_min, plot_lat_max))
    subset = subset.sortby("lon")
    subset = subset.sel(lon=slice(plot_lon_min, plot_lon_max))
    return subset


def _positive_plot_style(field, mcolors, vmin=None, vmax=None):
    arr = np.asarray(field)
    pos = arr[np.isfinite(arr) & (arr > 0)]
    if vmin is None:
        vmin = float(pos.min()) if pos.size else 1.0e-12
    if vmax is None:
        vmax = float(np.nanmax(arr)) if np.isfinite(arr).any() else vmin
    if vmax <= vmin:
        vmax = vmin * 1.01

    import matplotlib

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "viridis_white_under",
        matplotlib.colormaps["viridis"](np.linspace(0, 1, 256)),
    )
    cmap.set_under("white")
    cmap.set_bad("white")
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=False)
    return cmap, norm, vmin, vmax


def _hemisphere_summer_mean(field):
    if "time" not in field.coords:
        return field

    nh = field.where(field["lat"] >= 0)
    sh = field.where(field["lat"] < 0)

    nh_mean = nh.where(nh["time"].dt.month.isin([6, 7, 8]), drop=True).mean(dim="time", skipna=True)
    sh_mean = sh.where(sh["time"].dt.month.isin([12, 1, 2]), drop=True).mean(dim="time", skipna=True)
    return xr.where(np.isnan(sh_mean), nh_mean, sh_mean)


def _apply_sh_monthly_scale(tcgp):
    month_scales = getattr(namelist, "tcgp_monthly_scale_SH", None)
    if not month_scales or "time" not in tcgp.coords:
        return tcgp
    if len(month_scales) != 12:
        raise ValueError("namelist.tcgp_monthly_scale_SH must contain 12 monthly values.")
    scale_lookup = xr.DataArray(np.asarray(month_scales, dtype=float), dims=("month",), coords={"month": np.arange(1, 13)})
    month_scale = scale_lookup.sel(month=tcgp["time"].dt.month).rename({"month": "time"})
    sh_mask = tcgp["lat"] < 0
    return tcgp * xr.where(sh_mask, month_scale, 1.0)


def _compute_weighted_tcgp(nu, mu, rho, sigma, weights, weight_scale):
    tcgp = (
        weight_scale
        * (nu ** weights["nu"])
        * (mu ** weights["mu"])
        * (rho ** weights["rho"])
        * (sigma ** weights["sigma"])
    )
    return _apply_sh_monthly_scale(tcgp).rename("tcgp")


def _compute_unweighted_tcgp(nu, mu, rho, sigma):
    tcgp = nu * mu * rho * sigma
    return _apply_sh_monthly_scale(tcgp).rename("tcgp_unweighted")


def _shared_ylim_from_arrays(arrays, pad_frac=0.05):
    vals = []
    for arr in arrays:
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        if a.size:
            vals.append(a)
    if not vals:
        return None
    all_vals = np.concatenate(vals)
    ymin = float(np.nanmin(all_vals))
    ymax = float(np.nanmax(all_vals))
    if ymax <= ymin:
        delta = 1.0 if ymax == 0 else abs(ymax) * pad_frac
        return ymin - delta, ymax + delta
    pad = (ymax - ymin) * pad_frac
    return ymin - pad, ymax + pad


def _shared_monthly_cycle_ylim(monthly_ds, weighted_monthly):
    arrays = []
    raw_names = ("nu", "mu", "rho", "sigma", "tcgp")
    weighted_names = ("nu_weighted", "mu_weighted", "rho_weighted", "sigma_weighted", "tcgp_weighted")

    for region_name, *_ in MONTHLY_REGIONS:
        for name in raw_names:
            arrays.append(monthly_ds[f"{region_name}_{name}"].data)
        for name in weighted_names:
            arrays.append(weighted_monthly[f"{region_name}_{name}"].data)

    return _shared_ylim_from_arrays(arrays)


def build_component_dataset(fn_thermo, fn_env_wind, weights, weight_scale):
    thermo = _standardize_latlon(xr.open_dataset(fn_thermo))
    wnd = _standardize_latlon(xr.open_dataset(fn_env_wind))

    xi = _standardize_latlon(genesis_core._xi(wnd))
    shear = _standardize_latlon(genesis_core._shear(wnd))
    vpot = _standardize_latlon(thermo["vmax"])

    if "rh_mid" not in thermo:
        raise KeyError(f"{fn_thermo} does not contain 'rh_mid'.")
    rh = _standardize_latlon(thermo["rh_mid"])
    if float(rh.max()) <= 1.5:
        rh = rh * 100.0

    vpot = _normalise_time_like_genesis(vpot)
    xi = _normalise_time_like_genesis(xi).reindex(time=vpot.time)
    rh = _normalise_time_like_genesis(rh).reindex(time=vpot.time)
    shear = _normalise_time_like_genesis(shear).reindex(time=vpot.time)

    nu = xr.where(((vpot / 40.0) - 1.0) < 0.0, 0.0, (vpot / 40.0) - 1.0)
    mu = xr.where(((xi / 2.0e-5) - 1.0) < 0.0, 0.0, (xi / 2.0e-5) - 1.0)
    rho = xr.where(((rh / 40.0) - 1.0) < 0.0, 0.0, (rh / 40.0) - 1.0)
    sigma = xr.where((1.0 - (shear / 20.0)) < 0.0, 0.0, 1.0 - (shear / 20.0))

    nu_weighted = (nu ** weights["nu"]).rename("nu_weighted")
    mu_weighted = (mu ** weights["mu"]).rename("mu_weighted")
    rho_weighted = (rho ** weights["rho"]).rename("rho_weighted")
    sigma_weighted = (sigma ** weights["sigma"]).rename("sigma_weighted")

    tcgp_unweighted = _compute_unweighted_tcgp(nu, mu, rho, sigma)
    tcgp_unweighted = _standardize_latlon(tcgp_unweighted).rename("tcgp_unweighted")

    tcgp_weighted = _compute_weighted_tcgp(nu, mu, rho, sigma, weights, weight_scale)
    tcgp_weighted = _standardize_latlon(tcgp_weighted).rename("tcgp_weighted")

    ds = xr.Dataset(
        {
            "nu": nu.rename("nu"),
            "mu": mu.rename("mu"),
            "rho": rho.rename("rho"),
            "sigma": sigma.rename("sigma"),
            "nu_weighted": nu_weighted,
            "mu_weighted": mu_weighted,
            "rho_weighted": rho_weighted,
            "sigma_weighted": sigma_weighted,
            "tcgp_unweighted": tcgp_unweighted,
            "tcgp": tcgp_unweighted.rename("tcgp"),
            "tcgp_weighted": tcgp_weighted,
        }
    )
    ds.attrs["tcgp_weights"] = str(dict(weights))
    ds.attrs["tcgp_weight_scale"] = str(weight_scale)
    return ds, thermo, wnd


def _make_map_axes(fig, nrows, ncols, idx, ccrs):
    if ccrs is None:
        return fig.add_subplot(nrows, ncols, idx)
    return fig.add_subplot(nrows, ncols, idx, projection=ccrs.PlateCarree())


@lru_cache(maxsize=1)
def _load_offline_land_mask():
    candidates = [
        (REPO_ROOT / "land" / "AU.nc", "basin"),
        (REPO_ROOT / "land" / "SH.nc", "basin"),
        (REPO_ROOT / "land" / "land.nc", "land"),
    ]

    for mask_path, var_name in candidates:
        if not mask_path.exists():
            continue
        ds_land = xr.open_dataset(mask_path)
        try:
            land = _standardize_latlon(ds_land[var_name]).astype(float).load()
        finally:
            ds_land.close()
        return land

    return None


def _draw_offline_land_outline(ax, ccrs, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max):
    land = _load_offline_land_mask()
    if land is None:
        return False

    land = _prepare_plot_field(land, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
    if land.sizes.get("lat", 0) == 0 or land.sizes.get("lon", 0) == 0:
        return False

    contour_kwargs = {
        "levels": [0.5],
        "colors": "black",
        "linewidths": 0.6,
        "alpha": 0.85,
        "zorder": 4,
    }
    if ccrs is None:
        ax.contour(land["lon"], land["lat"], land, **contour_kwargs)
    else:
        ax.contour(land["lon"], land["lat"], land, transform=ccrs.PlateCarree(), **contour_kwargs)
    return True


def _add_cartopy_features(ax, cfeature):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax.coastlines(linewidth=0.6)
            if cfeature is not None:
                ax.add_feature(cfeature.BORDERS, linewidth=0.3)
        return True
    except Exception as exc:
        print(f"Cartopy feature download unavailable; plotting without coastlines/borders ({exc}).")
        return False


def _draw_map(ax, field, title, ccrs, cfeature, mcolors, with_cartopy_features, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max):
    plot_field = _prepare_plot_field(field, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
    lon = plot_field["lon"]
    lat = plot_field["lat"]
    cmap, norm, _, _ = _positive_plot_style(plot_field, mcolors)
    kwargs = {"shading": "auto", "cmap": cmap, "norm": norm}

    if ccrs is None:
        pcm = ax.pcolormesh(lon, lat, plot_field, **kwargs)
        ax.set_xlim(float(lon.min()), float(lon.max()))
        ax.set_ylim(plot_lat_min, plot_lat_max)
        _draw_offline_land_outline(ax, None, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(True, alpha=0.3)
    else:
        pcm = ax.pcolormesh(lon, lat, plot_field, transform=ccrs.PlateCarree(), **kwargs)
        ax.set_extent([plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max], crs=ccrs.PlateCarree())
        drew_cartopy = False
        if with_cartopy_features:
            drew_cartopy = _add_cartopy_features(ax, cfeature)
        if not drew_cartopy:
            _draw_offline_land_outline(ax, ccrs, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5, linestyle="--")
        gl.top_labels = False
        gl.right_labels = False

    ax.set_title(title)
    return pcm


def plot_spatial_means(ds, outdir, plt, ccrs, cfeature, mcolors, with_cartopy_features, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max):
    seasonal_fields = {name: _hemisphere_summer_mean(ds[name]) for name in SPATIAL_MEAN_RAW_COMPONENTS + SPATIAL_MEAN_WEIGHTED_COMPONENTS}
    pair_limits = {}
    for raw_name, weighted_name in SPATIAL_MEAN_PAIRS.items():
        combined = xr.concat([seasonal_fields[raw_name], seasonal_fields[weighted_name]], dim="_pair_scale")
        _, _, vmin, vmax = _positive_plot_style(combined, mcolors)
        pair_limits[raw_name] = (vmin, vmax)
        pair_limits[weighted_name] = (vmin, vmax)

    def _render_spatial_group(names, outfile, title):
        fig = plt.figure(figsize=(18, 9.5), constrained_layout=True)
        axes = []
        for i in range(6):
            axes.append(_make_map_axes(fig, 2, 3, i + 1, ccrs))

        for i, name in enumerate(names):
            field = seasonal_fields[name]
            vmin, vmax = pair_limits[name]
            plot_field = _prepare_plot_field(field, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
            cmap, norm, _, _ = _positive_plot_style(plot_field, mcolors, vmin=vmin, vmax=vmax)
            kwargs = {"shading": "auto", "cmap": cmap, "norm": norm}
            ax = axes[i]
            if ccrs is None:
                pcm = ax.pcolormesh(plot_field["lon"], plot_field["lat"], plot_field, **kwargs)
                ax.set_xlim(float(plot_field["lon"].min()), float(plot_field["lon"].max()))
                ax.set_ylim(plot_lat_min, plot_lat_max)
                _draw_offline_land_outline(ax, None, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
                ax.grid(True, alpha=0.3)
            else:
                pcm = ax.pcolormesh(plot_field["lon"], plot_field["lat"], plot_field, transform=ccrs.PlateCarree(), **kwargs)
                ax.set_extent([plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max], crs=ccrs.PlateCarree())
                drew_cartopy = False
                if with_cartopy_features:
                    drew_cartopy = _add_cartopy_features(ax, cfeature)
                if not drew_cartopy:
                    _draw_offline_land_outline(ax, ccrs, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
                gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5, linestyle="--")
                gl.top_labels = False
                gl.right_labels = False
            ax.set_title(f"{name} seasonal mean")
            fig.colorbar(pcm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.06, aspect=30, extend="min")

        axes[-1].axis("off")
        fig.suptitle(title, fontsize=14)
        fig.savefig(outdir / outfile, dpi=200, bbox_inches="tight")
        plt.close(fig)

    _render_spatial_group(
        SPATIAL_MEAN_RAW_COMPONENTS,
        "tcgp_component_seasonal_spatial_climatology_raw.png",
        "Raw seasonal spatial climatology (NH JJA, SH DJF)",
    )
    _render_spatial_group(
        SPATIAL_MEAN_WEIGHTED_COMPONENTS,
        "tcgp_component_seasonal_spatial_climatology_weighted.png",
        "Weighted seasonal spatial climatology (NH JJA, SH DJF)",
    )


def plot_monthly_cycles(ds, outdir, plt, monthly_ds=None, shared_ylim=None):
    if monthly_ds is None:
        monthly_ds = build_monthly_region_dataset(ds)
    months = np.arange(1, 13)
    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    plot_names = ("nu", "mu", "rho", "sigma", "tcgp")
    panel_values = []

    for ax, (region_name, lon_min, lon_max, lat_min, lat_max) in zip(axes, MONTHLY_REGIONS):
        local_values = []
        for name in plot_names:
            series = monthly_ds[f"{region_name}_{name}"].data
            label = "tcgp" if name == "tcgp" else name
            ax.plot(
                months,
                series,
                marker="o",
                linewidth=2,
                label=label,
            )
            local_values.append(series)
        panel_values.extend(local_values)
        ax.set_ylabel("Area-weighted mean")
        ax.set_title(f"{lon_min:.0f}E-{lon_max:.0f}E, {abs(lat_min):.0f}S-{abs(lat_max):.0f}S")
        ax.grid(True, alpha=0.3)

    ylim = shared_ylim if shared_ylim is not None else _shared_ylim_from_arrays(panel_values)
    if ylim is not None:
        for ax in axes:
            ax.set_ylim(*ylim)

    axes[-1].set_xticks(months)
    axes[-1].set_xlabel("Month")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=5, frameon=False)
    fig.suptitle("Monthly climatology of TCGP components by region", fontsize=14)
    fig.savefig(outdir / "tcgp_component_monthly_cycle.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    monthly_ds.to_netcdf(outdir / "tcgp_component_monthly_cycle.nc")


def plot_weighted_tcgp_monthly_cycle(ds, outdir, plt, weighted_monthly=None, shared_ylim=None):
    weights = ast.literal_eval(ds.attrs["tcgp_weights"])
    weight_scale = float(ds.attrs["tcgp_weight_scale"])

    if weighted_monthly is None:
        weighted_monthly = build_weighted_monthly_region_dataset(ds)

    months = np.arange(1, 13)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    series = [
        ("nu_weighted", f"nu^{weights['nu']:.3g}"),
        ("mu_weighted", f"mu^{weights['mu']:.3g}"),
        ("rho_weighted", f"rho^{weights['rho']:.3g}"),
        ("sigma_weighted", f"sigma^{weights['sigma']:.3g}"),
        ("tcgp_weighted", f"tcgp (scale={weight_scale:.3g})"),
    ]

    panel_values = []
    for ax, (region_name, lon_min, lon_max, lat_min, lat_max) in zip(axes, MONTHLY_REGIONS):
        local_values = []
        for var_name, label in series:
            series_vals = weighted_monthly[f"{region_name}_{var_name}"].data
            ax.plot(
                months,
                series_vals,
                marker="o",
                linewidth=2.2 if var_name == "tcgp_weighted" else 1.9,
                label=label,
            )
            local_values.append(series_vals)
        panel_values.extend(local_values)
        ax.set_ylabel("Weighted value")
        ax.set_title(f"{lon_min:.0f}E-{lon_max:.0f}E, {abs(lat_min):.0f}S-{abs(lat_max):.0f}S")
        ax.grid(True, alpha=0.3)

    ylim = shared_ylim if shared_ylim is not None else _shared_ylim_from_arrays(panel_values)
    if ylim is not None:
        for ax in axes:
            ax.set_ylim(*ylim)

    axes[-1].set_xticks(months)
    axes[-1].set_xlabel("Month")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False)
    fig.suptitle("Monthly climatology of weighted components and tcgp by region", fontsize=14)
    fig.savefig(outdir / "tcgp_component_monthly_cycle_weighted.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_spatial_panels(ds, outdir, plt, ccrs, cfeature, mcolors, with_cartopy_features, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max):
    inverse_pairs = {v: k for k, v in MONTHLY_SPATIAL_PAIRS.items()}

    for name in MONTHLY_SPATIAL_COMPONENTS:
        monthly = ds[name].groupby("time.month").mean().sel(month=np.arange(1, 13))
        monthly = _prepare_plot_field(monthly, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)

        if name in MONTHLY_SPATIAL_PAIRS:
            partner = MONTHLY_SPATIAL_PAIRS[name]
        elif name in inverse_pairs:
            partner = inverse_pairs[name]
        else:
            partner = None

        if partner is not None:
            monthly_partner = ds[partner].groupby("time.month").mean().sel(month=np.arange(1, 13))
            monthly_partner = _prepare_plot_field(monthly_partner, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
            combined_monthly = xr.concat([monthly, monthly_partner], dim="_pair_scale")
            _, _, vmin, vmax = _positive_plot_style(combined_monthly, mcolors)
        else:
            _, _, vmin, vmax = _positive_plot_style(monthly, mcolors)

        fig = plt.figure(figsize=(20, 11.5), constrained_layout=True)
        axes = []
        for i in range(12):
            axes.append(_make_map_axes(fig, 3, 4, i + 1, ccrs))

        pcm = None
        for i, month in enumerate(range(1, 13)):
            ax = axes[i]
            field = monthly.sel(month=month)
            if ccrs is None:
                cmap, norm, _, _ = _positive_plot_style(field, mcolors, vmin=vmin, vmax=vmax)
                pcm = ax.pcolormesh(field["lon"], field["lat"], field, shading="auto", cmap=cmap, norm=norm)
                ax.set_xlim(float(field["lon"].min()), float(field["lon"].max()))
                ax.set_ylim(plot_lat_min, plot_lat_max)
                _draw_offline_land_outline(ax, None, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
                if i % 4 == 0:
                    ax.set_ylabel("Latitude")
                if i >= 8:
                    ax.set_xlabel("Longitude")
                ax.grid(True, alpha=0.3)
            else:
                cmap, norm, _, _ = _positive_plot_style(field, mcolors, vmin=vmin, vmax=vmax)
                pcm = ax.pcolormesh(
                    field["lon"],
                    field["lat"],
                    field,
                    shading="auto",
                    cmap=cmap,
                    norm=norm,
                    transform=ccrs.PlateCarree(),
                )
                ax.set_extent([plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max], crs=ccrs.PlateCarree())
                drew_cartopy = False
                if with_cartopy_features:
                    drew_cartopy = _add_cartopy_features(ax, cfeature)
                if not drew_cartopy:
                    _draw_offline_land_outline(ax, ccrs, plot_lon_min, plot_lon_max, plot_lat_min, plot_lat_max)
                gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5, linestyle="--")
                gl.top_labels = False
                gl.right_labels = False
                if i % 4 != 0:
                    gl.left_labels = False
                if i < 8:
                    gl.bottom_labels = False

            ax.set_title(f"{name} month {month:02d}", fontsize=10)

        fig.colorbar(pcm, ax=axes, orientation="horizontal", fraction=0.035, pad=0.05, aspect=50, label=name, extend="min")
        fig.suptitle(f"Monthly spatial climatology: {name}", fontsize=14)
        fig.savefig(outdir / f"{name}_monthly_spatial_climatology.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    custom_weights = {
        "nu": float(args.w_nu),
        "mu": float(args.w_mu),
        "rho": float(args.w_rho),
        "sigma": float(args.w_sigma),
    }
    ds, thermo, wnd = build_component_dataset(args.thermo, args.env_wind, custom_weights, float(args.tcgp_weight_scale))
    basin_mask = _resolve_mask(args.no_mask)
    domain_mask = _build_domain_mask(ds["tcgp"], args.lat_min, args.lat_max, basin_mask)

    ds.to_netcdf(outdir / "tcgp_components.nc")

    monthly_ds = build_monthly_region_dataset(ds)
    monthly_ds.to_netcdf(outdir / "tcgp_component_monthly_cycle.nc")

    plt, ccrs, cfeature, mcolors = (None, None, None, None) if args.no_plots else _import_plot_libs()
    if args.no_plots or plt is None:
        if not args.no_plots:
            print("matplotlib is not installed; wrote NetCDF diagnostics only.")
    else:
        if ccrs is None:
            print("cartopy is not installed; plotting without coastlines.")
        elif not args.with_cartopy_features:
            print("Cartopy coastlines/borders disabled by default to avoid Natural Earth downloads on compute nodes; using plain lon-lat axes with local land outlines instead.")
            ccrs = None
            cfeature = None
        weighted_monthly = build_weighted_monthly_region_dataset(ds)
        shared_monthly_ylim = _shared_monthly_cycle_ylim(monthly_ds, weighted_monthly)
        plot_spatial_means(ds, outdir, plt, ccrs, cfeature, mcolors, args.with_cartopy_features, args.plot_lon_min, args.plot_lon_max, args.plot_lat_min, args.plot_lat_max)
        plot_monthly_cycles(ds, outdir, plt, monthly_ds=monthly_ds, shared_ylim=shared_monthly_ylim)
        plot_weighted_tcgp_monthly_cycle(ds, outdir, plt, weighted_monthly=weighted_monthly, shared_ylim=shared_monthly_ylim)
        plot_monthly_spatial_panels(ds, outdir, plt, ccrs, cfeature, mcolors, args.with_cartopy_features, args.plot_lon_min, args.plot_lon_max, args.plot_lat_min, args.plot_lat_max)

    thermo.close()
    wnd.close()

    print(f"Saved diagnostics to {outdir}")
    print(f"Saved component dataset: {outdir / 'tcgp_components.nc'}")
    print(f"Saved monthly climatology: {outdir / 'tcgp_component_monthly_cycle.nc'}")
    print(f"Saved raw seasonal spatial figure: {outdir / 'tcgp_component_seasonal_spatial_climatology_raw.png'}")
    print(f"Saved weighted seasonal spatial figure: {outdir / 'tcgp_component_seasonal_spatial_climatology_weighted.png'}")
    print(f"Saved weighted-tcgp monthly figure: {outdir / 'tcgp_component_monthly_cycle_weighted.png'}")
    print(f"Weights used: {custom_weights}")
    print(f"TCGP weight scale: {args.tcgp_weight_scale}")


if __name__ == "__main__":
    main()
