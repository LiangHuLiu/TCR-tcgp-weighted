"""
@author: craig.arthur@ga.gov.au
"""

import dask
import datetime
import os

import dask.delayed
import namelist
import numpy as np
import xarray as xr
import metpy.calc as mpcalc
import metpy.constants as mpconst
from util import input, mat
from thermo import thermo, calc_thermo
from genesis import genesis
from track import env_wind


def get_fn_tcgp():
    """
    Retrieve the filename of the TC genesis parameter data file

    :return: Formatted file name
    :rtype: str
    """
    fn_tcgp = "%s/tcgp_%s_%d%02d_%d%02d.nc" % (
        namelist.output_directory,
        namelist.exp_prefix,
        namelist.start_year,
        namelist.start_month,
        namelist.end_year,
        namelist.end_month,
    )
    return fn_tcgp

def _standardise_latlon(da: xr.DataArray) -> xr.DataArray:
    """
    Ensure spatial dims/coords use names ('lat', 'lon').
    Handles common alternatives: ('latitude','longitude').
    """
    rename = {}
    if "latitude" in da.dims:
        rename["latitude"] = "lat"
    if "longitude" in da.dims:
        rename["longitude"] = "lon"
    if rename:
        da = da.rename(rename)
    return da


def _to_mid_month_time(da: xr.DataArray) -> xr.DataArray:
    """
    Normalise time coordinate to the 15th of each month (00:00).
    Works for both numpy.datetime64 and cftime-based times.
    Avoids xarray .dt.to_period(), which is not available in some versions.
    """
    if "time" not in da.coords:
        return da

    da = da.copy()
    t = da["time"].values

    # If it's cftime objects, they won't be numpy.datetime64 dtype
    is_datetime64 = np.issubdtype(t.dtype, np.datetime64)

    if is_datetime64:
        # Convert to pandas DatetimeIndex safely, then force day=15
        import pandas as pd

        ti = pd.DatetimeIndex(t)
        # Create mid-month timestamps: YYYY-MM-15 00:00:00
        new_t = pd.to_datetime(
            {
                "year": ti.year,
                "month": ti.month,
                "day": np.full(len(ti), 15, dtype=int),
            },
            utc=False,
        ).values.astype("datetime64[ns]")

        da["time"] = new_t
        return da

    # Otherwise assume cftime-like objects (object array)
    # Construct new cftime dates preserving calendar/type.
    new_t = []
    for x in t:
        # cftime datetimes typically support replace()
        try:
            new_t.append(x.replace(day=15, hour=0, minute=0, second=0, microsecond=0))
        except Exception:
            # Fallback: if replace isn't supported, just keep original
            new_t.append(x)

    da["time"] = np.array(new_t, dtype=object)
    return da

def _get_basin_param(value, basin_id, default):
    if isinstance(value, dict):
        return value.get(basin_id, default)
    return value


def _latitude_weight_for_basin(lat, basin_id):
    cfg = getattr(namelist, "tcgp_latitude_weighting", {})

    lat0 = float(_get_basin_param(cfg.get("lat0", 12.0), basin_id, 12.0))
    width = max(float(_get_basin_param(cfg.get("width", 2.5), basin_id, 2.5)), 1e-6)
    strength = float(_get_basin_param(cfg.get("strength", 0.0), basin_id, 0.0))

    abs_lat = np.abs(lat)
    sigmoid = 1.0 / (1.0 + np.exp(-(abs_lat - lat0) / width))
    return 1.0 + strength * sigmoid


def _basin_mask_on_tcgp_grid(tcgp_da: xr.DataArray, basin_id: str) -> xr.DataArray:
    ds_basin = xr.open_dataset(f"land/{basin_id}.nc")
    try:
        mask = ds_basin["basin"].astype(float)
        mask = mask.interp(lon=tcgp_da["lon"], lat=tcgp_da["lat"], method="nearest")
        return mask.fillna(0.0) > 0.5
    finally:
        ds_basin.close()


def _apply_monthly_renormalized_latitude_weighting(tcgp_da: xr.DataArray) -> xr.DataArray:
    cfg = getattr(namelist, "tcgp_latitude_weighting", {})
    if not cfg or not bool(cfg.get("enabled", False)):
        return tcgp_da

    basin_ids = cfg.get("basins", ["SI", "AU", "SP"])
    if isinstance(basin_ids, str):
        basin_ids = [basin_ids]

    out = tcgp_da.copy()
    area_weights = np.cos(np.deg2rad(out["lat"])).clip(min=0.0)
    used_mask = xr.zeros_like(out.isel(time=0), dtype=bool) if "time" in out.dims else xr.zeros_like(out, dtype=bool)

    for basin_id in basin_ids:
        basin_mask = _basin_mask_on_tcgp_grid(out, basin_id) & (~used_mask)
        used_mask = used_mask | basin_mask
        lat_weight = xr.DataArray(
            _latitude_weight_for_basin(out["lat"].data, basin_id),
            dims=("lat",),
            coords={"lat": out["lat"]},
        )
        weighted = tcgp_da * lat_weight

        original_total = (tcgp_da.where(basin_mask) * area_weights).sum(dim=("lat", "lon"), skipna=True)
        weighted_total = (weighted.where(basin_mask) * area_weights).sum(dim=("lat", "lon"), skipna=True)
        renorm = xr.where(weighted_total > 0, original_total / weighted_total, 1.0)
        basin_weighted = weighted * renorm
        out = xr.where(basin_mask, basin_weighted, out)

    out.attrs.update(tcgp_da.attrs)
    out.attrs["tcgp_latitude_weighting"] = str(cfg)
    return out


def genesis_point(tcgp, size=1):
    """
    Return a genesis point, based on weighted random sampling

    :param tcgp: `xr.DataArray` of TC genesis parameter
    :param size: number of samples to return, defaults to 1

    :return: Longitude and latitude of genesis point
    :rtype: list
    """

    interplon = np.arange(tcgp.longitude.min(), tcgp.longitude.max()+0.01, 0.01)
    interplat = np.arange(tcgp.latitude.min(), tcgp.latitude.max()+0.01, 0.01)

    # Step 2: Interpolate the weights onto the finer grid
    # Using xarray's interp method with method='linear' to interpolate NaNs and refine the grid
    tcgp_interp = tcgp.interp(longitude=interplon, latitude=interplat, method='linear')

    tcp = tcgp_interp.values.flatten()
    tcp = np.nan_to_num(tcp, nan=0)
    weights = tcp / np.nansum(tcp)
    weights = np.where(weights < 0., 0., weights)
    idx = np.random.choice(len(tcp), size=size, p=weights)
    idx2d = [np.unravel_index(index, tcgp_interp.shape) for index in idx]
    genlatlon = np.array([[tcgp_interp.latitude[lat_idx].item(), tcgp_interp.longitude[lon_idx].item()]
                         for lat_idx, lon_idx in idx2d]).flatten()

    if size > 1:
        genlat = genlatlon[0, :]
        genlon = genlatlon[1, :]
    else:
        genlat = genlatlon[0]
        genlon = genlatlon[1]
    return genlon, genlat


def compute_genesis(dt_start, dt_end):
    """
    Compute genesis parameter, based on potential intensity, mid level
    humidity, wind shear and normalised vorticity
    """

    fn_th = calc_thermo.get_fn_thermo()
    fn_wnd_stat = env_wind.get_env_wnd_fn()

    thermo_ds = xr.open_dataset(fn_th).sel(time=slice(dt_start, dt_end)).load()
    wnd_ds = xr.open_dataset(fn_wnd_stat).sel(time=slice(dt_start, dt_end)).load()

    # --- Core fields (xarray) ---
    xi = genesis._xi(wnd_ds)
    shear = genesis._shear(wnd_ds)
    vpot = thermo_ds["vmax"].sel(time=slice(dt_start, dt_end))

    # Standardise spatial dim names early
    vpot = _standardise_latlon(vpot)
    xi = _standardise_latlon(xi)
    shear = _standardise_latlon(shear)

    # Prefer RH that was already computed and saved in the thermo file.
    # This avoids boundary/time-slicing issues in the raw temp/humidity loader.
    if "rh_mid" in thermo_ds:
        rh_mid = thermo_ds["rh_mid"].sel(time=slice(dt_start, dt_end))
        rh_mid = _standardise_latlon(rh_mid)
        if float(rh_mid.max()) <= 1.5:
            rh_mid = rh_mid * 100.0
    else:
        # --- Temperature & humidity (xarray) fallback ---
        ds_ta = input.load_temp(dt_start, dt_end).load()
        ds_hus = input.load_sp_hum(dt_start, dt_end).load()

        ta = ds_ta[input.get_temp_key()]
        hus = ds_hus[input.get_sp_hum_key()]
        lvl = ds_ta[input.get_lvl_key()]

        ta = _standardise_latlon(ta)
        hus = _standardise_latlon(hus)

        # For genesis potential, use mid-level RH (typically 700 hPa).
        # Convert selection target to dataset units before selecting a level.
        p_midlevel_rh_hpa = float(namelist.genesis_rh_level)
        lvl_units = str(getattr(lvl, "units", "")).lower()
        if lvl_units in ["pa", "pascal", "pascals"]:
            p_midlevel_target = p_midlevel_rh_hpa * 100.0
        else:
            p_midlevel_target = p_midlevel_rh_hpa

        lvl_mid = lvl.sel({input.get_lvl_key(): p_midlevel_target}, method="nearest")
        ta_midlevel = ta.sel({input.get_lvl_key(): float(lvl_mid)}, method="nearest")
        hus_midlevel = hus.sel({input.get_lvl_key(): float(lvl_mid)}, method="nearest")

        if lvl_units in ["millibars", "hpa", "mbar", "mb"]:
            p_midlevel_Pa = float(lvl_mid) * 100.0
        else:
            p_midlevel_Pa = float(lvl_mid)

        rh_mid = xr.apply_ufunc(
            lambda T, q: thermo.conv_q_to_rh(T, q, p_midlevel_Pa),
            ta_midlevel,
            hus_midlevel,
            dask="parallelized",
            output_dtypes=[np.float32],
        )

        if float(rh_mid.max()) <= 1.5:
            rh_mid = rh_mid * 100.0

        rh_mid.name = "rh_mid"
        rh_mid = _standardise_latlon(rh_mid)

    # --- Normalise time stamps (15th) so monthly products align ---
    vpot = _to_mid_month_time(vpot)
    xi = _to_mid_month_time(xi)
    shear = _to_mid_month_time(shear)
    rh_mid = _to_mid_month_time(rh_mid)

    # --- Keep thermo time as master; do NOT drop months ---
    # vpot comes from thermo_ds["vmax"], so its time axis matches thermo_*.nc by design
    xi     = xi.reindex(time=vpot.time)
    rh_mid = rh_mid.reindex(time=vpot.time)
    shear  = shear.reindex(time=vpot.time)

    # Optional debug (keep if you like)
    # print("vpot", type(vpot), vpot.shape, vpot.dims)
    # print("xi", type(xi), xi.shape, xi.dims)
    # print("rh_mid", type(rh_mid), rh_mid.shape, rh_mid.dims)
    # print("shear", type(shear), shear.shape, shear.dims)
    # print("aligned time:", vpot.time.values[:5], "...", vpot.time.values[-5:])

    # --- Compute TC genesis parameter ---
    # If genesis._tcgp expects numpy arrays, pass .data; otherwise pass DataArrays.
    
    tcgp = genesis._tcgp(
        vpot,
        xi.fillna(0.0),
        rh_mid.fillna(0.0),
        shear.fillna(1e9),   # see note below
    )


    # Ensure tcgp is a DataArray with correct coords (robust for downstream)
    if isinstance(tcgp, np.ndarray):
        tcgp = xr.DataArray(
            tcgp,
            dims=("time", "lat", "lon"),
            coords={"time": vpot.time, "lat": vpot.lat, "lon": vpot.lon},
            name="tcgp",
        )
    else:
        tcgp = _standardise_latlon(tcgp)
        tcgp = _to_mid_month_time(tcgp)

    tcgp = _apply_monthly_renormalized_latitude_weighting(tcgp)

    return tcgp


def gen_genesis():
    if os.path.exists(get_fn_tcgp()):
        return

    # Bounding times from your config
    dt_start, dt_end = input.get_bounding_times()

    # Use THERMO monthly times as the master axis (mid-month)
    fn_th = calc_thermo.get_fn_thermo()
    thermo_ds = xr.open_dataset(fn_th)

    master_times = thermo_ds["time"].sel(time=slice(dt_start, dt_end)).values

    # chunk over master monthly times
    n_chunks = namelist.n_procs
    scheduler = namelist.scheduler
    chunks = np.array_split(master_times, min(n_chunks, len(master_times)))

    lazy_results = []
    for ch in chunks:
        if len(ch) == 0:
            continue
        lazy_results.append(dask.delayed(compute_genesis)(ch[0], ch[-1]))

    out = dask.compute(
        *lazy_results,
        scheduler=scheduler,
        num_workers=n_chunks
    )

    tcgp_da = xr.concat(list(out), dim="time").sortby("time")

    # Reindex to guarantee no missing months
    tcgp_da = tcgp_da.reindex(time=master_times)

    ds_genesis = tcgp_da.to_dataset(name="tcgp")

    if "lon" in ds_genesis.coords and "longitude" not in ds_genesis.coords:
        ds_genesis = ds_genesis.assign_coords(longitude=ds_genesis["lon"])
    if "lat" in ds_genesis.coords and "latitude" not in ds_genesis.coords:
        ds_genesis = ds_genesis.assign_coords(latitude=ds_genesis["lat"])

    ds_genesis.to_netcdf(get_fn_tcgp())
    print(f"Saved {get_fn_tcgp()}")
