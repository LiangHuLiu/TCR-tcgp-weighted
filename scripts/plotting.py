import os
import sys
import glob
from copy import copy
from itertools import product

import xarray as xr
import numpy as np
import pandas as pd
import seaborn as sns
from datetime import datetime
import geopandas as gpd
from shapely.geometry import LineString, Polygon

from scipy.ndimage import gaussian_filter

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

from util import basins, sphere
import namelist

OBS_LABEL = f"IBTrACS {getattr(namelist, 'obs_start_year', 1980)}-{getattr(namelist, 'obs_end_year', 2020)}"

OBS_IBTRACS_FILE = r"/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/IBTrACS.ALL.v04r01.nc"
OBS_GENESIS_WIND_THRESHOLD_KT = 35.0
MODEL_GENESIS_WIND_THRESHOLD_MS = OBS_GENESIS_WIND_THRESHOLD_KT / 1.94384

print(f"Plotting data for {namelist.exp_name}")
BASEDIR = f"{namelist.base_directory}/{namelist.exp_name}"
proj = ccrs.PlateCarree(central_longitude=180)
trans = ccrs.PlateCarree()


def savefig(filename, *args, **kwargs):
    """
    Add a timestamp to each figure when saving

    :param str filename: Path to store the figure at
    :param args: Additional arguments to pass to `plt.savefig`
    :param kwargs: Additional keyword arguments to pass to `plt.savefig`
    """
    fig = plt.gcf()
    plt.text(
        0.99,
        0.01,
        f"Created: {datetime.now():%Y-%m-%d %H:%M %z}",
        transform=fig.transFigure,
        ha="right",
        va="bottom",
        fontsize="xx-small",
    )
    plt.savefig(filename, *args, **kwargs)


def load_tracks(**kwargs):
    """
    Load a set of tracks from a set of files. Further manipulation
    of the data is needed (e.g. filtering positions where vmax < 15 m/s).

    :return: `xr.Dataset` containing synthetic tracks
    """
    exp_name = namelist.exp_name
    startdate = f"{namelist.start_year}{namelist.start_month:02d}"
    enddate = f"{namelist.end_year}{namelist.end_month:02d}"

    filename = f"tracks_*_{namelist.exp_prefix}_{startdate}_{enddate}*.nc"
    fn_tracks = sorted(glob.glob(f"{namelist.base_directory}/{exp_name}/{filename}"))
    print(namelist.base_directory, exp_name, filename)
    ds = xr.open_mfdataset(
        fn_tracks,
        concat_dim="n_trk",
        combine="nested",
        compat="override",
        coords="all",
        data_vars="minimal",
        **kwargs,
    )
    return ds


def load_obs_tracks(extents):
    fn_ib = OBS_IBTRACS_FILE
    lon_min, lon_max, lat_min, lat_max = extents
    yearS_ib = getattr(namelist, 'obs_start_year', 1980)
    yearE_ib = getattr(namelist, 'obs_end_year', 2020)
    ds_ib = xr.open_dataset(fn_ib)
    dt_ib = np.array(ds_ib["time"][:, 0].values, dtype="datetime64[ms]").astype(object)
    date_mask = np.logical_and(
        dt_ib >= datetime(yearS_ib, 1, 1), dt_ib <= datetime(yearE_ib + 1, 1, 1)
    )
    ib_lon = ds_ib["lon"].data
    ib_lon[ib_lon < 0] += 360
    ib_lat = ds_ib["lat"].load()
    usa_wind = ds_ib["usa_wind"].load()
    n_tc_per_year = np.zeros(yearE_ib - yearS_ib + 1)
    n_mtc_per_year = np.zeros(yearE_ib - yearS_ib + 1)
    gen_lon_hist = np.full(dt_ib.shape, np.nan)
    gen_lat_hist = np.full(dt_ib.shape, np.nan)
    track_lon_hist = np.full(ib_lon.shape, np.nan)
    track_lat_hist = np.full(ib_lon.shape, np.nan)
    basin_hist = ds_ib["basin"].load().data[:, 0].astype(str)
    basin_names = np.array(sorted(np.unique(basin_hist)))
    n_tc_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
    pdi_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
    mpd_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
    vmax_tc = np.nanmax(usa_wind, axis=1)
    tc_lmi = np.full(dt_ib.shape, np.nan)
    tc_lat_lmi = np.full(dt_ib.shape, np.nan)
    for i in range(yearS_ib, yearE_ib + 1, 1):
        mask = (
            (dt_ib >= datetime(i, 1, 1))
            & (dt_ib <= datetime(i, 12, 31))
            & (~np.all(np.isnan(usa_wind.data), axis=1))
            & (ib_lon[:, 0] >= lon_min)
            & (ib_lon[:, 0] <= lon_max)
        )
        mask_f = np.argwhere(mask).flatten()

        n_tc_per_year[i - yearS_ib] = np.sum(mask)
        for b_idx, b_name in enumerate(basin_names):
            if b_name[0] == "S":
                b_mask = (
                    (dt_ib >= datetime(i - 1, 6, 1))
                    & (dt_ib <= datetime(i, 6, 30))
                    & (~np.all(np.isnan(usa_wind.data), axis=1))
                )
            else:
                b_mask = (
                    (dt_ib >= datetime(i, 1, 1))
                    & (dt_ib <= datetime(i, 12, 31))
                    & (~np.all(np.isnan(usa_wind.data), axis=1))
                )
            n_tc_per_year_basin[b_idx, i - yearS_ib] = np.sum(
                b_mask & (vmax_tc >= 34) & (basin_hist == b_name)
            )
            pdi_mask = b_mask & (basin_hist == b_name)
            mpd_per_year_basin[b_idx, i - yearS_ib] = np.sum(
                np.power(vmax_tc[pdi_mask] / 1.94384, 3)
            )

        # n_mtc_per_year[i - yearS_ib] = np.sum(vmax_tc_yr >= 35)
        vmax_time = usa_wind[mask, :]["time"].load().data
        int_obs = usa_wind[mask, :].data / 1.94384

        for j in range(int(np.sum(mask))):
            if not bool(np.all(np.isnan(usa_wind[mask][j]))):
                lmi_idx = np.nanargmax(usa_wind[mask][j], axis=0)
                tc_lat_lmi[mask_f[j]] = float(ib_lat[mask][j, lmi_idx])
                tc_lmi[mask_f[j]] = float(usa_wind[mask][j, lmi_idx])

                gen_idx = np.nanargmin(np.abs(usa_wind[mask][j, :] - OBS_GENESIS_WIND_THRESHOLD_KT), axis=0)
                gen_lon_hist[mask_f[j]] = ib_lon[mask][j, gen_idx]
                gen_lat_hist[mask_f[j]] = ib_lat[mask][j, gen_idx]
                track_lon_hist[mask_f[j], gen_idx:] = ib_lon[mask][j, gen_idx:]
                track_lat_hist[mask_f[j], gen_idx:] = ib_lat[mask][j, gen_idx:]

    # Move longitudes to the eastern hemisphere (0 < lon <= 360)
    gen_lon_hist[gen_lon_hist < 0] += 360
    obstcs = []
    for i in range(track_lon_hist.shape[0]):
        segments = []
        lons = track_lon_hist[i, ~np.isnan(track_lon_hist[i])]
        lats = track_lat_hist[i, ~np.isnan(track_lon_hist[i])]
        vmaxs = usa_wind[i, ~np.isnan(track_lon_hist[i])]
        for n in range(len(lons) - 1):
            segment = LineString([[lons[n], lats[n]],
                                [lons[n+1], lats[n+1]]])
            segments.append(segment)
        df = gpd.GeoDataFrame(
            data=np.hstack((lons[:-1], lats[:-1], vmaxs[:-1])).reshape(3, -1).T,
            columns=["Longitude", "Latitude", "vmax"], geometry=segments)
        df['tcnum'] = i
        df['category'] = pd.cut(df['vmax'],
                                bins=[0, 17, 32, 42, 49, 58, 70, 1000],
                                labels=["TD", "TS", "1", "2", "3", "4", "5"])
        obstcs.append(df)

    obstcdf = pd.concat(obstcs)
    return obstcdf

def createGrid(wide, length, basin="GL"):
    """
    Create a uniform grid across a specified extent, returning a
    `gpd.GeoDataFrame` of the grid to facilitate a spatial join process.

    :param float wide: longitudinal extent of each grid cell
    :param float length: latitudinal extent of each grid cell
    :param str basin: Name of the basin. Default="GL"

    :returns: `gpd.GeoDataFrame` of collection of polygons representing the
    grid.
    """
    b = basins.TC_Basin(basin)
    lon_min, lat_min, lon_max, lat_max = b.get_bounds()
    cols = list(np.arange(lon_min, lon_max + wide, wide))
    rows = list(np.arange(lat_min, lat_max + length, length))
    polygons = []
    for x, y in product(cols[:-1], rows[:-1]):
        polygons.append(
            Polygon([(x, y), (x + wide, y),
                     (x + wide, y + length),
                     (x, y + length)]))
    gridid = np.arange(len(polygons))
    grid = gpd.GeoDataFrame({'gridid': gridid,
                             'geometry': polygons})
    return grid

def grid_density(tracks: gpd.GeoDataFrame, grid: gpd.GeoDataFrame,
                grid_id_field: str, storm_id_field: str):
    """
    Calculate the count of events passing across each grid cell

    This counts the number of *unique* events in each grid cell.
    It is not the number of TC records in each grid cell, which may be a
    function of the temporal resolution of the track data (3-hourly tracks
    have twice as many points as 6-hourly track data)
    """
    dfjoin = gpd.sjoin(grid, tracks)
    df2 = dfjoin.groupby(grid_id_field).agg({storm_id_field:'nunique'})
    dfcount = grid.merge(df2, how='left', left_on=grid_id_field, right_index=True)
    dfcount[storm_id_field] = dfcount[storm_id_field].fillna(0)
    dfcount.rename(columns = {storm_id_field:'storm_count'}, inplace = True)
    dfcount['storm_count'] = dfcount['storm_count'].fillna(0)
    return dfcount


def create_grid(basin):
    b = basins.TC_Basin(basin)
    lon_min, lat_min, lon_max, lat_max = b.get_bounds()
    # 1x1 degree grid:
    x_binEdges = np.arange(lon_min, lon_max + 0.1, 1.0)
    y_binEdges = np.arange(lat_min, lat_max + 0.1, 1.0)
    x_binCenter = (x_binEdges[1:] + x_binEdges[0:-1]) / 2
    y_binCenter = (y_binEdges[1:] + y_binEdges[0:-1]) / 2

    return x_binEdges, y_binEdges, x_binCenter, y_binCenter

def _plot_genesis_density_panels(gen_pdf, den_pdf, filename: str, basin="GL"):
    xEdge, yEdge, xCentre, yCentre = create_grid(basin)
    b = basins.TC_Basin(basin)
    lon_min, lat_min, lon_max, lat_max = b.get_bounds()

    dlon_label = 10
    lon_lmin = np.floor(lon_min / dlon_label) * dlon_label
    lon_lmax = np.ceil(lon_max / dlon_label) * dlon_label
    xlocs = np.arange(lon_lmin, lon_lmax + dlon_label, dlon_label)

    fig, axes = plt.subplots(
        2, 1, facecolor="w", edgecolor="k", subplot_kw={"projection": proj}
    )
    fig.set_size_inches(15, 8)

    for ax in axes:
        ax.coastlines(resolution="50m")
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=trans)
        ax.gridlines(draw_labels=False, crs=trans, xlocs=xlocs, color="gray", alpha=0.3)
        gl = ax.gridlines(
            draw_labels=True,
            crs=trans,
            xlocs=xlocs[1:-1],
            color="gray",
            alpha=0.3,
        )
        gl.bottom_labels = True
        gl.top_labels = False
        gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER

    palette = copy(plt.get_cmap("viridis_r"))
    palette.set_under("white", 1.0)

    gen_nonzero = gen_pdf[np.isfinite(gen_pdf) & (gen_pdf > 0)]
    gen_cmax = np.quantile(gen_pdf, 0.999) if np.isfinite(gen_pdf).any() else 1.0
    if gen_nonzero.size == 0 or gen_cmax <= 0:
        gen_cmax = 1.0
    gen_levels = np.linspace(1.0, max(1.0, gen_cmax), 11)
    cs = axes[0].contourf(
        xCentre,
        yCentre,
        gen_pdf.T,
        levels=gen_levels,
        extend="max",
        cmap=palette,
        transform=trans,
    )
    plt.colorbar(cs, orientation="horizontal", ax=axes[0], aspect=50)
    axes[0].set_title("Genesis PDF")

    den_scaled = den_pdf / 20.0
    den_nonzero = den_scaled[np.isfinite(den_scaled) & (den_scaled > 0)]
    den_cmax = np.quantile(den_scaled, 0.999) if np.isfinite(den_scaled).any() else 1.0
    if den_nonzero.size == 0 or den_cmax <= 0:
        den_cmax = 1.0
    den_cmin = max(den_cmax / 10.0, 1e-6)
    den_levels = np.linspace(den_cmin, den_cmax, 11)
    cs = axes[1].contourf(
        xCentre,
        yCentre,
        den_scaled.T,
        levels=den_levels,
        extend="max",
        cmap=palette,
        transform=trans,
    )
    plt.colorbar(cs, orientation="horizontal", ax=axes[1], aspect=50)
    axes[1].set_title("Track density")
    savefig(filename, bbox_inches="tight")



def plot_genesis(filename: str, basin="GL"):
    """
    Plot genesis and track density

    :param str filename: File path to save the figure to
    :param extents: Extent of map to plot, defaults to 'GL'

    """

    xEdge, yEdge, xCentre, yCentre = create_grid(basin)
    gen_pdf = np.zeros((len(xCentre), len(yCentre)))
    den_pdf = np.zeros((len(xCentre), len(yCentre)))

    ds = load_tracks(drop_variables = "seeds_per_month")

    vmax = ds["vmax_trks"].load().data
    lon_trks = ds["lon_trks"].load().data
    lat_trks = ds["lat_trks"].load().data
    m_trks = ds["m_trks"].load().data
    lon_filt = np.full(ds["lon_trks"].shape, np.nan)
    lat_filt = np.full(ds["lat_trks"].shape, np.nan)
    vmax_filt = np.full(ds["vmax_trks"].shape, np.nan)
    m_filt = np.full(ds["m_trks"].shape, np.nan)

    lon_genesis = np.full(lon_filt.shape[0], np.nan)
    lat_genesis = np.full(lon_filt.shape[0], np.nan)

    for i in range(lon_filt.shape[0]):
        if len(np.argwhere(vmax[i, :] >= MODEL_GENESIS_WIND_THRESHOLD_MS).flatten()) > 0:
            idx_gen = np.argwhere(vmax[i, :] >= MODEL_GENESIS_WIND_THRESHOLD_MS).flatten()[0]
            lon_genesis[i] = ds["lon_trks"][i, idx_gen]
            lat_genesis[i] = ds["lat_trks"][i, idx_gen]

            decay_idxs = np.argwhere(vmax[i, :] < MODEL_GENESIS_WIND_THRESHOLD_MS).flatten()
            idxs_lmi = np.argwhere(decay_idxs >= np.nanargmax(vmax[i, :])).flatten()
            if len(decay_idxs) > 0 and len(idxs_lmi) > 0:
                idx_decay = decay_idxs[idxs_lmi[0]]
            else:
                idx_decay = vmax.shape[1]

            nt = idx_decay - idx_gen
            vmax_filt[i, 0:nt] = vmax[i, idx_gen:idx_decay]
            lon_filt[i, 0:nt] = lon_trks[i, idx_gen:idx_decay]
            lat_filt[i, 0:nt] = lat_trks[i, idx_gen:idx_decay]
            m_filt[i, 0:nt] = m_trks[i, idx_gen:idx_decay]

    gen_pdf = np.histogram2d(lon_genesis, lat_genesis, bins=[xEdge, yEdge])[0]
    den_pdf = np.histogram2d(lon_filt.flatten(), lat_filt.flatten(), bins=[xEdge, yEdge])[0]
    _plot_genesis_density_panels(gen_pdf, den_pdf, filename, basin=basin)



def plot_obs_genesis_density(filename: str, basin="GL"):
    xEdge, yEdge, xCentre, yCentre = create_grid(basin)
    b = basins.TC_Basin(basin)
    extents = b.get_bounds()
    lon_min, lat_min, lon_max, lat_max = extents
    yearS_ib = getattr(namelist, 'obs_start_year', 1980)
    yearE_ib = getattr(namelist, 'obs_end_year', 2020)
    ds_ib = xr.open_dataset(OBS_IBTRACS_FILE)
    dt_ib = np.array(ds_ib["time"][:, 0].values, dtype="datetime64[ms]").astype(object)
    ib_lon = ds_ib["lon"].data
    ib_lon[ib_lon < 0] += 360
    ib_lat = ds_ib["lat"].load().data
    usa_wind = ds_ib["usa_wind"].load().data

    gen_lon_hist = np.full(dt_ib.shape, np.nan)
    gen_lat_hist = np.full(dt_ib.shape, np.nan)
    track_lon_hist = np.full(ib_lon.shape, np.nan)
    track_lat_hist = np.full(ib_lon.shape, np.nan)

    for i in range(yearS_ib, yearE_ib + 1):
        mask = (
            (dt_ib >= datetime(i, 1, 1))
            & (dt_ib <= datetime(i, 12, 31))
            & (~np.all(np.isnan(usa_wind), axis=1))
            & (ib_lon[:, 0] >= lon_min)
            & (ib_lon[:, 0] <= lon_max)
        )
        mask_f = np.argwhere(mask).flatten()
        for j in range(int(np.sum(mask))):
            if not bool(np.all(np.isnan(usa_wind[mask][j]))):
                gen_idx = np.nanargmin(np.abs(usa_wind[mask][j, :] - OBS_GENESIS_WIND_THRESHOLD_KT), axis=0)
                gen_lon_hist[mask_f[j]] = ib_lon[mask][j, gen_idx]
                gen_lat_hist[mask_f[j]] = ib_lat[mask][j, gen_idx]
                track_lon_hist[mask_f[j], gen_idx:] = ib_lon[mask][j, gen_idx:]
                track_lat_hist[mask_f[j], gen_idx:] = ib_lat[mask][j, gen_idx:]

    gen_lon_hist[gen_lon_hist < 0] += 360
    gen_pdf = np.histogram2d(gen_lon_hist, gen_lat_hist, bins=[xEdge, yEdge])[0]
    den_pdf = np.histogram2d(track_lon_hist.flatten(), track_lat_hist.flatten(), bins=[xEdge, yEdge])[0]
    _plot_genesis_density_panels(gen_pdf, den_pdf, filename, basin=basin)


plot_genesis(os.path.join(BASEDIR, "track_density.png"))
plot_obs_genesis_density(os.path.join(BASEDIR, "observed_track_density.png"))

sim_name = namelist.exp_name
ds = load_tracks(drop_variables="seeds_per_month")
drop_vars = [
    "lon_trks",
    "lat_trks",
    "u250_trks",
    "v250_trks",
    "u850_trks",
    "v850_trks",
    "v_trks",
    "m_trks",
    "vmax_trks",
    "tc_month",
    "tc_years",
    "tc_basins",
]
ds_seeds = load_tracks(drop_variables=drop_vars)
yearS = namelist.start_year
yearE = namelist.end_year
n_sim = int(len(ds.n_trk) / len(np.unique(ds.n_trk)))
ntrks_per_year = namelist.tracks_per_year
ntrks_per_sim = ntrks_per_year * (yearE - yearS + 1)
seeds_per_month_basin = ds_seeds["seeds_per_month"]
seeds_per_month = np.nansum(seeds_per_month_basin, axis=1)

vmax = ds["vmax_trks"].load().data
lon_filt = np.full(ds["lon_trks"].shape, np.nan)  # ds['lon_trks'][mask, :].data
lat_filt = np.full(ds["lat_trks"].shape, np.nan)  # ds['lat_trks'][mask, :].data
vmax_filt = np.full(ds["vmax_trks"].shape, np.nan)  # ds['vmax_trks'][mask, :].data
m_filt = np.full(ds["m_trks"].shape, np.nan)  # ds['vmax_trks'][mask, :].data
lon_trks = ds["lon_trks"].load().data
lat_trks = ds["lat_trks"].load().data
m_trks = ds["m_trks"].load().data
basin_trks = ds["tc_basins"].load().data
yr_trks = ds["tc_years"].load().data
mnth_trks = ds["tc_month"].load().data
monthly_plot_basins = [
    ("SI", "SI"),
    ("SP", "SP"),
    ("AU", "AU"),
    ("SH", "SI + SP + AU"),
]


def basin_mask(values, basin_id):
    if basin_id == "SH":
        return np.isin(values, ["SI", "SP", "AU"])
    return values == basin_id


storm_samples = mnth_trks.reshape(ntrks_per_year, -1)
storm_basins = basin_trks.reshape(ntrks_per_year, -1)
month_bins = np.arange(0.5, 12.51, 1)
fig, axs = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(12, 9))
for ax, (basin_id, panel_title) in zip(axs.flatten(), monthly_plot_basins):
    month_hist = np.full((ntrks_per_year, 12), np.nan)
    basin_hist_mask = basin_mask(storm_basins, basin_id)
    for i in range(ntrks_per_year):
        month_values = storm_samples[i, basin_hist_mask[i]]
        month_values = month_values[np.isfinite(month_values)]
        if month_values.size == 0:
            continue
        month_hist[i, :], _ = np.histogram(month_values, bins=month_bins)
    row_sums = np.nansum(month_hist, axis=1)
    valid_rows = row_sums > 0
    month_hist[valid_rows] = month_hist[valid_rows] / row_sums[valid_rows, None]
    ax.boxplot(
        month_hist[valid_rows],
        patch_artist=True,
        medianprops=dict(color="k"),
        flierprops=dict(marker=".", markersize=5),
    )
    ax.set_title(panel_title)
    ax.set_xlim([0.5, 12.5])
    ax.set_xticks(range(1, 13))
    ax.grid()
    ax.set_axisbelow(True)
for ax in axs[-1, :]:
    ax.set_xlabel("Month")
for ax in axs[:, 0]:
    ax.set_ylabel("Proportion of TCs")
fig.suptitle("Proportion of TCs by Month")
fig.tight_layout(rect=[0, 0, 1, 0.97])
savefig(os.path.join(BASEDIR, "monthly_prop_TCs.png"))

lon_genesis = np.full(lon_filt.shape[0], np.nan)
lat_genesis = np.full(lon_filt.shape[0], np.nan)
for i in range(lon_filt.shape[0]):
    if len(np.argwhere(vmax[i, :] >= MODEL_GENESIS_WIND_THRESHOLD_MS).flatten()) > 0:
        # Genesis occurs when the TC first achieves 35 knots.
        gen_idxs = np.argwhere(vmax[i, :] < MODEL_GENESIS_WIND_THRESHOLD_MS).flatten()
        idx_gen = np.argwhere(vmax[i, :] >= MODEL_GENESIS_WIND_THRESHOLD_MS).flatten()[0]
        lon_genesis[i] = lon_trks[i, idx_gen]
        lat_genesis[i] = lat_trks[i, idx_gen]

        # TC decays after it has reached the 35-knot threshold.
        decay_idxs = np.argwhere(vmax[i, :] < MODEL_GENESIS_WIND_THRESHOLD_MS).flatten()
        idxs_lmi = np.argwhere(decay_idxs >= np.nanargmax(vmax[i, :])).flatten()
        if len(decay_idxs) > 0 and len(idxs_lmi) > 0:
            idx_decay = decay_idxs[idxs_lmi[0]]
        else:
            idx_decay = vmax.shape[1]

        nt = idx_decay - idx_gen
        vmax_filt[i, 0:nt] = vmax[i, idx_gen:idx_decay]
        lon_filt[i, 0:nt] = lon_trks[i, idx_gen:idx_decay]
        lat_filt[i, 0:nt] = lat_trks[i, idx_gen:idx_decay]
        m_filt[i, 0:nt] = m_trks[i, idx_gen:idx_decay]


lon_min = 20
lon_max = 250
lat_min = -45
lat_max = 0
lon_cen = 180
dlon_label = 20

lon_lmin = np.floor(lon_min / dlon_label) * dlon_label
lon_lmax = np.ceil(lon_max / dlon_label) * dlon_label
xlocs = np.arange(lon_lmin, lon_lmax + dlon_label, dlon_label)
xlocs_shift = np.copy(xlocs)
xlocs_shift[xlocs > lon_cen] -= 360

fn_ib = r"/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/IBTrACS.ALL.v04r01.nc"
yearS_ib = getattr(namelist, 'obs_start_year', 1980)
yearE_ib = getattr(namelist, 'obs_end_year', 2020)
ds_ib = xr.open_dataset(fn_ib)
dt_ib = np.array(ds_ib["time"][:, 0].values, dtype="datetime64[ms]").astype(object)
date_mask = np.logical_and(
    dt_ib >= datetime(yearS_ib, 1, 1), dt_ib <= datetime(yearE_ib + 1, 1, 1)
)
ib_lon = ds_ib["lon"].data
ib_lon[ib_lon < 0] += 360
ib_lat = ds_ib["lat"].load()
usa_wind = ds_ib["usa_wind"].load()
n_tc_per_year = np.zeros(yearE_ib - yearS_ib + 1)
n_mtc_per_year = np.zeros(yearE_ib - yearS_ib + 1)
gen_lon_hist = np.full(dt_ib.shape, np.nan)
gen_lat_hist = np.full(dt_ib.shape, np.nan)
track_lon_hist = np.full(ib_lon.shape, np.nan)
track_lat_hist = np.full(ib_lon.shape, np.nan)
basin_hist = ds_ib["basin"].load().data[:, 0].astype(str)
basin_names = np.array(sorted(np.unique(basin_hist)))
n_tc_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
pdi_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
mpd_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
vmax_tc = np.nanmax(usa_wind, axis=1)
tc_lmi = np.full(dt_ib.shape, np.nan)
tc_lat_lmi = np.full(dt_ib.shape, np.nan)
for i in range(yearS_ib, yearE_ib + 1, 1):
    mask = (
        (dt_ib >= datetime(i, 1, 1))
        & (dt_ib <= datetime(i, 12, 31))
        & (~np.all(np.isnan(usa_wind.data), axis=1))
        & (ib_lon[:, 0] >= lon_min)
        & (ib_lon[:, 0] <= lon_max)
    )
    mask_f = np.argwhere(mask).flatten()

    n_tc_per_year[i - yearS_ib] = np.sum(mask)
    for b_idx, b_name in enumerate(basin_names):
        if b_name[0] == "S" or b_name[0] == "A":
            b_mask = (
                (dt_ib >= datetime(i - 1, 6, 1))
                & (dt_ib <= datetime(i, 6, 30))
                & (~np.all(np.isnan(usa_wind.data), axis=1))
            )
        else:
            b_mask = (
                (dt_ib >= datetime(i, 1, 1))
                & (dt_ib <= datetime(i, 12, 31))
                & (~np.all(np.isnan(usa_wind.data), axis=1))
            )
        n_tc_per_year_basin[b_idx, i - yearS_ib] = np.sum(
            b_mask & (vmax_tc >= 34) & (basin_hist == b_name)
        )
        pdi_mask = b_mask & (basin_hist == b_name)
        mpd_per_year_basin[b_idx, i - yearS_ib] = np.sum(
            np.power(vmax_tc[pdi_mask] / 1.94384, 3)
        )

    # n_mtc_per_year[i - yearS_ib] = np.sum(vmax_tc_yr >= 35)
    vmax_time = usa_wind[mask, :]["time"].load().data
    int_obs = usa_wind[mask, :].data / 1.94384

    for j in range(int(np.sum(mask))):
        if not bool(np.all(np.isnan(usa_wind[mask][j]))):
            lmi_idx = np.nanargmax(usa_wind[mask][j], axis=0)
            tc_lat_lmi[mask_f[j]] = float(ib_lat[mask][j, lmi_idx])
            tc_lmi[mask_f[j]] = float(usa_wind[mask][j, lmi_idx])

            gen_idx = np.nanargmin(np.abs(usa_wind[mask][j, :] - 35), axis=0)
            gen_lon_hist[mask_f[j]] = ib_lon[mask][j, gen_idx]
            gen_lat_hist[mask_f[j]] = ib_lat[mask][j, gen_idx]
            track_lon_hist[mask_f[j], gen_idx:] = ib_lon[mask][j, gen_idx:]
            track_lat_hist[mask_f[j], gen_idx:] = ib_lat[mask][j, gen_idx:]
gen_lon_hist[gen_lon_hist < 0] += 360

AUS_mask = (gen_lon_hist >= 100) & (gen_lon_hist <= 170) & (gen_lat_hist <= 0)
basin_hist[AUS_mask] = "AU"
basin_names = np.array(sorted(np.unique(basin_hist)))
basin_names = np.array(["SP", "SI", "AU"])
n_tc_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
pdi_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
mpd_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
for i in range(yearS_ib, yearE_ib + 1, 1):
    mask = (
        (dt_ib >= datetime(i, 1, 1))
        & (dt_ib <= datetime(i, 12, 31))
        & (~np.all(np.isnan(usa_wind.data), axis=1))
        & (ib_lon[:, 0] >= lon_min)
        & (ib_lon[:, 0] <= lon_max)
    )

    n_tc_per_year[i - yearS_ib] = np.sum(mask)
    for b_idx, b_name in enumerate(["SP", "SI", "AU"]):
        if b_name[0] == "S" or (b_name == "SH") or (b_name == "AU"):
            b_mask = (
                (dt_ib >= datetime(i - 1, 6, 1))
                & (dt_ib <= datetime(i, 5, 31))
                & (~np.all(np.isnan(usa_wind.data), axis=1))
            )
        else:
            b_mask = (
                (dt_ib >= datetime(i, 1, 1))
                & (dt_ib <= datetime(i, 12, 31))
                & (~np.all(np.isnan(usa_wind.data), axis=1))
            )
        n_tc_per_year_basin[b_idx, i - yearS_ib] = np.sum(
            b_mask & (vmax_tc >= 34) & (basin_hist == b_name)
        )
        pdi_mask = b_mask & (basin_hist == b_name)
        mpd_per_year_basin[b_idx, i - yearS_ib] = np.sum(
            np.power(vmax_tc[pdi_mask] / 1.94384, 3)
        )

basin_ids = np.array([k for k in namelist.basin_bounds if k != "GL"])
basin_ids = np.array(["SI", "AU", "SP"], dtype="<U2")

# Plot seed ratio:
plt.figure(figsize=(8, 6))
for i, basin_id in enumerate(basin_ids):
    seeds_per_month = ds_seeds["seeds_per_month"][
        :, ds["basin"] == basin_id, :
    ].squeeze()
    # Compute probability of seed to TCs
    nTCs_per_month = np.zeros(12)
    nSeeds_per_month = np.zeros(12)
    for m_idx in range(12):
        mask = np.sum((mnth_trks == (m_idx + 1)) & (basin_trks == basin_id))
        nTCs_per_month[m_idx] = np.sum(mask)
        nSeeds_per_month[m_idx] = np.sum(seeds_per_month[:, m_idx])
    plt.plot(range(1, 13), nTCs_per_month / nSeeds_per_month)
plt.legend(basin_ids)
plt.grid()
plt.xlabel("Month")
plt.ylabel("Seed Genesis Probability")
plt.xticks(range(1, 13, 1))
plt.xlim([1, 12])
# plt.ylim([0, 0.07])
savefig(os.path.join(BASEDIR, "seed_genesis_prob.png"))

n_tc_per_year_downscaling_basin = np.zeros((len(basin_ids), yearE - yearS + 1))
mpd_per_year_downscaling_basin = np.zeros((len(basin_ids), yearE - yearS + 1))
dt_seeds = np.array(
    [[datetime(x, y, 1) for y in range(1, 13)] for x in seeds_per_month["year"].values]
)
dt_trks = np.array(
    [datetime(int(yr_trks[i]), int(mnth_trks[i]), 1) for i in range(len(yr_trks))]
)

obs_plot_years = np.arange(yearS_ib, yearE_ib + 1)
downscaling_plot_years = np.arange(yearS, yearE + 1)
global_southern = np.all([basin[0] in ("S", "A") for basin in basin_ids])


def prepare_comparison_series(obs_values, downscaling_values, southern=False):
    start_idx = 1 if southern else 0
    obs_values = np.asarray(obs_values)[start_idx:]
    downscaling_values = np.asarray(downscaling_values)[start_idx:]
    obs_years = obs_plot_years[start_idx:]
    ds_years = downscaling_plot_years[start_idx:]
    n_years = min(len(obs_values), len(downscaling_values), len(obs_years), len(ds_years))
    x_values = np.arange(n_years)
    return (
        x_values,
        obs_years[:n_years],
        ds_years[:n_years],
        obs_values[:n_years],
        downscaling_values[:n_years],
    )


def apply_dual_year_axes(ax, obs_years, ds_years, tick_step=5):
    if len(obs_years) == 0:
        return None
    ax.set_xlim([-0.5, len(obs_years) - 0.5])
    tick_idx = np.arange(0, len(obs_years), tick_step, dtype=int)
    if len(obs_years) and tick_idx[-1] != len(obs_years) - 1:
        tick_idx = np.append(tick_idx, len(obs_years) - 1)
    tick_idx = np.unique(tick_idx)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(obs_years[tick_idx])
    secax = ax.secondary_xaxis("top")
    secax.set_xticks(tick_idx)
    secax.set_xticklabels(ds_years[tick_idx])
    return secax


fig, axs = plt.subplots(figsize=(15, 9), ncols=2, nrows=2, sharex=False)
for i, basin_id in enumerate(basin_ids):
    seeds_per_month = ds_seeds["seeds_per_month"][
        :, ds["basin"] == basin_id, :
    ].squeeze()

    nTCs_per_year = np.zeros((yearE - yearS + 1))
    nSeeds_per_year = np.zeros((yearE - yearS + 1))
    for yr in np.unique(ds_seeds["year"]):
        if basin_id[0] == "X":
            mask = (
                (dt_trks >= datetime(yr - 1, 6, 1))
                & (dt_trks <= datetime(yr, 5, 31))
                & (basin_trks == basin_id)
            )
            seed_mask = (dt_seeds >= datetime(yr - 1, 6, 1)) & (
                dt_seeds <= datetime(yr, 5, 31)
            )
        else:
            mask = np.sum((yr_trks == yr) & (basin_trks == basin_id))
            seed_mask = (dt_seeds >= datetime(yr, 1, 1)) & (
                dt_seeds <= datetime(yr, 12, 31)
            )
        nTCs_per_year[yr - yearS] = np.sum(mask)
        nSeeds_per_year[yr - yearS] = np.sum(seeds_per_month.data[seed_mask])

    n_tc_per_year = np.sum(
        n_tc_per_year_basin[(basin_names == basin_id), :], axis=0
    ).flatten()
    if not np.any(nTCs_per_year):
        continue
    n_tc_per_year_downscaling = nTCs_per_year / nSeeds_per_year
    seed_ratio = np.nanmean(n_tc_per_year_downscaling) / np.nanmean(n_tc_per_year)
    n_tc_per_year_downscaling /= seed_ratio
    n_tc_per_year_downscaling_basin[i, :] = n_tc_per_year_downscaling

    n_ss = 1000
    pdi_per_year_downscaling = np.zeros((n_ss, yearE - yearS + 1))
    max_pdi_per_year_downscaling_ss = np.zeros((n_ss, yearE - yearS + 1))

    for yr in np.unique(ds_seeds["year"]):
        mask = (yr_trks == yr) & (basin_trks == basin_id)
        max_pdi_trks = np.power(np.nanmax(vmax_filt[mask, :], axis=1), 3)
        for n_idx in range(n_ss):
            mpd_subsample = np.random.choice(
                max_pdi_trks, int(np.round(n_tc_per_year_downscaling[yr - yearS]))
            )
            max_pdi_per_year_downscaling_ss[n_idx, yr - yearS] = np.nansum(
                mpd_subsample
            )

    max_pdi_per_year_downscaling = np.nanmean(max_pdi_per_year_downscaling_ss, axis=0)
    mpd_per_year_downscaling_basin[i, :] = max_pdi_per_year_downscaling

    southern_basin = basin_id[0] in ("S", "A")
    x_vals, obs_years, ds_years, obs_tc, ds_tc = prepare_comparison_series(
        n_tc_per_year, n_tc_per_year_downscaling, southern=southern_basin
    )
    ax = axs.flatten()[i]
    (h1,) = ax.plot(x_vals, obs_tc, "k", linewidth=4)
    (h2,) = ax.plot(x_vals, ds_tc, color="r", linewidth=3)
    ax.grid()
    apply_dual_year_axes(ax, obs_years, ds_years)
    ax.text(
        0.02,
        0.97,
        basin_id,
        transform=ax.transAxes,
        verticalalignment="top",
        weight="bold",
        fontsize=24 if southern_basin else 18,
    )
    corr = float(np.corrcoef(obs_tc, ds_tc)[0, 1]) if len(obs_tc) > 1 else np.nan
    ax.text(
        0.78,
        0.9,
        f"r = {corr:0.2f}",
        transform=ax.transAxes,
        bbox=dict(facecolor="gray", edgecolor="black"),
    )
    if np.any(np.isfinite(obs_tc)):
        ax.set_ylim([0, np.ceil(np.nanmax(obs_tc) * 1.15 / 5) * 5])
        y_lim = ax.get_ylim()
        ax.set_yticks(np.arange(0, y_lim[1] + 1, 5))

ax = axs.flatten()[-1]
gl_hist_tc = np.sum(n_tc_per_year_basin, axis=0)
gl_downscaling_tc = np.sum(n_tc_per_year_downscaling_basin, axis=0)
x_vals, obs_years, ds_years, obs_tc, ds_tc = prepare_comparison_series(
    gl_hist_tc, gl_downscaling_tc, southern=global_southern
)
(h1,) = ax.plot(x_vals, obs_tc, "k", linewidth=4)
(h2,) = ax.plot(x_vals, ds_tc, color="r", linewidth=3)
ax.grid()
apply_dual_year_axes(ax, obs_years, ds_years)
ax.text(
    0.02,
    0.98,
    "SH",
    transform=ax.transAxes,
    verticalalignment="top",
    weight="bold",
    fontsize=18,
)
ax.text(
    0.78,
    0.9,
    f"r = {float(np.corrcoef(obs_tc, ds_tc)[0, 1]):0.2f}",
    transform=ax.transAxes,
    bbox=dict(facecolor="gray", edgecolor="black"),
)
fig.suptitle("Seasonal TC numbers")
fig.supxlabel("Observation Year")
fig.supylabel("Number of TCs")
fig.text(0.5, 0.995, "Downscaling Year", ha="center", va="top")
fig.tight_layout(rect=[0, 0, 1, 0.97])
savefig(os.path.join(BASEDIR, "seasonal_tc_numbers.png"))

fig, axs = plt.subplots(figsize=(15, 9), ncols=2, nrows=2, sharex=False)
for i, basin_id in enumerate(basin_ids):
    idx = np.argwhere(basin_names == basin_id).flatten()[0]
    southern_basin = basin_id[0] in ("S", "A")
    x_vals, obs_years, ds_years, obs_mpd, ds_mpd = prepare_comparison_series(
        mpd_per_year_basin[idx, :],
        mpd_per_year_downscaling_basin[i, :],
        southern=southern_basin,
    )
    ax = axs.flatten()[i]
    (h1,) = ax.plot(x_vals, obs_mpd, "k", linewidth=4)
    (h2,) = ax.plot(x_vals, ds_mpd, color="r", linewidth=3)
    ax.grid()
    apply_dual_year_axes(ax, obs_years, ds_years)
    ax.set_ylabel("Storm Max. PDI ($m^3 / s^3$)")
    ax.text(
        0.02,
        0.97,
        basin_id,
        transform=ax.transAxes,
        verticalalignment="top",
        weight="bold",
        fontsize=24,
    )
    r2 = float(np.corrcoef(obs_mpd, ds_mpd)[0, 1]) if len(obs_mpd) > 1 else np.nan
    bias = float(ds_mpd.mean() - obs_mpd.mean()) if len(obs_mpd) else np.nan
    ax.text(
        0.78,
        0.93,
        f"r = {r2:0.2f}",
        transform=ax.transAxes,
        bbox=dict(facecolor="gray", edgecolor="black"),
    )
    ax.text(
        0.78,
        0.83,
        f"Bias = {bias/10e6:0.2f}",
        transform=ax.transAxes,
        bbox=dict(facecolor="gray", edgecolor="black"),
    )
    ax.ticklabel_format(axis="y", style="sci", scilimits=(6, 6))

ax = axs.flatten()[-1]
gl_hist_mpdi = np.sum(mpd_per_year_basin, axis=0)
gl_downscaling_mpdi = np.sum(mpd_per_year_downscaling_basin, axis=0)
x_vals, obs_years, ds_years, obs_mpd, ds_mpd = prepare_comparison_series(
    gl_hist_mpdi, gl_downscaling_mpdi, southern=global_southern
)
ax.set_axisbelow(True)
ax.bar(x_vals - 0.2, obs_mpd, 0.4)
ax.bar(x_vals + 0.2, ds_mpd, 0.4, fc=[1, 0, 0, 0.7])
plt.grid()
apply_dual_year_axes(ax, obs_years, ds_years)
r2 = float(np.corrcoef(obs_mpd, ds_mpd)[0, 1]) if len(obs_mpd) > 1 else np.nan
bias = float(ds_mpd.mean() - obs_mpd.mean()) if len(obs_mpd) else np.nan
ax.text(
    0.02,
    0.93,
    f"r = {r2:0.2f}",
    transform=ax.transAxes,
    bbox=dict(facecolor="gray", edgecolor="black"),
)
ax.text(
    0.02,
    0.83,
    f"Bias = {bias/10e6:0.2f}",
    transform=ax.transAxes,
    bbox=dict(facecolor="gray", edgecolor="black"),
)
plt.legend([OBS_LABEL, "Downscaling"], ncol=1, loc="upper center")
fig.supylabel("Storm Max. PDI ($m^3 / s^3$)")
fig.supxlabel("Observation Year")
fig.suptitle("Seasonal Max. PDI ($m^3 / s^3$)")
fig.text(0.5, 0.995, "Downscaling Year", ha="center", va="top")
fig.tight_layout(rect=[0, 0, 1, 0.97])
savefig(os.path.join(BASEDIR, "seasonal_basin_pdi.png"))

plt.figure(figsize=(8, 4))
gl_hist_mpdi = np.sum(mpd_per_year_basin, axis=0)
gl_downscaling_mpdi = np.sum(mpd_per_year_downscaling_basin, axis=0)
x_vals, obs_years, ds_years, obs_mpd, ds_mpd = prepare_comparison_series(
    gl_hist_mpdi, gl_downscaling_mpdi, southern=global_southern
)
ax = plt.gca()
ax.set_axisbelow(True)
ax.bar(x_vals - 0.2, obs_mpd, 0.4)
ax.bar(x_vals + 0.2, ds_mpd, 0.4, fc=[1, 0, 0, 0.7])
plt.grid()
apply_dual_year_axes(ax, obs_years, ds_years)
ax.text(
    0.02,
    0.93,
    f"r = {float(np.corrcoef(obs_mpd, ds_mpd)[0, 1]):0.2f}",
    transform=ax.transAxes,
    bbox=dict(facecolor="gray", edgecolor="black"),
)
plt.legend([OBS_LABEL, "Downscaling"], ncol=1, loc="upper right")
plt.ylabel("Storm Max. PDI ($m^3 / s^3$)")
plt.xlabel("Observation Year")
ax.secondary_xaxis("top").remove()
apply_dual_year_axes(ax, obs_years, ds_years)
plt.gcf().text(0.5, 0.995, "Downscaling Year", ha="center", va="top")
savefig(os.path.join(BASEDIR, "seasonal_pdi.png"))

tc_months = ds["tc_month"].load().data
n_ss = 300  # int(np.sum(n_tc_per_year))
m_bins = np.arange(0.5, 12.6, 1)
obs_tc_mask = date_mask & (vmax_tc >= 34)
obs_n_years = yearE_ib - yearS_ib + 1

fig, axs = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(12, 9))
for ax, (basin_id, panel_title) in zip(axs.flatten(), monthly_plot_basins):
    basin_hist_mask = basin_mask(basin_hist, basin_id)
    basin_trks_mask = basin_mask(basin_trks, basin_id)
    tc_sample_mask = obs_tc_mask & basin_hist_mask
    seasonal_hist_counts = np.array([dt.month for dt in dt_ib[tc_sample_mask]], dtype=int)

    if seasonal_hist_counts.size > 0:
        hist_season = np.histogram(seasonal_hist_counts, bins=m_bins, density=True)[0]
        obs_storms_per_year = seasonal_hist_counts.size / obs_n_years
    else:
        hist_season = np.zeros(12)
        obs_storms_per_year = 0.0

    model_months = tc_months[basin_trks_mask]
    model_months = model_months[np.isfinite(model_months)]
    n_hist = seasonal_hist_counts.size
    if model_months.size > 0 and n_hist > 0:
        tc_months_subsample = np.zeros((n_hist, n_ss))
        for i in range(n_ss):
            tc_months_subsample[:, i] = np.random.choice(model_months, n_hist)
        h_season = np.apply_along_axis(
            lambda x: np.histogram(x, bins=m_bins, density=True)[0], 0, tc_months_subsample
        )
        downscaling_fac = obs_storms_per_year / np.sum(np.nanmean(h_season, axis=1))
        mn_season_pdf = np.nanmean(h_season, axis=1) * downscaling_fac
        mn_season_errP = (
            np.nanquantile(downscaling_fac * h_season, 0.975, axis=1) - mn_season_pdf
        )
        mn_season_errN = mn_season_pdf - np.nanquantile(
            downscaling_fac * h_season, 0.025, axis=1
        )
    else:
        mn_season_pdf = np.zeros(12)
        mn_season_errP = np.zeros(12)
        mn_season_errN = np.zeros(12)

    ax.bar(
        range(1, 13),
        mn_season_pdf,
        yerr=np.stack((mn_season_errN, mn_season_errP)),
        error_kw={"elinewidth": 2, "capsize": 6},
    )
    ax.plot(range(1, 13), hist_season * obs_storms_per_year, "r*", linewidth=5)
    ax.set_title(panel_title)
    ax.set_xlim([0.5, 12.5])
    ax.set_xticks(range(1, 13))
    ax.grid()
    ax.set_axisbelow(True)
axs[0, 0].legend([OBS_LABEL, "Downscaling"], loc="upper left")
for ax in axs[-1, :]:
    ax.set_xlabel("Month")
for ax in axs[:, 0]:
    ax.set_ylabel("Storms per Month")
fig.suptitle("Monthly TC Counts")
fig.tight_layout(rect=[0, 0, 1, 0.97])
savefig(os.path.join(BASEDIR, "monthly_TC_count.png"))

fig, axs = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(15, 6))

for n, basin_id in enumerate(basin_ids):
    ax = axs.flatten()[n]
    basin_mask = basin_trks == basin_id if basin_id != "GL" else basin_trks != "GL"
    basin_hist_mask = basin_hist == basin_id if basin_id != "GL" else basin_hist != "GL"
    y_binEdges = np.arange(lat_min, lat_max + 0.1, 2.5)
    y_binCenter = (y_binEdges[1:] + y_binEdges[0:-1]) / 2

    hist_gen_lat = gen_lat_hist[~np.isnan(gen_lat_hist) & date_mask & basin_hist_mask]
    lat_genesis_pool = lat_genesis[basin_mask]
    lat_genesis_pool = lat_genesis_pool[np.isfinite(lat_genesis_pool)]
    n_hist = int(np.sum(n_tc_per_year))
    if lat_genesis_pool.size > 0 and n_hist > 0:
        tc_lat_subsample = np.zeros((n_hist, n_ss))
        for i in range(n_ss):
            tc_lat_subsample[:, i] = np.random.choice(lat_genesis_pool, n_hist)
        h_lat = np.apply_along_axis(
            lambda x: np.histogram(x, bins=y_binEdges)[0], 0, tc_lat_subsample
        )
    else:
        h_lat = np.zeros((len(y_binCenter), n_ss))
    h_lat_hist = np.histogram(hist_gen_lat, bins=y_binEdges)
    # NH Hemisphere
    # idx_et = np.argwhere(y_binCenter >= 30).flatten()[0]
    # downscaling_fac = np.sum(h_lat_hist[0][0:idx_et]) / np.sum(np.nanmean(h_lat, axis = 1)[0:idx_et])
    # SH Hemisphere
    idx_et = np.argwhere(y_binCenter <= 90).flatten()[0]
    downscaling_denom = np.sum(np.nanmean(h_lat, axis=1)[idx_et:])
    if downscaling_denom > 0:
        downscaling_fac = np.sum(h_lat_hist[0][idx_et:]) / downscaling_denom
    else:
        downscaling_fac = 0.0

    mn_lat_pdf = np.nanmean(h_lat, axis=1) * downscaling_fac
    mn_lat_errP = np.nanquantile(downscaling_fac * h_lat, 0.975, axis=1) - mn_lat_pdf
    mn_lat_errN = mn_lat_pdf - np.nanquantile(downscaling_fac * h_lat, 0.025, axis=1)

    mn_lat_errN = np.where(mn_lat_errN < 0, 0, mn_lat_errN)
    mn_lat_errP = np.where(mn_lat_errP < 0, 0, mn_lat_errP)

    # plt.figure(figsize=(8, 6));
    ax.bar(
        y_binCenter,
        mn_lat_pdf,
        width=2.0,
        yerr=np.stack((mn_lat_errN, mn_lat_errP)),
        error_kw={"elinewidth": 2, "capsize": 6},
    )
    ax.plot(y_binCenter, h_lat_hist[0], "r*", linewidth=5)
    ax.set_xlabel("Latitude")
    # plt.ylabel('Number of Events')
    ax.grid()
    ax.set_xticks(np.arange(-40, 41, 10))
    ax.set_xlim([-45, 0])
    plt.gca().set_axisbelow(True)
    ax.text(0.05, 0.95, basin_id, transform=ax.transAxes, fontweight="bold", va="top")
axs[-1].legend(["Observations", "Downscaling"], loc="upper right")
axs[0].set_ylabel("Number of storms")
fig.suptitle("Genesis latitude")
fig.tight_layout()
savefig(os.path.join(BASEDIR, "genesis_latitude_by_basin.png"))

# Plot return period of severe TCs

x_binEdges = np.arange(lon_min, lon_max + 0.1, 1)
y_binEdges = np.arange(lat_min, lat_max + 0.1, 1)
x_binCenter = (x_binEdges[1:] + x_binEdges[0:-1]) / 2
y_binCenter = (y_binEdges[1:] + y_binEdges[0:-1]) / 2
nX = len(x_binEdges)
nY = len(y_binEdges)

track_arr_hist = np.zeros((180 * track_lon_hist.shape[0], 3))
track_arr_hist[:, 0] = track_lon_hist[:, ::2].flatten()
track_arr_hist[:, 1] = track_lat_hist[:, ::2].flatten()
track_arr_hist[:, 2] = np.tile(
    np.array(range(0, 180)), (track_lon_hist.shape[0], 1)
).flatten()
H_td, _ = np.histogramdd(track_arr_hist, bins=[x_binEdges, y_binEdges, range(0, 180)])

H_count = np.zeros((nX - 1, nY - 1))
H_count_hist = np.zeros((nX - 1, nY - 1))
dt_mask = (dt_ib >= datetime(yearS_ib, 1, 1, 0)) & (dt_ib <= datetime(yearE_ib, 12, 31, 23))
for i in range(track_lon_hist.shape[0]):
    if ~np.all(np.isnan(track_lon_hist[i, :])) and dt_mask[i]:
        H, _, _ = np.histogram2d(
            track_lon_hist[i, usa_wind[i, :] >= 37],
            track_lat_hist[i, usa_wind[i, :] >= 37],
            bins=[x_binEdges, y_binEdges],
        )
        H_count_hist += np.minimum(H, 1)

for i in range(lon_filt.shape[0]):
    H, _, _ = np.histogram2d(
        lon_filt[i, (vmax_filt[i, :] * 1.94384) >= 37],
        lat_filt[i, (vmax_filt[i, :] * 1.94384) >= 37],
        bins=[x_binEdges, y_binEdges],
    )
    H_count += np.minimum(H, 1)

fig, ax = plt.subplots(3, 1, figsize=(20, 13), subplot_kw={"projection": proj})
ax[0].coastlines(resolution="50m")
ax[0].set_extent([lon_min, lon_max, lat_min, lat_max], crs=trans)
ax[0].gridlines(
    draw_labels=False, crs=trans, xlocs=xlocs, color="gray", alpha=0.3
)
gl = ax[0].gridlines(
    draw_labels=True,
    crs=trans,
    xlocs=xlocs_shift[1:-1],
    color="gray",
    alpha=0.3,
)
gl.bottom_labels = True
gl.top_labels = False
gl.right_labels = False
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER

# return_period_fac = np.nanmean(np.sum(n_tc_per_year_basin, axis=0))
# return_period = (20 * n_sim) / (H_count.T * 20 / return_period_fac)

return_period_fac = np.nanmean(np.sum(n_tc_per_year_basin, axis=0))
sim_years = yearE - yearS + 1
return_period = (n_sim * sim_years) / gaussian_filter(H_count.T, sigma=1)

obs_years = yearE_ib - yearS_ib + 1
return_period_hist = obs_years / gaussian_filter(H_count_hist.T, sigma=1)

levels = np.linspace(0, 1.7, 101)
palette = copy(plt.get_cmap("viridis"))
palette.set_over("white", 1.0)
ax[0].contourf(
    x_binCenter,
    y_binCenter,
    np.log10(return_period),
    levels=levels,
    extend="both",
    cmap=palette,
    transform=trans,
)
ax[0].text(
    0.015,
    0.88,
    "Downscaling",
    transform=ax[0].transAxes,
    bbox=dict(facecolor="gray", edgecolor="black"),
)

# ax = fig.add_subplot(312, projection=proj)
ax[1].coastlines(resolution="50m")
ax[1].set_extent([lon_min, lon_max, lat_min, lat_max], crs=trans)
ax[1].gridlines(
    draw_labels=False, crs=trans, xlocs=xlocs, color="gray", alpha=0.3
)
gl = ax[1].gridlines(
    draw_labels=True,
    crs=trans,
    xlocs=xlocs_shift[1:-1],
    color="gray",
    alpha=0.3,
)
gl.bottom_labels = True
gl.top_labels = False
gl.right_labels = False
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
im = ax[1].contourf(
    x_binCenter,
    y_binCenter,
    np.log10(return_period_hist),
    levels=levels,
    extend="both",
    cmap=palette,
    transform=trans,
)
ax[1].text(
    0.015,
    0.88,
    "Observations",
    transform=ax[1].transAxes,
    bbox=dict(facecolor="gray", edgecolor="black"),
)

cbar_ax = fig.add_axes([0.2, 0.95, 0.6, 0.015])
rp_labels = [1, 2, 5, 10, 25, 50, 100]
cbar = fig.colorbar(
    im,
    cax=cbar_ax,
    ticks=np.log10(np.array(rp_labels)),
    orientation="horizontal",
)
cbar.ax.set_xticklabels(rp_labels, fontsize=9)
# cbar.ax.get_xticklabels()[0].set_ha("left")
# cbar.ax.get_xticklabels()[-1].set_ha("right")
cbar.ax.set_xlabel("Return Period (Years)")

diff_ret_pd = return_period_hist - return_period
diff_ret_pd[np.isneginf(diff_ret_pd) | np.isposinf(diff_ret_pd)] = np.nan
log_diff_ret_pd = np.zeros(diff_ret_pd.shape)
lin_thresh = 2
lin_scale = 0.5
log_diff_ret_pd[diff_ret_pd > lin_thresh] = (
    np.log10(diff_ret_pd[diff_ret_pd > lin_thresh]) + lin_scale - np.log10(lin_thresh)
)
log_diff_ret_pd[diff_ret_pd < -lin_thresh] = (
    -np.log10(-diff_ret_pd[diff_ret_pd < -lin_thresh])
    - lin_scale
    + np.log10(lin_thresh)
)
log_diff_ret_pd[np.abs(diff_ret_pd) <= lin_thresh] = (
    diff_ret_pd[np.abs(diff_ret_pd) <= lin_thresh] * (lin_scale * 2) / lin_thresh
)
log_diff_ret_pd[(return_period >= 1e5) | (return_period_hist >= 1e5)] = np.nan
log_diff_ret_pd[log_diff_ret_pd <= -4.25] = np.nan
log_diff_ret_pd[log_diff_ret_pd >= 4.25] = np.nan
log_diff_ret_pd[return_period_hist > 43] = np.nan

# ax = fig.add_subplot(313, projection=proj)
ax[2].coastlines(resolution="50m")
ax[2].set_extent([lon_min, lon_max, lat_min, lat_max], crs=trans)
ax[2].gridlines(
    draw_labels=False, crs=trans, xlocs=xlocs, color="gray", alpha=0.3
)
gl = ax[2].gridlines(
    draw_labels=True,
    crs=trans,
    xlocs=xlocs_shift[1:-1],
    color="gray",
    alpha=0.3,
)
gl.bottom_labels = True
gl.top_labels = False
gl.right_labels = False
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER

palette = copy(plt.get_cmap("jet"))
palette.set_under("white", 1.0)
levels = np.linspace(-1.7 - lin_scale / 2, 1.7 + lin_scale / 2, 101)

im = ax[2].contourf(
    x_binCenter,
    y_binCenter,
    log_diff_ret_pd,
    levels=levels,
    cmap="RdBu_r",
    transform=trans,
)
cbar_ax = fig.add_axes([0.25, 0.05, 0.5, 0.015])
yr_labels = np.array([5, 10, 25, 50])
lin_labels = np.array([-2, -1, 0, 1, 2])
lin_ticks = lin_labels * lin_scale / lin_thresh
yr_ticks = np.concatenate(
    (
        np.flip(-np.log10(yr_labels) - lin_scale + np.log10(lin_thresh)),
        lin_ticks,
        np.log10(yr_labels) + lin_scale - np.log10(lin_thresh),
    )
)
yr_tick_labels = np.concatenate((np.flip(-yr_labels), lin_labels, yr_labels))
cbar = fig.colorbar(im, cax=cbar_ax, ticks=yr_ticks, orientation="horizontal")
cbar.ax.set_xticklabels(yr_tick_labels)
cbar.ax.set_xlabel("Return Period Difference (Years)")
savefig(os.path.join(BASEDIR, "return_period_diff.png"))
