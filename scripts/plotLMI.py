"""
Plot lifetime maximum intensity

@author: Craig Arthur
"""
import warnings
import sys
import os
import glob
import xarray as xr
import numpy as np
import datetime
import seaborn as sns

import matplotlib.pyplot as plt

sns.set_context("notebook")

warnings.filterwarnings('ignore', category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import namelist

OBS_GENESIS_WIND_THRESHOLD_KT = 35.0
MODEL_GENESIS_WIND_THRESHOLD_MS = OBS_GENESIS_WIND_THRESHOLD_KT / 1.94384

def _resampled_histograms(sample_pool, sample_size, bins, n_samples):
    sample_pool = np.asarray(sample_pool)
    sample_pool = sample_pool[np.isfinite(sample_pool)]

    if sample_pool.size == 0:
        return np.empty((0, len(bins) - 1))

    if sample_size <= 0:
        sample_size = sample_pool.size

    subsamples = np.zeros((sample_size, n_samples))
    for i in range(n_samples):
        subsamples[:, i] = np.random.choice(sample_pool, sample_size)

    histograms = np.apply_along_axis(
        lambda a: np.histogram(a, bins=bins, density=True)[0], 0, subsamples
    )
    return histograms.T


def _histogram_stats(histograms, n_bins):
    if histograms.size == 0:
        zeros = np.zeros(n_bins)
        return zeros, zeros, zeros

    mean_hist = np.nanmean(histograms, axis=0)
    err_pos = np.nanquantile(histograms, 0.95, axis=0) - mean_hist
    err_neg = mean_hist - np.nanquantile(histograms, 0.05, axis=0)
    err_neg = np.where(err_neg < 0, 0, err_neg)
    err_pos = np.where(err_pos < 0, 0, err_pos)
    return mean_hist, err_neg, err_pos


def _basin_mask(values, basin_id):
    values = np.asarray(values).astype(str)
    if basin_id == "GL":
        return np.isin(values, ["SI", "AU", "SP"])
    return values == basin_id


def _plot_llmi_distribution(output_path, basin_id, basin_trks, basin_hist, lat_vmaxs,
                            tc_lat_lmi, date_mask, obs_label, llmi_bins,
                            llmi_cbins, n_ss):
    basin_mask = _basin_mask(basin_trks, basin_id)
    obs_basin_mask = _basin_mask(basin_hist, basin_id)
    n_obs_lmi = int(np.sum(date_mask & obs_basin_mask))
    llmi_pool = lat_vmaxs[basin_mask]

    h_llmi = _resampled_histograms(llmi_pool, n_obs_lmi, llmi_bins, n_ss)
    mean_llmi, mn_llmi_errN, mn_llmi_errP = _histogram_stats(h_llmi, len(llmi_bins) - 1)

    llmi_obs = tc_lat_lmi[date_mask & obs_basin_mask]
    llmi_obs = llmi_obs[np.isfinite(llmi_obs)]
    h_llmi_obs = np.histogram(llmi_obs, density=True, bins=llmi_bins)[0] if llmi_obs.size > 0 else None

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    if h_llmi_obs is not None:
        ax.plot(llmi_cbins, h_llmi_obs, 'r*', markersize=10)
    ax.bar(llmi_cbins, mean_llmi, width=2.0,
           yerr=np.stack((mn_llmi_errN, mn_llmi_errP)),
           error_kw={'elinewidth': 2, 'capsize': 6})
    ax.set_xlabel("Latitude of lifetime maximum intensity")
    ax.set_ylabel("Density")
    ax.set_title(f"{basin_id} LLMI Distribution")
    if h_llmi_obs is not None:
        plt.legend([obs_label, 'Downscaling'])
    else:
        plt.legend(['Downscaling'])
    plt.grid()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close(fig)


def _plot_lmi_diagnostic_distribution(output_path, basin_ids, model_values, model_basins,
                                      obs_values, obs_basins, date_mask, obs_label,
                                      bins, xlabel, title, n_ss):
    cbins = 0.5 * (bins[:-1] + bins[1:])
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, basin_id in zip(axes, basin_ids):
        model_mask = _basin_mask(model_basins, basin_id)
        obs_mask = date_mask & _basin_mask(obs_basins, basin_id)
        obs_pool = np.asarray(obs_values[obs_mask], dtype=float)
        obs_pool = obs_pool[np.isfinite(obs_pool)]
        model_pool = np.asarray(model_values[model_mask], dtype=float)
        model_pool = model_pool[np.isfinite(model_pool)]

        h_model = _resampled_histograms(model_pool, obs_pool.size, bins, n_ss)
        mean_model, err_neg, err_pos = _histogram_stats(h_model, len(bins) - 1)

        if obs_pool.size > 0:
            h_obs = np.histogram(obs_pool, bins=bins, density=True)[0]
            ax.plot(cbins, h_obs, 'r*', markersize=8, label=obs_label)
        ax.bar(cbins, mean_model, width=np.diff(bins) * 0.85,
               yerr=np.stack((err_neg, err_pos)),
               error_kw={'elinewidth': 1.5, 'capsize': 4},
               alpha=0.75, label='Downscaling')
        ax.set_title(basin_id)
        ax.grid(alpha=0.35)

    for ax in axes[::2]:
        ax.set_ylabel("Density")
    for ax in axes[2:]:
        ax.set_xlabel(xlabel)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 0.96, 0.95])
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)


def _write_lmi_diagnostic_summary(output_path, basin_ids, model_time_to_lmi,
                                  model_lat_delta, model_basins, obs_time_to_lmi,
                                  obs_lat_delta, obs_basins, date_mask):
    rows = ["basin,source,n,time_to_lmi_days_median,time_to_lmi_days_mean,lat_lmi_minus_genesis_median,lat_lmi_minus_genesis_mean"]
    for basin_id in basin_ids:
        for source, time_values, lat_values, basins, mask_prefix in [
                ("Downscaling", model_time_to_lmi, model_lat_delta, model_basins, np.ones_like(model_time_to_lmi, dtype=bool)),
                ("IBTrACS", obs_time_to_lmi, obs_lat_delta, obs_basins, date_mask)]:
            mask = mask_prefix & _basin_mask(basins, basin_id)
            t = np.asarray(time_values[mask], dtype=float)
            y = np.asarray(lat_values[mask], dtype=float)
            valid = np.isfinite(t) & np.isfinite(y)
            t = t[valid]
            y = y[valid]
            if t.size == 0:
                vals = [basin_id, source, "0", "nan", "nan", "nan", "nan"]
            else:
                vals = [
                    basin_id,
                    source,
                    str(t.size),
                    f"{np.nanmedian(t):.3f}",
                    f"{np.nanmean(t):.3f}",
                    f"{np.nanmedian(y):.3f}",
                    f"{np.nanmean(y):.3f}",
                ]
            rows.append(",".join(vals))
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")


def _normalize_obs_basin_labels(basin_hist, gen_lon_hist, gen_lat_hist):
    basin_hist = np.asarray(basin_hist).astype(str).copy()
    gen_lon_hist = np.asarray(gen_lon_hist, dtype=float)
    gen_lat_hist = np.asarray(gen_lat_hist, dtype=float)

    gen_lon_hist = gen_lon_hist.copy()
    gen_lon_hist[gen_lon_hist < 0] += 360

    aus_mask = (gen_lon_hist >= 100) & (gen_lon_hist <= 170) & (gen_lat_hist <= 0)
    basin_hist[aus_mask] = "AU"
    return basin_hist


def plotLMI():
    obs_label = f"IBTrACS {getattr(namelist, 'obs_start_year', 1980)}-{getattr(namelist, 'obs_end_year', 2020)}"
    exp_name = namelist.exp_name
    startdate = f'{namelist.start_year}{namelist.start_month:02d}'
    enddate = f'{namelist.end_year}{namelist.end_month:02d}'

    filename = f"tracks_*_{namelist.exp_prefix}_{startdate}_{enddate}*.nc"
    fn_tracks = sorted(glob.glob(f"{namelist.base_directory}/{exp_name}/{filename}"))
    ds = xr.open_mfdataset(fn_tracks, concat_dim="n_trk", combine="nested",
                           data_vars="minimal", drop_variables="seeds_per_month")
    drop_vars = ["lon_trks", "lat_trks",
                 "u250_trks", "v250_trks",
                 "u850_trks", "v850_trks",
                 "v_trks", "m_trks", "vmax_trks", "rmax_trks", "r34_trks",
                 "tc_month", "tc_years", "tc_basins"]
    ds_seeds = xr.open_mfdataset(fn_tracks, concat_dim="year", combine="nested",
                                 data_vars="minimal", drop_variables=drop_vars)
    yearS = namelist.start_year
    yearE = namelist.end_year
    n_sim = len(fn_tracks)
    ntrks_per_year = namelist.tracks_per_year
    ntrks_per_sim = ntrks_per_year * (yearE - yearS + 1)
    seeds_per_month_basin = ds_seeds['seeds_per_month']
    seeds_per_month = np.nansum(seeds_per_month_basin, axis=1)

    vmax = ds['vmax_trks'].load().data
    # ds['lon_trks'][mask, :].data
    lon_filt = np.full(ds['lon_trks'].shape, np.nan)
    # ds['lat_trks'][mask, :].data
    lat_filt = np.full(ds['lat_trks'].shape, np.nan)
    # ds['vmax_trks'][mask, :].data
    vmax_filt = np.full(ds['vmax_trks'].shape, np.nan)
    # ds['vmax_trks'][mask, :].data
    m_filt = np.full(ds['m_trks'].shape, np.nan)
    lon_trks = ds['lon_trks'].load().data
    lat_trks = ds['lat_trks'].load().data
    m_trks = ds['m_trks'].load().data
    basin_trks = ds['tc_basins'].load().data
    yr_trks = ds['tc_years'].load().data
    mnth_trks = ds['tc_month'].load().data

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
            idxs_lmi = np.argwhere(
                decay_idxs >= np.nanargmax(vmax[i, :])).flatten()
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

    track_time_s = ds['time'].load().data if 'time' in ds.coords else np.arange(vmax_filt.shape[1]) * namelist.output_interval_s
    vmax_idxs = np.full(lon_filt.shape[0], np.nan, dtype=int)
    lat_vmaxs = np.full(lon_filt.shape[0], np.nan)
    model_time_to_lmi_days = np.full(lon_filt.shape[0], np.nan)
    model_lat_lmi_minus_genesis = np.full(lon_filt.shape[0], np.nan)

    for i in range(lon_filt.shape[0]):
        if np.all(np.isnan(vmax_filt[i, :])):
            continue
        vmax_idx = int(np.nanargmax(vmax_filt[i, :]))
        vmax_idxs[i] = vmax_idx
        lat_vmaxs[i] = lat_filt[i, vmax_idx]
        model_time_to_lmi_days[i] = track_time_s[vmax_idx] / (24 * 60 * 60)
        model_lat_lmi_minus_genesis[i] = lat_vmaxs[i] - lat_genesis[i]

    # Load IBTrACS data:
    fn_ib = r"/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/IBTrACS.ALL.v04r01.nc"
    yearS_ib = getattr(namelist, 'obs_start_year', 1980)
    yearE_ib = getattr(namelist, 'obs_end_year', 2020)
    ds_ib = xr.open_dataset(fn_ib)
    dt_ib = np.array(ds_ib['time'][:, 0].values,
                     dtype="datetime64[ms]").astype(object)
    date_mask = np.logical_and(dt_ib >= datetime.datetime(
        yearS_ib, 1, 1), dt_ib <= datetime.datetime(yearE_ib+1, 1, 1))
    ib_lon = ds_ib['lon'].data
    ib_lon[ib_lon < 0] += 360
    ib_lat = ds_ib['lat'].load()
    ib_time = ds_ib['time'].load().data
    usa_wind = ds_ib['usa_wind'].load()
    n_tc_per_year = np.zeros(yearE_ib - yearS_ib + 1)
    n_mtc_per_year = np.zeros(yearE_ib - yearS_ib + 1)
    gen_lon_hist = np.full(dt_ib.shape, np.nan)
    gen_lat_hist = np.full(dt_ib.shape, np.nan)
    track_lon_hist = np.full(ib_lon.shape, np.nan)
    track_lat_hist = np.full(ib_lon.shape, np.nan)
    basin_hist = ds_ib['basin'].load().data[:, 0].astype(str)
    basin_names = np.array(sorted(np.unique(basin_hist)))
    n_tc_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
    pdi_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
    mpd_per_year_basin = np.zeros((len(basin_names), yearE_ib - yearS_ib + 1))
    vmax_tc = np.nanmax(usa_wind, axis=1)
    tc_lmi = np.full(dt_ib.shape, np.nan)
    tc_lat_lmi = np.full(dt_ib.shape, np.nan)
    obs_time_to_lmi_days = np.full(dt_ib.shape, np.nan)
    obs_lat_lmi_minus_genesis = np.full(dt_ib.shape, np.nan)
    for i in range(yearS_ib, yearE_ib + 1, 1):
        mask = ((dt_ib >= datetime.datetime(i, 1, 1)) &
                (dt_ib <= datetime.datetime(i, 12, 31)) &
                (~np.all(np.isnan(usa_wind.data), axis=1)) &
                (ib_lon[:, 0] >= lon_min) &
                (ib_lon[:, 0] <= lon_max))
        mask_f = np.argwhere(mask).flatten()

        n_tc_per_year[i - yearS_ib] = np.sum(mask)
        for (b_idx, b_name) in enumerate(basin_names):
            if b_name[0] == 'S':
                b_mask = ((dt_ib >= datetime.datetime(i-1, 6, 1)) &
                          (dt_ib <= datetime.datetime(i, 6, 30)) &
                          (~np.all(np.isnan(usa_wind.data), axis=1)))
            else:
                b_mask = ((dt_ib >= datetime.datetime(i, 1, 1)) &
                          (dt_ib <= datetime.datetime(i, 12, 31)) &
                          (~np.all(np.isnan(usa_wind.data), axis=1)))
            n_tc_per_year_basin[b_idx, i - yearS_ib] = np.sum(
                b_mask & (vmax_tc >= 34) & (basin_hist == b_name))
            pdi_mask = b_mask & (basin_hist == b_name)
            mpd_per_year_basin[b_idx, i -
                               yearS_ib] = np.sum(np.power(vmax_tc[pdi_mask] / 1.94384, 3))

        # n_mtc_per_year[i - yearS_ib] = np.sum(vmax_tc_yr >= 35)
        vmax_time = usa_wind[mask, :]['time'].load().data
        int_obs = usa_wind[mask, :].data / 1.94384

        for j in range(int(np.sum(mask))):
            if not bool(np.all(np.isnan(usa_wind[mask][j]))):
                lmi_idx = np.nanargmax(usa_wind[mask][j], axis=0)
                tc_lat_lmi[mask_f[j]] = float(ib_lat[mask][j, lmi_idx])
                tc_lmi[mask_f[j]] = float(usa_wind[mask][j, lmi_idx])

                wind_j = usa_wind[mask][j, :].data
                gen_candidates = np.argwhere(wind_j >= OBS_GENESIS_WIND_THRESHOLD_KT).flatten()
                if gen_candidates.size > 0:
                    gen_idx = int(gen_candidates[0])
                else:
                    gen_idx = int(np.nanargmin(np.abs(wind_j - OBS_GENESIS_WIND_THRESHOLD_KT), axis=0))
                gen_lon_hist[mask_f[j]] = ib_lon[mask][j, gen_idx]
                gen_lat_hist[mask_f[j]] = ib_lat[mask][j, gen_idx]
                track_lon_hist[mask_f[j], gen_idx:] = ib_lon[mask][j, gen_idx:]
                track_lat_hist[mask_f[j], gen_idx:] = ib_lat[mask][j, gen_idx:]

                lmi_time = ib_time[mask][j, lmi_idx]
                gen_time = ib_time[mask][j, gen_idx]
                if np.isfinite(gen_lat_hist[mask_f[j]]) and np.isfinite(tc_lat_lmi[mask_f[j]]):
                    obs_lat_lmi_minus_genesis[mask_f[j]] = tc_lat_lmi[mask_f[j]] - gen_lat_hist[mask_f[j]]
                if not np.isnat(lmi_time) and not np.isnat(gen_time):
                    dt_days = (lmi_time - gen_time) / np.timedelta64(1, 'D')
                    if np.isfinite(dt_days) and dt_days >= 0:
                        obs_time_to_lmi_days[mask_f[j]] = dt_days

    # Move longitudes to the eastern hemisphere (0 < lon <= 360)
    gen_lon_hist[gen_lon_hist < 0] += 360
    basin_hist = _normalize_obs_basin_labels(basin_hist, gen_lon_hist, gen_lat_hist)

    # Number of resamplings
    n_ss = 1000

    basin_id = 'GL'
    basin_mask = _basin_mask(basin_trks, basin_id)
    obs_basin_mask = _basin_mask(basin_hist, basin_id)
    lmi_bins = np.arange(35, 206, 10)
    lmi_cbins = np.arange(40, 201, 10)
    vmax_lmi = np.nanmax(vmax_filt * 1.94384, axis=1)
    lmi_pool = vmax_lmi[basin_mask]
    n_obs_lmi = int(np.sum(date_mask & obs_basin_mask))
    h_lmi = _resampled_histograms(lmi_pool, n_obs_lmi, lmi_bins, n_ss)
    mean_lmi, mn_lmi_errN, mn_lmi_errP = _histogram_stats(h_lmi, len(lmi_bins) - 1)

    lmi_obs = tc_lmi[date_mask & obs_basin_mask]
    lmi_obs = lmi_obs[np.isfinite(lmi_obs)]
    h_lmi_obs = np.histogram(lmi_obs, density=True, bins=lmi_bins)[0] if lmi_obs.size > 0 else None

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    if h_lmi_obs is not None:
        ax.plot(lmi_cbins, h_lmi_obs, 'r*', markersize=10)
    ax.bar(lmi_cbins, mean_lmi, width=8,
            yerr=np.stack((mn_lmi_errN, mn_lmi_errP)), error_kw={'elinewidth': 2, 'capsize': 6})
    plt.xlabel('Lifetime Maximum Intensity (kts)')
    plt.ylabel('Density')
    plt.grid()
    if h_lmi_obs is not None:
        plt.legend([obs_label, 'Downscaling'])
    else:
        plt.legend(['Downscaling'])
    plt.xlim([35, 205])
    plt.tight_layout()
    plt.savefig(f"{namelist.base_directory}/{exp_name}/LMI_distribution.png", bbox_inches='tight')

    llmi_bins = np.arange(-35, 0.1, 2.5)
    llmi_cbins = np.arange(-33.5, 0.1, 2.5)
    _plot_llmi_distribution(
        f"{namelist.base_directory}/{exp_name}/LLMI_distribution.png",
        "GL",
        basin_trks,
        basin_hist,
        lat_vmaxs,
        tc_lat_lmi,
        date_mask,
        obs_label,
        llmi_bins,
        llmi_cbins,
        n_ss,
    )

    for basin_id in ["SI", "SP", "AU"]:
        _plot_llmi_distribution(
            f"{namelist.base_directory}/{exp_name}/LLMI_distribution_{basin_id}.png",
            basin_id,
            basin_trks,
            basin_hist,
            lat_vmaxs,
            tc_lat_lmi,
            date_mask,
            obs_label,
            llmi_bins,
            llmi_cbins,
            n_ss,
        )


    diagnostic_basins = ["GL", "SI", "AU", "SP"]
    _plot_lmi_diagnostic_distribution(
        f"{namelist.base_directory}/{exp_name}/LMI_time_from_genesis.png",
        diagnostic_basins,
        model_time_to_lmi_days,
        basin_trks,
        obs_time_to_lmi_days,
        basin_hist,
        date_mask,
        obs_label,
        np.arange(0, 16.1, 1.0),
        "Time from genesis to LMI (days)",
        "Time from genesis to lifetime maximum intensity",
        n_ss,
    )
    _plot_lmi_diagnostic_distribution(
        f"{namelist.base_directory}/{exp_name}/LMI_latitude_displacement.png",
        diagnostic_basins,
        model_lat_lmi_minus_genesis,
        basin_trks,
        obs_lat_lmi_minus_genesis,
        basin_hist,
        date_mask,
        obs_label,
        np.arange(-30, 30.1, 2.5),
        "Latitude of LMI minus genesis latitude (degrees)",
        "Latitude displacement from genesis to LMI",
        n_ss,
    )
    _write_lmi_diagnostic_summary(
        f"{namelist.base_directory}/{exp_name}/LMI_genesis_to_lmi_summary.csv",
        diagnostic_basins,
        model_time_to_lmi_days,
        model_lat_lmi_minus_genesis,
        basin_trks,
        obs_time_to_lmi_days,
        obs_lat_lmi_minus_genesis,
        basin_hist,
        date_mask,
    )
