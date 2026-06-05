#!/usr/bin/env python3
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import namelist


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Recommend updated namelist.tcgp_monthly_scale_SH values by comparing "
            "modeled monthly TC counts against IBTrACS monthly climatology."
        )
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=None,
        help=(
            "Track files or glob patterns to include. Defaults to the current experiment's "
            "tracks_* files under namelist.base_directory/namelist.exp_name."
        ),
    )
    parser.add_argument(
        "--ibtracs",
        default=str(Path(REPO_ROOT) / "data" / "IBTrACS.ALL.v04r01.nc"),
        help="Path to the IBTrACS netCDF file.",
    )
    parser.add_argument(
        "--basins",
        nargs="+",
        default=["SI", "AU", "SP"],
        help="Model/observed basin IDs to include in the SH monthly climatology.",
    )
    parser.add_argument(
        "--obs-start-year",
        type=int,
        default=getattr(namelist, "obs_start_year", 1980),
        help="First observed year to include.",
    )
    parser.add_argument(
        "--obs-end-year",
        type=int,
        default=getattr(namelist, "obs_end_year", 2021),
        help="Last observed year to include.",
    )
    parser.add_argument(
        "--damping",
        type=float,
        default=0.6,
        help="Exponent applied to the obs/model ratio before updating the monthly scale.",
    )
    parser.add_argument(
        "--clip-min",
        type=float,
        default=0.7,
        help="Lower bound for the suggested monthly multipliers.",
    )
    parser.add_argument(
        "--clip-max",
        type=float,
        default=1.3,
        help="Upper bound for the suggested monthly multipliers.",
    )
    parser.add_argument(
        "--min-model-rate",
        type=float,
        default=0.02,
        help="Floor for modeled storms/month/year before ratio calculation to avoid blow-ups.",
    )
    return parser.parse_args()


def _default_track_patterns():
    startdate = f"{namelist.start_year}{namelist.start_month:02d}"
    enddate = f"{namelist.end_year}{namelist.end_month:02d}"
    return [
        f"{namelist.base_directory}/{namelist.exp_name}/tracks_*_{namelist.exp_prefix}_{startdate}_{enddate}*.nc"
    ]


def _expand_track_files(patterns):
    expanded = []
    for item in patterns or _default_track_patterns():
        matches = sorted(glob.glob(item))
        if matches:
            expanded.extend(matches)
        elif Path(item).is_file():
            expanded.append(item)
    expanded = sorted(dict.fromkeys(expanded))
    if not expanded:
        raise FileNotFoundError("No track files found for the supplied --tracks patterns.")
    return expanded


def _counts_from_months(month_values):
    month_values = np.asarray(month_values)
    month_values = month_values[np.isfinite(month_values)].astype(int)
    month_values = month_values[(month_values >= 1) & (month_values <= 12)]
    counts = np.bincount(month_values, minlength=13)[1:13].astype(float)
    return counts


def load_model_monthly_rate(track_files, basins):
    per_file_rates = []
    for fn in track_files:
        ds = xr.open_dataset(fn)
        tc_month = ds["tc_month"].load().data
        tc_basins = ds["tc_basins"].load().data.astype(str)
        tc_years = ds["tc_years"].load().data
        mask = np.isin(tc_basins, basins) & np.isfinite(tc_month)
        counts = _counts_from_months(tc_month[mask])
        if "year" in ds.coords:
            n_years = int(ds["year"].size)
        else:
            valid_years = tc_years[np.isfinite(tc_years)]
            n_years = len(np.unique(valid_years.astype(int)))
        per_file_rates.append(counts / max(n_years, 1))
        ds.close()
    return np.mean(per_file_rates, axis=0)


def load_obs_monthly_rate(fn_ibtracs, basins, start_year, end_year):
    ds_ib = xr.open_dataset(fn_ibtracs)
    dt_ib = np.array(ds_ib["time"][:, 0].values, dtype="datetime64[ms]")
    basin_hist = ds_ib["basin"][:, 0].load().data.astype(str)
    usa_wind = ds_ib["usa_wind"].load().data
    vmax_tc = np.nanmax(usa_wind, axis=1)

    start = np.datetime64(f"{start_year:04d}-01-01")
    end = np.datetime64(f"{end_year + 1:04d}-01-01")
    mask = (
        (dt_ib >= start)
        & (dt_ib < end)
        & np.isin(basin_hist, basins)
        & np.isfinite(vmax_tc)
        & (vmax_tc >= 34)
    )

    months = (dt_ib[mask].astype("datetime64[M]").astype(int) % 12) + 1
    counts = _counts_from_months(months)
    ds_ib.close()
    return counts / max(end_year - start_year + 1, 1)


def suggest_monthly_scale(current_scale, model_rate, obs_rate, damping, clip_min, clip_max, min_model_rate):
    model_safe = np.maximum(model_rate, min_model_rate)
    ratios = np.divide(obs_rate, model_safe, out=np.ones_like(obs_rate), where=model_safe > 0)
    raw = current_scale * np.power(ratios, damping)
    clipped = np.clip(raw, clip_min, clip_max)

    weighted_current = float(np.sum(model_rate * current_scale))
    weighted_new = float(np.sum(model_rate * clipped))
    if weighted_new > 0:
        clipped = clipped * (weighted_current / weighted_new)
    clipped = np.clip(clipped, clip_min, clip_max)
    return ratios, clipped


def _fmt(arr):
    return "[" + ", ".join(f"{x:0.3f}" for x in arr) + "]"


def main():
    args = _parse_args()
    track_files = _expand_track_files(args.tracks)
    current_scale = np.asarray(getattr(namelist, "tcgp_monthly_scale_SH", np.ones(12)), dtype=float)
    if current_scale.size != 12:
        raise ValueError("namelist.tcgp_monthly_scale_SH must have length 12.")

    model_rate = load_model_monthly_rate(track_files, args.basins)
    obs_rate = load_obs_monthly_rate(args.ibtracs, args.basins, args.obs_start_year, args.obs_end_year)
    ratios, suggested = suggest_monthly_scale(
        current_scale,
        model_rate,
        obs_rate,
        args.damping,
        args.clip_min,
        args.clip_max,
        args.min_model_rate,
    )

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    print("Tracks used:")
    for fn in track_files:
        print(f"  {fn}")
    print(f"Basins: {args.basins}")
    print(f"Observed period: {args.obs_start_year}-{args.obs_end_year}")
    print()
    print("Month  Model/y  Obs/y  Obs/Model  Current  Suggested")
    for i, month in enumerate(months):
        print(
            f"{month:>3}  {model_rate[i]:7.3f}  {obs_rate[i]:6.3f}  {ratios[i]:9.3f}  "
            f"{current_scale[i]:7.3f}  {suggested[i]:9.3f}"
        )
    print()
    print(f"Current tcgp_monthly_scale_SH = {_fmt(current_scale)}")
    print(f"Suggested tcgp_monthly_scale_SH = {_fmt(suggested)}")


if __name__ == "__main__":
    main()
