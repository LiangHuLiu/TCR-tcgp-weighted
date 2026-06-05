#!/usr/bin/env python3
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.optimize import minimize

REPO_ROOT = Path('/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk')
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_THERMO = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/thermo_era5_198001_202112.nc'
DEFAULT_ENV_WIND = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/env_wnd_era5_198001_202112.nc'
DEFAULT_IBTRACS = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/IBTrACS.ALL.v04r01.nc'
DEFAULT_MASK = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/land/SH.nc'
DEFAULT_TRACKS = ['/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112*.nc']
DEFAULT_FEATURE_CACHE = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tcgp_monthly_features_SH_era5_198001_202112.npz'
DEFAULT_OBS_START_YEAR = 1980
DEFAULT_OBS_END_YEAR = 2021
DEFAULT_CURRENT_WEIGHTS = np.array([1, 1, 1, 1], dtype=float)

from genesis import genesis as genesis_core


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit nonnegative tcgp weights (scale, nu, mu, rho, sigma) using a seasonal-cycle objective "
            "for Southern Hemisphere monthly TC climatology."
        )
    )
    parser.add_argument(
        '--thermo',
        default=DEFAULT_THERMO,
        help='Thermodynamic monthly file containing vmax and rh_mid.',
    )
    parser.add_argument(
        '--env-wind',
        default=DEFAULT_ENV_WIND,
        help='Monthly environmental-wind file used to derive xi and shear.',
    )
    parser.add_argument(
        '--ibtracs',
        default=DEFAULT_IBTRACS,
        help='IBTrACS netCDF used for observed monthly SH counts.',
    )
    parser.add_argument(
        '--mask',
        default=DEFAULT_MASK,
        help='Basin mask file defining the SH seeding domain.',
    )
    parser.add_argument('--obs-start-year', type=int, default=DEFAULT_OBS_START_YEAR)
    parser.add_argument('--obs-end-year', type=int, default=DEFAULT_OBS_END_YEAR)
    parser.add_argument('--eps', type=float, default=1.0e-6, help='Small positive number used before log transforms.')
    parser.add_argument('--lat-min', type=float, default=-45.0, help='Minimum latitude for SH genesis domain.')
    parser.add_argument('--lat-max', type=float, default=-3.0, help='Maximum latitude for SH genesis domain.')
    parser.add_argument('--lat-buffer-max', type=float, default=5.0, help='Northern buffer used while computing xi/shear.')
    parser.add_argument('--damping', type=float, default=1.0, help='Optional shrink factor applied to fitted weights before reporting.')
    parser.add_argument('--scale-min', type=float, default=0.2, help='Lower bound for tcgp_weight_scale.')
    parser.add_argument('--scale-max', type=float, default=20.0, help='Upper bound for tcgp_weight_scale.')
    parser.add_argument('--weight-min', type=float, default=0.5, help='Lower bound used when a variable-specific lower bound is not provided.')
    parser.add_argument('--weight-max', type=float, default=2.0, help='Upper bound used when a variable-specific upper bound is not provided.')
    parser.add_argument('--nu-min', type=float, default=None, help='Lower bound for the nu weight.')
    parser.add_argument('--nu-max', type=float, default=None, help='Upper bound for the nu weight.')
    parser.add_argument('--mu-min', type=float, default=None, help='Lower bound for the mu weight.')
    parser.add_argument('--mu-max', type=float, default=None, help='Upper bound for the mu weight.')
    parser.add_argument('--rho-min', type=float, default=None, help='Lower bound for the rho weight.')
    parser.add_argument('--rho-max', type=float, default=None, help='Upper bound for the rho weight.')
    parser.add_argument('--sigma-min', type=float, default=None, help='Lower bound for the sigma weight.')
    parser.add_argument('--sigma-max', type=float, default=None, help='Upper bound for the sigma weight.')
    parser.add_argument('--shape-metric', choices=['prop_rmse', 'jsd'], default='prop_rmse', help='Seasonal-cycle shape metric to optimize.')
    parser.add_argument('--count-penalty', type=float, default=0.1, help='Penalty weight for annual mean count mismatch.')
    parser.add_argument('--reg-penalty', type=float, default=0.02, help='Penalty weight keeping fitted weights near current weights.')
    parser.add_argument('--maxiter', type=int, default=200, help='Maximum optimizer iterations for the seasonal-weight fit.')
    parser.add_argument('--feature-cache', default=None, help='Optional .npz cache file for monthly predictor features.')
    parser.add_argument('--rebuild-cache', action='store_true', help='Recompute monthly predictor features even if the cache file exists.')
    parser.add_argument(
        '--tracks',
        nargs='+',
        default=DEFAULT_TRACKS,
        help='Track files or glob patterns used to compute the ensemble monthly SH baseline.',
    )
    return parser.parse_args()


def _month_counts(month_values):
    month_values = np.asarray(month_values)
    month_values = month_values[np.isfinite(month_values)].astype(int)
    month_values = month_values[(month_values >= 1) & (month_values <= 12)]
    return np.bincount(month_values, minlength=13)[1:13].astype(float)


def load_obs_monthly_counts(fn_ibtracs, start_year, end_year):
    ds = xr.open_dataset(fn_ibtracs)
    dt = np.array(ds['time'][:, 0].values, dtype='datetime64[ms]')
    basin = ds['basin'][:, 0].load().data.astype(str)
    usa_wind = ds['usa_wind'].load().data
    vmax = np.nanmax(usa_wind, axis=1)

    start = np.datetime64(f'{start_year:04d}-01-01')
    end = np.datetime64(f'{end_year + 1:04d}-01-01')
    mask = (
        (dt >= start)
        & (dt < end)
        & np.isin(basin, ['SI', 'SP', 'AU'])
        & np.isfinite(vmax)
        & (vmax >= 34.0)
    )
    months = (dt[mask].astype('datetime64[M]').astype(int) % 12) + 1
    counts = _month_counts(months)
    ds.close()
    return counts


def load_model_monthly_rates(track_patterns):
    track_files = []
    for item in track_patterns:
        matches = sorted(glob.glob(item))
        if matches:
            track_files.extend(matches)
        elif Path(item).is_file():
            track_files.append(item)
    track_files = sorted(dict.fromkeys(track_files))
    if not track_files:
        raise FileNotFoundError('No track files matched the supplied patterns.')

    rates = []
    for fn in track_files:
        ds = xr.open_dataset(fn)
        basins = ds['tc_basins'].load().data.astype(str)
        months = ds['tc_month'].load().data
        years = ds['tc_years'].load().data
        mask = np.isin(basins, ['SI', 'SP', 'AU']) & np.isfinite(months)
        counts = _month_counts(months[mask])
        n_years = len(np.unique(years[np.isfinite(years)]))
        rates.append(counts / max(n_years, 1))
        ds.close()
    return track_files, np.mean(np.vstack(rates), axis=0)


def build_monthly_features(fn_thermo, fn_env_wind, fn_mask, lat_min, lat_max, lat_buffer_max, eps):
    thermo = xr.open_dataset(fn_thermo).sel(lat=slice(lat_min, lat_buffer_max))
    wnd = xr.open_dataset(fn_env_wind).sel(lat=slice(lat_min, lat_buffer_max))

    xi = genesis_core._xi(wnd)
    shear = genesis_core._shear(wnd)
    vpot = thermo['vmax']
    rh = thermo['rh_mid']
    if float(rh.max()) <= 1.5:
        rh = rh * 100.0

    nu = xr.where(((vpot / 40.0) - 1.0) < 0.0, 0.0, (vpot / 40.0) - 1.0)
    mu = xr.where(((xi / 2.0e-5) - 1.0) < 0.0, 0.0, (xi / 2.0e-5) - 1.0)
    rho = xr.where(((rh / 40.0) - 1.0) < 0.0, 0.0, (rh / 40.0) - 1.0)
    sigma = xr.where((1.0 - (shear / 20.0)) < 0.0, 0.0, 1.0 - (shear / 20.0))

    mask = xr.open_dataset(fn_mask)['basin'].astype(float).interp(lat=nu['lat'], lon=nu['lon'], method='nearest').fillna(0).astype(bool)
    lat_mask = (nu['lat'] >= lat_min) & (nu['lat'] <= lat_max)
    domain_mask = mask & lat_mask.broadcast_like(mask)

    lat_weights = xr.DataArray(
        np.cos(np.deg2rad(nu['lat'])),
        coords={'lat': nu['lat']},
        dims=('lat',),
    )
    weights_2d = lat_weights.broadcast_like(domain_mask.astype(float)) * domain_mask.astype(float)

    nu_mon = nu.groupby('time.month').mean().sel(month=np.arange(1, 13))
    mu_mon = mu.groupby('time.month').mean().sel(month=np.arange(1, 13))
    rho_mon = rho.groupby('time.month').mean().sel(month=np.arange(1, 13))
    sigma_mon = sigma.groupby('time.month').mean().sel(month=np.arange(1, 13))

    mask_1d = domain_mask.data.flatten()
    W = weights_2d.data.flatten()[mask_1d]
    W = W / np.sum(W)

    N = len(W)
    X = np.zeros((12, 4, N))
    X[:, 0, :] = nu_mon.data.reshape(12, -1)[:, mask_1d]
    X[:, 1, :] = mu_mon.data.reshape(12, -1)[:, mask_1d]
    X[:, 2, :] = rho_mon.data.reshape(12, -1)[:, mask_1d]
    X[:, 3, :] = sigma_mon.data.reshape(12, -1)[:, mask_1d]

    thermo.close()
    wnd.close()
    return X, W


def resolve_feature_cache(args):
    if args.feature_cache:
        return args.feature_cache
    return DEFAULT_FEATURE_CACHE


def load_or_build_monthly_features(args):
    cache_fn = resolve_feature_cache(args)
    cache_path = Path(cache_fn)
    if cache_path.exists() and not args.rebuild_cache:
        cached = np.load(cache_path)
        return cached['X'], cached['W'], cache_fn, True

    X, W = build_monthly_features(
        args.thermo,
        args.env_wind,
        args.mask,
        args.lat_min,
        args.lat_max,
        args.lat_buffer_max,
        args.eps,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X=X, W=W)
    return X, W, cache_fn, False


def monthly_proportions(values, eps=1.0e-12):
    values = np.asarray(values, dtype=float)
    total = np.sum(values)
    if total <= 0:
        return np.full_like(values, 1.0 / len(values), dtype=float)
    props = values / total
    props = np.clip(props, eps, None)
    return props / np.sum(props)


def js_divergence(p, q, eps=1.0e-12):
    p = monthly_proportions(p, eps)
    q = monthly_proportions(q, eps)
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))


def seasonal_shape_error(model_rate, obs_rate, metric):
    model_prop = monthly_proportions(model_rate)
    obs_prop = monthly_proportions(obs_rate)
    if metric == 'jsd':
        return float(js_divergence(model_prop, obs_prop))
    return float(np.sqrt(np.mean((model_prop - obs_prop) ** 2)))


def predict_monthly_rate(X, W, scale, weights, n_years):
    tcgp = (X[:, 0, :] ** weights[0]) * (X[:, 1, :] ** weights[1]) * \
           (X[:, 2, :] ** weights[2]) * (X[:, 3, :] ** weights[3])
    return scale * np.sum(tcgp * W, axis=1) / n_years


def resolve_weight_bounds(args):
    names = ('nu', 'mu', 'rho', 'sigma')
    bounds = []
    for name in names:
        lower = getattr(args, f'{name}_min')
        upper = getattr(args, f'{name}_max')
        if lower is None:
            lower = args.weight_min
        if upper is None:
            upper = args.weight_max
        if lower > upper:
            raise ValueError(f'Invalid bounds for {name}: lower {lower} > upper {upper}')
        bounds.append((float(lower), float(upper)))
    return bounds


def fit_seasonal_weights(X, W, y_counts, current_weights, scale_bounds, weight_bounds, shape_metric, count_penalty, reg_penalty, obs_years, maxiter):
    y_rate = y_counts / obs_years

    def objective(params):
        scale = params[0]
        weights = params[1:]
        model_rate = predict_monthly_rate(X, W, scale, weights, obs_years)
        shape_err = seasonal_shape_error(model_rate, y_rate, shape_metric)
        count_err = ((np.sum(model_rate) - np.sum(y_rate)) / max(np.sum(y_rate), 1.0e-12)) ** 2
        reg_err = np.mean((weights - current_weights) ** 2)
        return float(shape_err + count_penalty * count_err + reg_penalty * reg_err)

    init_scale = np.clip(np.maximum(np.mean(y_counts), 1.0), scale_bounds[0], scale_bounds[1])
    x0 = np.concatenate([[init_scale], current_weights])
    bounds = [scale_bounds] + list(weight_bounds)
    res = minimize(objective, x0=x0, method='L-BFGS-B', bounds=bounds, options={'maxiter': maxiter})
    if not res.success:
        raise RuntimeError(f'Seasonal fit failed: {res.message}')
    return res.x[0], res.x[1:]


def fit_poisson_weights(X, W, y_counts, current_weights, scale_bounds, weight_bounds):
    def nll(params):
        scale = params[0]
        weights = params[1:]
        lam = predict_monthly_rate(X, W, scale, weights, 1.0)
        lam = np.clip(lam, 1e-12, None)
        return float(np.sum(lam - y_counts * np.log(lam)))

    init_scale = np.clip(np.maximum(np.mean(y_counts), 1.0), scale_bounds[0], scale_bounds[1])
    x0 = np.concatenate([[init_scale], current_weights])
    bounds = [scale_bounds] + list(weight_bounds)
    res = minimize(nll, x0=x0, method='L-BFGS-B', bounds=bounds)
    if not res.success:
        raise RuntimeError(f'Poisson fit failed: {res.message}')
    return res.x[0], res.x[1:]


def fit_scale_only(X, W, y_counts, weights, scale_bounds):
    def nll(scale_arr):
        scale = scale_arr[0]
        lam = predict_monthly_rate(X, W, scale, weights, 1.0)
        lam = np.clip(lam, 1e-12, None)
        return float(np.sum(lam - y_counts * np.log(lam)))

    init_scale = np.clip(np.maximum(np.mean(y_counts), 1.0), scale_bounds[0], scale_bounds[1])
    res = minimize(nll, x0=[init_scale], method='L-BFGS-B', bounds=[scale_bounds])
    if not res.success:
        raise RuntimeError(f'Scale fit failed: {res.message}')
    return float(res.x[0])


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    args = parse_args()
    current_weights = DEFAULT_CURRENT_WEIGHTS.copy()

    X, W, cache_fn, cache_hit = load_or_build_monthly_features(args)
    y_counts = load_obs_monthly_counts(args.ibtracs, args.obs_start_year, args.obs_end_year)
    obs_years = max(args.obs_end_year - args.obs_start_year + 1, 1)
    y_rate = y_counts / obs_years
    track_files, ensemble_rate = load_model_monthly_rates(args.tracks)

    weight_bounds = resolve_weight_bounds(args)
    scale_bounds = (args.scale_min, args.scale_max)

    current_scale = fit_scale_only(X, W, y_counts, current_weights, scale_bounds)
    current_rate = predict_monthly_rate(X, W, current_scale, current_weights, obs_years)

    fitted_scale, fitted_weights = fit_seasonal_weights(
        X, W, y_counts, current_weights, scale_bounds, weight_bounds, args.shape_metric, args.count_penalty, args.reg_penalty, obs_years, args.maxiter
    )
    fitted_weights = current_weights + args.damping * (fitted_weights - current_weights)
    fitted_scale = fit_scale_only(X, W, y_counts, fitted_weights, scale_bounds)
    fitted_rate = predict_monthly_rate(X, W, fitted_scale, fitted_weights, obs_years)

    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    print(f'Feature cache: {cache_fn} ({"hit" if cache_hit else "rebuilt"})')
    print()
    print('Track files used for ensemble baseline:')
    for fn in track_files:
        print(f'  {fn}')
    print()
    print('Observed monthly SH storms/year:')
    print('  ' + ', '.join(f'{m}={v:0.3f}' for m, v in zip(months, y_rate)))
    print()
    print('Ensemble-track monthly baseline:')
    print(f'  Count RMSE={rmse(ensemble_rate, y_rate):0.4f} storms/month')
    print(f'  Shape error ({args.shape_metric})={seasonal_shape_error(ensemble_rate, y_rate, args.shape_metric):0.4f}')
    print()
    print(f'Scale bounds: {scale_bounds}')
    print(f'Weight bounds: {weight_bounds}')
    print()
    print('Proxy note:')
    print('  The fitted tcgp_weight_scale is estimated from the regression proxy to match the domain total count.')
    print('  It provides a flexible baseline scale for the model namelist.')
    print()
    print('Current weights:')
    print(f'  tcgp_weight_scale={current_scale:0.4e}, nu={current_weights[0]:0.4f}, mu={current_weights[1]:0.4f}, rho={current_weights[2]:0.4f}, sigma={current_weights[3]:0.4f}')
    print(f'  Count RMSE={rmse(current_rate, y_rate):0.4f} storms/month')
    print(f'  Shape error ({args.shape_metric})={seasonal_shape_error(current_rate, y_rate, args.shape_metric):0.4f}')
    print()
    print('Seasonal-fit weights:')
    print(f'  tcgp_weight_scale={fitted_scale:0.4e}, nu={fitted_weights[0]:0.4f}, mu={fitted_weights[1]:0.4f}, rho={fitted_weights[2]:0.4f}, sigma={fitted_weights[3]:0.4f}')
    print(f'  Count RMSE={rmse(fitted_rate, y_rate):0.4f} storms/month')
    print(f'  Shape error ({args.shape_metric})={seasonal_shape_error(fitted_rate, y_rate, args.shape_metric):0.4f}')
    print()
    print('Month  Obs/y  Ens/y   Current/y  Fitted/y')
    total_obs_rate = np.sum(y_rate)
    current_scaled = monthly_proportions(current_rate) * total_obs_rate
    fitted_scaled = monthly_proportions(fitted_rate) * total_obs_rate
    for month, obs_v, ens_v, cur_v, fit_v in zip(months, y_rate, ensemble_rate, current_scaled, fitted_scaled):
        print(f'{month:>3}  {obs_v:6.3f}  {ens_v:6.3f}  {cur_v:9.3f}  {fit_v:8.3f}')
    print()
    print('Suggested tcgp_weights = {')
    print(f"    'tcgp_weight_scale': {fitted_scale:0.4e},")
    print(f"    'nu': {fitted_weights[0]:0.4f},")
    print(f"    'mu': {fitted_weights[1]:0.4f},")
    print(f"    'rho': {fitted_weights[2]:0.4f},")
    print(f"    'sigma': {fitted_weights[3]:0.4f},")
    print('}')


if __name__ == '__main__':
    main()