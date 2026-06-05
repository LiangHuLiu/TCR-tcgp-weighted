import dask
import datetime
import numpy as np
import os
import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units

import namelist
from util import input


def _to_mid_month_time_ds(ds: xr.Dataset) -> xr.Dataset:
    """
    Force ds['time'] to be the 15th of each month (00:00).
    Works for both numpy.datetime64 and cftime-based time.
    """
    if "time" not in ds.coords:
        return ds

    ds = ds.copy()
    t = ds["time"].values

    # numpy datetime64 case
    if np.issubdtype(t.dtype, np.datetime64):
        import pandas as pd
        ti = pd.DatetimeIndex(t)
        new_t = pd.to_datetime(
            {"year": ti.year, "month": ti.month, "day": np.full(len(ti), 15, dtype=int)},
            utc=False,
        ).values.astype("datetime64[ns]")
        ds = ds.assign_coords(time=new_t)
        return ds

    # cftime-like object case
    new_t = []
    for x in t:
        try:
            new_t.append(x.replace(day=15, hour=0, minute=0, second=0, microsecond=0))
        except Exception:
            new_t.append(x)
    ds = ds.assign_coords(time=np.array(new_t, dtype=object))
    return ds


# --------------------------------------------------------------------------------------
# DLM configuration derived from namelist.steering_levels and namelist.steering_coefs
# Rule:
#   upper = min(level) where coef > 0
#   lower = max(level) where coef > 0
# --------------------------------------------------------------------------------------
def _get_dlm_levels_and_coefs():
    """
    Derive DLM (upper, lower) levels and their coefficients from the namelist.

    upper = min(level where coef > 0)
    lower = max(level where coef > 0)

    Returns
    -------
    (upper_hpa, lower_hpa, coef_upper, coef_lower)
    """
    levels = [int(x) for x in list(namelist.steering_levels)]
    coefs = [float(x) for x in list(namelist.steering_coefs)]

    if len(levels) != len(coefs):
        raise ValueError(
            f"steering_levels and steering_coefs must have same length. "
            f"Got {len(levels)} vs {len(coefs)}"
        )

    pos = [(lev, c) for lev, c in zip(levels, coefs) if c > 0]
    if len(pos) < 2:
        raise ValueError(
            "Need at least TWO steering levels with coef > 0 to define DLM. "
            f"Got: {pos}"
        )

    upper_hpa = min(lev for lev, _ in pos)
    lower_hpa = max(lev for lev, _ in pos)

    coef_map = {lev: c for lev, c in zip(levels, coefs)}
    coef_upper = float(coef_map[upper_hpa])
    coef_lower = float(coef_map[lower_hpa])

    return upper_hpa, lower_hpa, coef_upper, coef_lower


"""
Returns the name of the file containing environmental wind statistics.
"""
def get_env_wnd_fn():
    fn_out = '%s/env_wnd_%s_%d%02d_%d%02d.nc' % (
        namelist.output_directory, namelist.exp_prefix,
        namelist.start_year, namelist.start_month,
        namelist.end_year, namelist.end_month
    )
    return fn_out


"""
Generates variable names in the monthly mean wind vector.
These are driven by namelist.steering_levels.
"""
def wind_mean_vector_names():
    p_lvls = list(namelist.steering_levels)
    var_names = sum([['ua%s' % int(x), 'va%s' % int(x)] for x in p_lvls], [])
    var_Mean = [x + '_Mean' for x in var_names]
    return var_Mean


"""
Generate list of variable names for monthly mean gradients (DLM gradients).
"""
def wind_gradient_names():
    return ['dudyDLM_Mean', 'dvdxDLM_Mean', 'dzdyDLM_Mean']


"""
Generates variable names in the monthly wind covariance matrix.
These are driven by namelist.steering_levels and match wind_mean_vector_names ordering.
"""
def wind_cov_matrix_names():
    p_lvls = list(namelist.steering_levels)
    var_names = sum([['ua%s' % int(x), 'va%s' % int(x)] for x in p_lvls], [])
    var_Var = [['' for _ in range(len(var_names))] for _ in range(len(var_names))]
    for i in range(len(var_names)):
        for j in range(0, i + 1):
            if i == j:
                var_Var[i][j] = var_names[i] + '_Var'
            else:
                var_Var[i][j] = var_names[i] + '_' + var_names[j] + '_cov'
    return var_Var


"""
Extracts the deep-layer from the wind vector 'env_wnds',
assumed to be 2-D array of dimensions (time, nWLvl).

Uses DLM upper/lower derived from namelist.steering_levels/steering_coefs:
upper=min(level with coef>0), lower=max(level with coef>0)
"""
def deep_layer_winds(env_wnds):
    var_names = wind_mean_vector_names()
    dlm_upper, dlm_lower, _, _ = _get_dlm_levels_and_coefs()

    ua_upper = f'ua{dlm_upper}_Mean'
    va_upper = f'va{dlm_upper}_Mean'
    ua_lower = f'ua{dlm_lower}_Mean'
    va_lower = f'va{dlm_lower}_Mean'

    # Expect these to exist if you included these levels in steering_levels
    if ua_upper not in var_names or va_upper not in var_names or ua_lower not in var_names or va_lower not in var_names:
        raise ValueError(
            f"deep_layer_winds: expected DLM means not found. Need {ua_upper},{va_upper},{ua_lower},{va_lower}. "
            f"Available: {var_names}"
        )

    u_upper = env_wnds[:, var_names.index(ua_upper)]
    v_upper = env_wnds[:, var_names.index(va_upper)]
    u_lower = env_wnds[:, var_names.index(ua_lower)]
    v_lower = env_wnds[:, var_names.index(va_lower)]
    return (u_upper, v_upper, u_lower, v_lower)


"""
Read the mean and covariance of the level winds.
"""
def read_env_wnd_fn(fn_wnd_stat, dt_s=None, dt_e=None):
    var_Mean = wind_mean_vector_names()
    var_Var = wind_cov_matrix_names()
    var_Grad = wind_gradient_names()

    if dt_s is None:
        ds = xr.open_dataset(fn_wnd_stat)
    else:
        ds = xr.open_dataset(fn_wnd_stat).sel(time=slice(dt_s, dt_e))

    wnd_Mean = [ds[x] for x in var_Mean]
    wnd_Grad = [ds[x] for x in var_Grad]
    wnd_Cov = [['' for _ in range(len(var_Mean))] for _ in range(len(var_Mean))]
    for i in range(len(var_Mean)):
        for j in range(len(var_Mean)):
            if j > i:
                wnd_Cov[i][j] = ds[var_Var[j][i]]
            else:
                wnd_Cov[i][j] = ds[var_Var[i][j]]

    return (wnd_Mean, wnd_Cov, wnd_Grad)


"""
Generate wind means/covariances and DLM gradients used by the model.
Writes env_wnd_*.nc once complete.
"""
def gen_wind_mean_cov():
    fn_out = get_env_wnd_fn()
    if os.path.exists(fn_out):
        return

    # Individual control over files being opened
    fns_ua = input._glob_prefix(input.get_u_key())
    fns_va = input._glob_prefix(input.get_v_key())

    lazy_results = []
    for i in range(min(len(fns_ua), len(fns_va))):
        lazy_result = dask.delayed(wnd_stat_wrapper)((fns_ua[i], fns_va[i]))
        lazy_results.append(lazy_result)

    out = dask.compute(*lazy_results)
    out_fns = [x for x in out if x is not None]

    # Combine intermediate files into one dataset
    ds = input._open_fns(out_fns)
    da = ds['wnd_stats']

    var_Mean = wind_mean_vector_names()
    var_Var = sum([[x for x in y if len(x) > 0] for y in wind_cov_matrix_names()], [])
    var_names = var_Mean + var_Var + wind_gradient_names()

    var_dict = {}
    for i in range(len(var_names)):
        var_dict[var_names[i]] = da[:, i, :, :].rename(var_names[i])
    ds.close()

    ds_e = xr.Dataset(data_vars=var_dict)

    # --- Force time to mid-month (YYYY-MM-15) ---
    ds_e = _to_mid_month_time_ds(ds_e)

    ds_e.to_netcdf(fn_out, mode="w")
    print("Saved %s" % fn_out)
    print('Saved %s' % fn_out)

    # Remove intermediate files
    for fn in out_fns:
        os.remove(fn)


def wnd_stat_wrapper(args):
    fn_u, fn_v = args
    print(fn_u, fn_v)

    dt_start, dt_end = input.get_bounding_times()
    ds_ua = input._load_var_daily(fn_u)
    ds_va = input._load_var_daily(fn_v)
    ua = ds_ua[input.get_u_key()]
    va = ds_va[input.get_v_key()]

    # Find all months to average over
    dts = input.convert_to_datetime(ds_ua, ds_ua['time'].values)
    dt_start = max([dt_start, dts[0]])
    t_months = [dt_start]
    while t_months[-1] <= min([dt_end, dts[-1]]):
        cYear = t_months[-1].year
        cMonth = t_months[-1].month
        if cMonth == 12:
            t_months.append(datetime.datetime(cYear + 1, 1, 15))
        else:
            t_months.append(datetime.datetime(cYear, cMonth + 1, 15))

    t_months = t_months[0:-1]
    nMonths = len(t_months)

    if nMonths == 0:
        return

    out = [0] * nMonths
    for i in range(nMonths):
        out[i] = calc_wnd_stat(ua, va, t_months[i])

    # Save results to an intermediate file
    da_wnd = xr.DataArray(
        data=xr.concat(out, dim="time").data,
        dims=['time', 'stat', 'lat', 'lon'],
        coords=dict(
            lon=("lon", ds_ua[input.get_lon_key()].data),
            lat=("lat", ds_ua[input.get_lat_key()].data),
            time=("time", input.convert_from_datetime(ds_ua, t_months))
        )
    )
    ds_wnd = da_wnd.to_dataset(name='wnd_stats')
    fn_ds_wnd = '%s/env_wnd_%s_p%d%02d_%d%02d.nc' % (
        namelist.output_directory, namelist.exp_prefix,
        t_months[0].year, t_months[0].month,
        t_months[-1].year, t_months[-1].month
    )
    ds_wnd.to_netcdf(fn_ds_wnd)
    return fn_ds_wnd


"""
Computes mean and covariance of environmental winds across a month.
Means/covs are computed ONLY for namelist.steering_levels (including your added 200/700).
DLM gradients are computed using DLM upper/lower based on coef>0 rule.
"""
def calc_wnd_stat(ua, va, dt):
    cYear = dt.year
    cMonth = dt.month

    if cMonth == 12:
        tEnd = datetime.datetime(cYear + 1, 1, 1)
    else:
        tEnd = datetime.datetime(cYear, cMonth + 1, 1)

    month_mask = (
        (input.convert_to_datetime(ua, ua['time'].values) >= datetime.datetime(cYear, cMonth, 1)) &
        (input.convert_to_datetime(ua, ua['time'].values) < tEnd)
    )

    lvl = ua[input.get_lvl_key()]

    # If time step is less than one day, group by day.
    dt_step = (np.timedelta64(1, 'D') - (ua['time'][1] - ua['time'][0]).data) / np.timedelta64(1, 's')
    if dt_step < 0:
        ua_month = ua.sel(time=month_mask).groupby("time.day").mean(dim='time')
        va_month = va.sel(time=month_mask).groupby("time.day").mean(dim='time')
        t_unit = 'day'
    else:
        ua_month = ua.sel(time=month_mask)
        va_month = va.sel(time=month_mask)
        t_unit = 'time'

    # Levels to compute stats for: ONLY steering_levels (order preserved)
    steer_levels_hpa = [int(x) for x in list(namelist.steering_levels)]
    if getattr(lvl, 'units', None) in ['millibars', 'hPa']:
        steer_levels_sel = steer_levels_hpa[:]  # select in hPa
    else:
        steer_levels_sel = [lev * 100 for lev in steer_levels_hpa]  # select in Pa

    # Collect time series at each steering level (u then v)
    month_wnds = []
    for lev_sel in steer_levels_sel:
        month_wnds.append(ua_month.sel({input.get_lvl_key(): lev_sel}))
        month_wnds.append(va_month.sel({input.get_lvl_key(): lev_sel}))

    # Mean and covariance across the month
    month_mean_wnds = [0] * len(month_wnds)
    month_var_wnds = [[np.empty(0) for _ in range(len(month_wnds))] for _ in range(len(month_wnds))]

    for i in range(len(month_wnds)):
        month_mean_wnds[i] = month_wnds[i].mean(dim=t_unit)
        for j in range(0, i + 1):
            if i == j:
                month_var_wnds[i][j] = month_wnds[i].var(dim=t_unit)
            else:
                month_var_wnds[i][j] = xr.cov(month_wnds[i], month_wnds[j], dim=t_unit)

    wnd_vars = [[x for x in y if len(x) > 0] for y in month_var_wnds]
    stats = sum(wnd_vars, month_mean_wnds)

    # ------------------------------------------------------------------
    # DLM gradients: derived from coef>0 rule (upper=min level with coef>0; lower=max level with coef>0)
    # ------------------------------------------------------------------
    dlm_upper, dlm_lower, cu, cl = _get_dlm_levels_and_coefs()

    if getattr(lvl, 'units', None) in ['millibars', 'hPa']:
        dlm_upper_sel = dlm_upper
        dlm_lower_sel = dlm_lower
    else:
        dlm_upper_sel = dlm_upper * 100
        dlm_lower_sel = dlm_lower * 100

    ua_upper = ua_month.sel({input.get_lvl_key(): dlm_upper_sel})
    va_upper = va_month.sel({input.get_lvl_key(): dlm_upper_sel})
    ua_lower = ua_month.sel({input.get_lvl_key(): dlm_lower_sel})
    va_lower = va_month.sel({input.get_lvl_key(): dlm_lower_sel})

    uadlm = cu * ua_upper + cl * ua_lower
    vadlm = cu * va_upper + cl * va_lower

    dudy, dvdx, dzdy = compute_mean_vorticity(uadlm, vadlm)
    stats = stats + [dudy, dvdx, dzdy]
    # ------------------------------------------------------------------

    # Package stats into a DataArray
    wnd_stats = np.zeros((len(stats),) + month_mean_wnds[0].shape)
    for i in range(len(stats)):
        wnd_stats[i, :, :] = stats[i]

    wnd_stats = xr.DataArray(
        data=wnd_stats,
        dims=["stat", "lat", "lon"],
        coords=dict(
            lon=(ua[input.get_lon_key()].values),
            lat=(ua[input.get_lat_key()].values)
        )
    )

    return wnd_stats


def compute_mean_vorticity(ua, va):
    """
    Compute DLM mean vorticity gradients with MetPy >=1.0 (units-aware and Dask-safe).

    Returns:
      dudy*10e5, dvdx*10e5, dzdy*10e11  (kept consistent with your previous code behavior)
    """
    lat_name = input.get_lat_key()
    lon_name = input.get_lon_key()

    def _ensure_mps(da: xr.DataArray) -> xr.DataArray:
        if not da.attrs.get('units'):
            da = da.assign_attrs(units='m s-1')
        dq = da.metpy.quantify()
        return dq.metpy.convert_units('m/s')

    def _quantity_to_xarray(q, template: xr.DataArray) -> xr.DataArray:
        if hasattr(q, 'metpy'):
            try:
                return q.metpy.dequantify()
            except Exception:
                pass
        arr = np.asarray(getattr(q, 'magnitude', q))
        return xr.DataArray(arr, coords=template.coords, dims=template.dims)

    u_q = _ensure_mps(ua)
    v_q = _ensure_mps(va)

    # Smooth (units preserved)
    uasm_q = mpcalc.smooth_n_point(u_q, 9, 2)
    vasm_q = mpcalc.smooth_n_point(v_q, 9, 2)

    # dx/dy (meters) from lat/lon (degrees) – use scalar medians for broadcast safety
    lats = np.asarray(uasm_q[lat_name].values) * units.degrees
    lons = np.asarray(uasm_q[lon_name].values) * units.degrees
    dx2d, dy2d = mpcalc.lat_lon_grid_deltas(lons, lats)
    dx_val = np.nanmedian(dx2d.to('meter').magnitude) * units.meter
    dy_val = np.nanmedian(dy2d.to('meter').magnitude) * units.meter

    # Relative vorticity
    vrt_q = mpcalc.vorticity(uasm_q, vasm_q, dx=dx_val, dy=dy_val)

    # Time means
    u_mean_q = uasm_q.mean(dim="time")
    v_mean_q = vasm_q.mean(dim="time")
    vrt_mean_q = vrt_q.mean(dim="time")

    # Gradients (Pint Quantity outputs when deltas are Pint scalars)
    dudy_q, _ = mpcalc.gradient(u_mean_q, deltas=(dy_val, dx_val))
    _, dvdx_q = mpcalc.gradient(v_mean_q, deltas=(dy_val, dx_val))
    dzdy_q, _ = mpcalc.gradient(vrt_mean_q, deltas=(dy_val, dx_val))

    # Wrap back to xarray.DataArray
    dudy = _quantity_to_xarray(dudy_q, u_mean_q)
    dvdx = _quantity_to_xarray(dvdx_q, v_mean_q)
    dzdy = _quantity_to_xarray(dzdy_q, vrt_mean_q)

    # Preserve downstream expectations
    dudy = dudy.assign_coords({'level': 850})
    dvdx = dvdx.assign_coords({'level': 850})
    dzdy = dzdy.assign_coords({'level': 850})

    # Keep your original scaling behavior
    return dudy * 10e5, dvdx * 10e5, dzdy * 10e11