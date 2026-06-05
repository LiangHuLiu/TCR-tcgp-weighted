import dask
import numpy as np
import xarray as xr

import metpy.calc as mpcalc
import metpy.constants as mpconst
from metpy.units import units  # ensure MetPy units available

import namelist
from util import input


# def stats(name, da):
#     da2 = da.load()
#     print(
#         name,
#         "min:", float(da2.min()),
#         "max:", float(da2.max()),
#         "nan_frac:", float(da2.isnull().mean())
#     )



def _tcgp(vpot, xi, rh, shear):
    """
    TC genesis parameter calculation.

    Robust handling:
    - accepts xr.DataArray or numpy arrays
    - wraps numpy arrays into DataArray using template lat/lon
    - if time lengths differ and no time coords exist (numpy), trims by position
    """

    def _pick_template(*arrs):
        for a in arrs:
            if isinstance(a, xr.DataArray):
                return a
        return None

    def _ensure_time_dim(da: xr.DataArray) -> xr.DataArray:
        if 'time' in da.dims:
            return da
        for cand in ('month', 'mon', 't', 'date', 'Time'):
            if cand in da.dims:
                return da.rename({cand: 'time'})
        return da

    def _wrap_like(a, template: xr.DataArray, name: str) -> xr.DataArray:
        """Wrap numpy/dask arrays into xr.DataArray with template dims/coords where possible."""
        if isinstance(a, xr.DataArray):
            return a

        if template is None:
            raise TypeError(
                f"_tcgp: '{name}' is {type(a)} but no xr.DataArray template available."
            )

        a = np.asarray(a)
        # Expect (time, lat, lon) for this pipeline
        if a.ndim != template.ndim:
            raise ValueError(f"_tcgp: '{name}' ndim {a.ndim} != template ndim {template.ndim}")

        # Build coords: take lat/lon from template; time may not match length (handled later)
        coords = {}
        dims = list(template.dims)

        # Copy non-time coords if the sizes match
        for d in dims:
            if d != 'time' and d in template.coords and template.sizes[d] == a.shape[dims.index(d)]:
                coords[d] = template.coords[d]

        # Always set dims. Set coords for time only if length matches; otherwise omit for now.
        if 'time' in dims and template.sizes.get('time', None) == a.shape[dims.index('time')]:
            coords['time'] = template.coords['time']

        return xr.DataArray(a, dims=dims, coords=coords, name=name)

    # Choose template from available DataArrays
    template = _pick_template(vpot, xi, shear, rh)

    # Wrap inputs (if numpy)
    vpot = _wrap_like(vpot, template, "vpot")
    xi = _wrap_like(xi, template, "xi")
    shear = _wrap_like(shear, template, "shear")
    rh = _wrap_like(rh, template, "rh")

    # Standardize time dimension naming
    vpot = _ensure_time_dim(vpot)
    xi = _ensure_time_dim(xi)
    shear = _ensure_time_dim(shear)
    rh = _ensure_time_dim(rh)

    # If all have time coordinates, align by coords (best)
    have_time_coords = all(
        isinstance(a, xr.DataArray) and ('time' in a.dims) and ('time' in a.coords)
        for a in (vpot, xi, rh, shear)
    )


    if have_time_coords:
        # Keep vpot.time as the master (thermo time); do NOT drop months.
        master_time = vpot["time"]
        xi = xi.reindex(time=master_time)
        rh = rh.reindex(time=master_time)
        shear = shear.reindex(time=master_time)

    else:
        # Positional trimming (for numpy-wrapped arrays without time coords)
        if 'time' in vpot.dims and 'time' in xi.dims and 'time' in rh.dims and 'time' in shear.dims:
            nt = min(vpot.sizes['time'], xi.sizes['time'], rh.sizes['time'], shear.sizes['time'])
            vpot = vpot.isel(time=slice(0, nt))
            xi = xi.isel(time=slice(0, nt))
            rh = rh.isel(time=slice(0, nt))
            shear = shear.isel(time=slice(0, nt))

    # stats("vpot", vpot)
    # stats("xi", xi)
    # stats("rh", rh)
    # stats("shear", shear)

    def _lat_coord_name(da: xr.DataArray) -> str | None:
        for name in ("lat", "latitude"):
            if name in da.coords:
                return name
        return None

    def _apply_sh_monthly_scale(tcgp_da: xr.DataArray) -> xr.DataArray:
        month_scales = getattr(namelist, "tcgp_monthly_scale_SH", None)
        if not month_scales or "time" not in tcgp_da.coords:
            return tcgp_da

        if len(month_scales) != 12:
            raise ValueError("namelist.tcgp_monthly_scale_SH must contain 12 monthly values.")

        lat_name = _lat_coord_name(tcgp_da)
        if lat_name is None:
            return tcgp_da

        months = tcgp_da["time"].dt.month
        scale_lookup = xr.DataArray(
            np.asarray(month_scales, dtype=float),
            dims=("month",),
            coords={"month": np.arange(1, 13)},
        )
        month_scale = scale_lookup.sel(month=months).rename({"month": "time"})
        sh_mask = tcgp_da[lat_name] < 0
        return tcgp_da * xr.where(sh_mask, month_scale, 1.0)

    # Compute components
    nu = xr.where(((vpot / 40) - 1) < 0, 0, (vpot / 40) - 1)
    mu = xr.where(((xi / 2e-5) - 1) < 0, 0, (xi / 2e-5) - 1)
    rho = xr.where(((rh / 40) - 1) < 0, 0, (rh / 40) - 1)
    sigma = xr.where((1 - (shear / 20)) < 0, 0, 1 - (shear / 20))

    
    # stats("nu", nu)
    # stats("mu", mu)
    # stats("rho", rho)
    # stats("sigma", sigma)


    # Preserve master time axis
    mu, rho, sigma = xr.align(mu, rho, sigma, join="left")
    mu = mu.reindex(time=nu.time)
    rho = rho.reindex(time=nu.time)
    sigma = sigma.reindex(time=nu.time)

    tcgp = (
        namelist.tcgp_weight_scale
        * (nu ** namelist.tcgp_weights["nu"])
        * (mu ** namelist.tcgp_weights["mu"])
        * (rho ** namelist.tcgp_weights["rho"])
        * (sigma ** namelist.tcgp_weights["sigma"])
    )
    tcgp = _apply_sh_monthly_scale(tcgp)
    return tcgp.metpy.dequantify()


def _xi(ds: xr.Dataset):
    r"""
    Calculate ratio of 850-hPa absolute vorticity to normalised gradient of
    700 hPa absolute vorticity.

    .. math::
        \xi = \frac{|\eta_{850}|}{\beta_{*}(R / 2\Omega)}

    where:
    - :math:`\eta_{850}` is the 850 hPa absolute vorticity
    - :math:`\beta_{*}` is the meridional gradient of 700 hPa absolute vorticity
    - :math:`R` is the radius of the Earth
    - :math:`\Omega` is the rotational frequency of the Earth

    :param ds: `xr.Dataset` containing monthly mean wind data at 850, 700 hPa
    :return: `xr.Dataarray` containing values of vorticity ratio :math:`\xi`
    :rtype: xr.DataArray
    """

    # --- Helpers (MetPy-only) ---
    def _ensure_mps(da: xr.DataArray) -> xr.DataArray:
        """Attach/convert wind to m/s for MetPy ≥1.0."""
        if not da.attrs.get('units'):
            da = da.assign_attrs(units='m s-1')
        dq = da.metpy.quantify()
        return dq.metpy.convert_units('m/s')

    def _quantity_to_xarray(q, template: xr.DataArray) -> xr.DataArray:
        """Wrap a Pint Quantity back into xarray.DataArray using template dims/coords."""
        if hasattr(q, 'metpy'):
            try:
                return q.metpy.dequantify()
            except Exception:
                pass
        arr = np.asarray(getattr(q, 'magnitude', q))
        return xr.DataArray(arr, coords=template.coords, dims=template.dims)

    # Earth constants as floats (avoid unit-mixing in xr ops)
    R_val = float(mpconst.earth_avg_radius.to('meter').magnitude)              # meters
    omega_val = float(mpconst.earth_avg_angular_vel.to('1/second').magnitude)  # s^-1

    # Winds needed
    u700 = ds['ua700_Mean']
    v700 = ds['va700_Mean']
    u850 = ds['ua850_Mean']
    v850 = ds['va850_Mean']

    # Quantify and convert to m/s
    u700_q = _ensure_mps(u700)
    v700_q = _ensure_mps(v700)
    u850_q = _ensure_mps(u850)
    v850_q = _ensure_mps(v850)

    # Coordinate names
    lat_name = input.get_lat_key()
    lon_name = input.get_lon_key()

    # Grid spacing (meters) from lat/lon (degrees) → scalar medians
    lats = np.asarray(u700_q[lat_name].values) * units.degrees
    lons = np.asarray(u700_q[lon_name].values) * units.degrees
    dx2d, dy2d = mpcalc.lat_lon_grid_deltas(lons, lats)
    dx_val = np.nanmedian(dx2d.to('meter').magnitude) * units.meter
    dy_val = np.nanmedian(dy2d.to('meter').magnitude) * units.meter

    # --- 700 hPa absolute vorticity = relative vorticity + Coriolis ---
    rv700_q = mpcalc.vorticity(u700_q, v700_q, dx=dx_val, dy=dy_val)  # Pint Quantity
    rv700 = _quantity_to_xarray(rv700_q, u700)                        # xarray.DataArray

    # Coriolis parameter f(φ) for 1D lat, broadcast to 2D (lat, lon)
    f_1d = mpcalc.coriolis_parameter(lats).to('1/second').magnitude    # (lat,)
    f_2d = np.broadcast_to(f_1d[:, None], rv700.shape)                 # (lat, lon)
    f_da = xr.DataArray(f_2d, coords=rv700.coords, dims=rv700.dims)

    avrt700 = rv700 + f_da

    # Meridional gradient of 700-hPa absolute vorticity
    # IMPORTANT: pass axis indices (not names) plus scalar deltas
    lat_axis = avrt700.dims.index(lat_name)
    lon_axis = avrt700.dims.index(lon_name)
    dedy_q, _ = mpcalc.gradient(
        avrt700,
        axes=(lat_axis, lon_axis),
        deltas=(dy_val, dx_val)
    )
    dedy = _quantity_to_xarray(dedy_q, u700)

    # Clamp beta
    beta = xr.where(dedy < 5e-12, 5e-12, dedy)

    # --- 850 hPa absolute vorticity = relative vorticity + Coriolis ---
    rv850_q = mpcalc.vorticity(u850_q, v850_q, dx=dx_val, dy=dy_val)
    rv850 = _quantity_to_xarray(rv850_q, u850)
    avrt850 = rv850 + f_da  # same f(φ) field

    # xi = |eta_850| / (beta * (R / (2*Omega)))
    xi = np.abs(avrt850) / (beta * (R_val / (2.0 * omega_val)))

    # Smooth and return
    xi = mpcalc.smooth_n_point(xi, 9, 2)
    return xi.metpy.dequantify()


def _shear(ds: xr.Dataset):
    """
    Calculate magnitude of vertical wind shear

    :param ds: _description_
    :type ds: _type_
    :return: _description_
    :rtype: _type_
    """
    ua200 = ds['ua200_Mean']
    va200 = ds['va200_Mean']
    ua850 = ds['ua850_Mean']
    va850 = ds['va850_Mean']

    shear = np.sqrt((ua200 - ua850)**2 + (va200 - va850)**2)
    shear = mpcalc.smooth_n_point(shear, 9, 2)
    return shear.metpy.dequantify()