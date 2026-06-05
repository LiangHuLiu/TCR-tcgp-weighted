#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: jzlin@mit.edu
"""
# %%
import datetime
import numpy as np
import xarray as xr
import time

from scipy.interpolate import interp1d

import namelist
from track import env_wind
from util import input, mat, sphere

"""
Generate F from Emanuel et. al. (2006). It is a Fourier series where
the individual wave components have a random phase. In addition, the
kinetic energy power spectrum follows that of geostrophic turublence.
"""


def gen_f(N, T, t, num):
    fs = np.zeros((num, np.size(t)))
    for i in range(0, num):
        n = np.linspace(1, N, N)
        # Zero phase correlation
        xln = np.tile(np.random.rand(N, 1), (1, np.size(t)))
        fs[i, :] = np.sqrt(2 / np.sum(np.power(n, -3))) * \
            np.sum(np.multiply(np.tile(np.power(n, -1.5), (np.size(t), 1)).T,
                               np.sin(2. * np.pi * (np.outer(n, t) / T + xln))), axis=0)
    return (fs)


"""
Seed the generator. Advantage of this method is that processes that
run close to each other will have very different seeds.
"""


def random_seed():
    t = int(time.time() * 1000.0)
    np.random.seed(((t & 0xff000000) >> 24) +
                   ((t & 0x00ff0000) >> 8) +
                   ((t & 0x0000ff00) << 8) +
                   ((t & 0x000000ff) << 24))


class BetaAdvectionTrack:
    """
    Class that defines methods to generate synthetic tracks using a simple
    beta-advection model.
    """

    def __init__(self, fn_wnd_stat, basin, dt_start, dt_track=3600,
                 total_time=15*24*60*60):
        self.fn_wnd_stat = fn_wnd_stat
        self.dt_track = dt_track                # numerical time step (seconds)
        self.total_time = total_time            # total time of track (seconds)
        self.total_steps = int(self.total_time / self.dt_track) + 1
        self.t_s = np.linspace(0, self.total_time, int(
            self.total_time / self.dt_track) + 1)
        self.T_Fs = namelist.T_days*24*60*60    # 15-day period of the fourier series
        self.u_beta = namelist.u_beta           # zonal beta drift speed
        self.v_beta = namelist.v_beta           # meridional beta drift speed
        self.nLvl = len(namelist.steering_levels)
        self.nWLvl = self.nLvl * 2
        self.nGLvl = 3                          # Fixed number of gradient fields
        self.dt_start = dt_start
        self.basin = basin
        self.var_names = env_wind.wind_mean_vector_names()
        self.u_Mean_idxs = np.zeros(self.nLvl).astype(int)
        self.v_Mean_idxs = np.zeros(self.nLvl).astype(int)
        p_lvls = namelist.steering_levels
        for i in range(self.nLvl):
            self.u_Mean_idxs[i] = int(self.var_names.index(
                'ua' + str(p_lvls[i]) + '_Mean'))
            self.v_Mean_idxs[i] = int(self.var_names.index(
                'va' + str(p_lvls[i]) + '_Mean'))
        self._load_wnd_stat()

    def _interp_basin_field(self, var):
        lon_b, lat_b, var_b = self.basin.transform_global_field(
            self.wnd_lon, self.wnd_lat, var)
        return mat.interp2_fx(lon_b, lat_b, np.nan_to_num(var_b))

    def _load_wnd_stat(self):
        wnd_Mean, wnd_Cov, wnd_Grad = env_wind.read_env_wnd_fn(self.fn_wnd_stat)
        self.wnd_Mean_Fxs = [0]*len(wnd_Mean)
        self.wnd_Grad_Fxs = [0]*len(wnd_Grad)
        self.wnd_Cov_Fxs = [
            ['' for i in range(len(wnd_Cov))] for j in range(len(wnd_Cov[0]))]
        ds = xr.open_dataset(self.fn_wnd_stat)
        self.datetime_start = input.convert_to_datetime(
            ds, np.array([self.dt_start]))
        self.wnd_lon = wnd_Mean[0]['lon']
        self.wnd_lat = wnd_Mean[0]['lat']

        # Since xarray interpolation is slow, use our own 2-D interpolation.
        # Only create interpolation functions for the lower trianglular matrix.
        for i in range(len(wnd_Mean)):
            self.wnd_Mean_Fxs[i] = self._interp_basin_field(
                wnd_Mean[i].interp(time=self.dt_start))
            for j in range(len(wnd_Mean)):
                if j <= i:
                    self.wnd_Cov_Fxs[i][j] = self._interp_basin_field(
                        wnd_Cov[i][j].interp(time=self.dt_start))
        for i in range(len(wnd_Grad)):
            self.wnd_Grad_Fxs[i] = self._interp_basin_field(
                wnd_Grad[i].interp(time=self.dt_start))

    def interp_wnd_mean_cov(self, clon, clat, ct):
        wnd_mean = np.zeros(self.nWLvl)
        wnd_cov = np.zeros((self.nWLvl, self.nWLvl))
        # Only interpolate the lower trianglular matrix.
        for i in range(0, self.nWLvl):
            wnd_mean[i] = self.wnd_Mean_Fxs[i].ev(clon, clat)
            for j in range(0, self.nWLvl):
                if j <= i:
                    wnd_cov[i, j] = self.wnd_Cov_Fxs[i][j].ev(clon, clat)

        for i in range(0, self.nWLvl):
            for j in range(i, self.nWLvl):
                wnd_cov[i, j] = wnd_cov[j, i]

        return (wnd_mean, wnd_cov)

    def interp_grad_clim(self, clon, clat, ct):
        wnd_grad = np.zeros(self.nGLvl)
        for i in range(0, self.nGLvl):
            wnd_grad[i] = self.wnd_Grad_Fxs[i].ev(clon, clat)

        return wnd_grad

    def _expand_steering_coefs(self, steering_coefs):
        """
        If coupled_fast provides 2 coefs (upper/lower), expand to nLvl coefs
        using namelist.steering_coefs as the within-layer distribution.
        If steering_coefs already matches nLvl, return it.
        If steering_coefs is None, use namelist.steering_coefs directly.
        """
        # baseline distribution across all levels (uncoupled default)
        base = np.asarray(namelist.steering_coefs, dtype=float)

        if base.size != self.nLvl:
            raise ValueError(
                f"namelist.steering_coefs length ({base.size}) != number of steering_levels ({self.nLvl}). "
                f"steering_levels={namelist.steering_levels}, namelist.steering_coefs={base}"
            )

        if steering_coefs is None:
            return base

        sc = np.asarray(steering_coefs, dtype=float)

        # Case 1: coupled already provides per-level weights
        if sc.size == self.nLvl:
            return sc

        # Case 2: coupled provides two weights -> interpret as upper/lower totals
        if sc.size == 2:
            w_upper, w_lower = sc[0], sc[1]

            levels = np.asarray(namelist.steering_levels, dtype=float)

            # Define "upper" vs "lower" groups.
            # Here: upper = levels <= 500 hPa, lower = levels > 500 hPa
            upper_mask = levels <= 500
            lower_mask = ~upper_mask

            # Use namelist base distribution inside each group
            base_upper = base[upper_mask]
            base_lower = base[lower_mask]

            # Normalise within each group (avoid divide-by-zero)
            su = base_upper.sum()
            sl = base_lower.sum()

            out = np.zeros(self.nLvl, dtype=float)
            if su > 0:
                out[upper_mask] = w_upper * (base_upper / su)
            # If su==0, distribute equally among upper levels
            elif upper_mask.any():
                out[upper_mask] = w_upper / upper_mask.sum()

            if sl > 0:
                out[lower_mask] = w_lower * (base_lower / sl)
            elif lower_mask.any():
                out[lower_mask] = w_lower / lower_mask.sum()

            return out

        raise ValueError(
            f"steering_coefs length ({sc.size}) is not supported. "
            f"Expected 2 (upper/lower) or {self.nLvl} (per-level). Got {sc}."
        )

    """ Generate the random Fourier Series """

    def gen_synthetic_f(self, N_series=15):
        #N_series = 15                      # number of sine waves
        return (gen_f(N_series, self.T_Fs, self.t_s, self.nWLvl))

    """ Calculate environmental winds at a point and time. """

    def _env_winds(self, clon, clat, ts):
        if np.isnan(clon) or np.isnan(ts):
            return np.zeros(self.nWLvl)

        ct = self.datetime_start + datetime.timedelta(seconds=ts)
        wnd_mean, wnd_cov = self.interp_wnd_mean_cov(clon, clat, ct)

        if namelist.data_ts == 'monthly':
            try:
                wnd_A = np.linalg.cholesky(wnd_cov)
            except np.linalg.LinAlgError as err:
                print(self.dt_start)
                return np.zeros(self.nWLvl)
            wnds = wnd_mean + np.matmul(wnd_A, self.Fs_i(ts))
            return wnds

        elif namelist.data_ts == '6-hourly':
            # Use unmodified wind information from env_wnd file
            wnds = wnd_mean
            return wnds

    """ Calculate climatological vorticity gradients at a point and time """

    def _clim_winds(self, clon, clat, ts):
        if np.isnan(clon) or np.isnan(ts):
            return np.zeros(self.nGLvl)

        ct = self.datetime_start + datetime.timedelta(seconds=ts)
        wnd_grad = self.interp_grad_clim(clon, clat, ct)
        return wnd_grad

    def _validate_steering(self, steering_coefs):
        """
        Ensure steering_coefs matches the number of steering levels.
        If steering_coefs is None, pull from namelist.
        """
        if steering_coefs is None:
            steering_coefs = np.asarray(namelist.steering_coefs, dtype=float)
        else:
            steering_coefs = np.asarray(steering_coefs, dtype=float)

        if steering_coefs.size != self.nLvl:
            raise ValueError(
                f"steering_coefs length ({steering_coefs.size}) != "
                f"number of steering_levels ({self.nLvl}). "
                f"steering_levels={namelist.steering_levels}, "
                f"steering_coefs={steering_coefs}"
            )
        return steering_coefs

    """ Calculate the translational speeds from the beta advection model """

    def _step_bam_track(self, clon, clat, ts, steering_coefs, gradient_coefs):
        # Include a hard stop for latitudes above 80 degrees.
        # Ensures that solve_ivp does not go past the domain bounds.
        if np.abs(clat) >= 80:
            return (np.zeros(2), np.zeros(self.nWLvl))
        wnds = self._env_winds(clon, clat, ts)
        # steering_coefs = self._validate_steering(steering_coefs)
        steering_coefs = self._expand_steering_coefs(steering_coefs)
        u_beta, v_beta = self._calc_beta_motion(clon, clat, ts, steering_coefs, gradient_coefs)
        v_bam = np.zeros(2)
        w_lat = np.cos(np.deg2rad(clat))
        v_beta_sgn = np.sign(clat) * self.v_beta
        v_bam[0] = np.dot(wnds[self.u_Mean_idxs], steering_coefs) + self.u_beta * w_lat
        v_bam[1] = np.dot(wnds[self.v_Mean_idxs], steering_coefs) + v_beta_sgn * w_lat
        return(v_bam, wnds)

    """ Calculate the steering coefficients. """

    def _calc_steering_coefs(self):
        assert len(namelist.steering_coefs) == len(namelist.steering_levels)
        steering_coefs = np.array(namelist.steering_coefs)
        return steering_coefs

    """ Calculate gradient coefficients """
    def _calc_gradient_coefs(self):
        gradient_coefs = np.array(namelist.gradient_coefs)
        return gradient_coefs

    """ Calculate beta motion """
    def _calc_beta_motion(self, clon, clat, ts, steering_coefs, gradient_coefs):
        """
        Calculate beta motion using 3 climatological gradient predictors plus
        scalar steering-flow components uS, vS computed as weighted sums across
        steering_levels using steering_coefs.
        """
        wnds = self._env_winds(clon, clat, ts)
        # steering_coefs = self._validate_steering(steering_coefs)
        steering_coefs = self._expand_steering_coefs(steering_coefs)
        # --- scalar steering flow components (keeps wnd_grad length = 5) ---
        # uS, vS are weighted sums across the steering levels:
        uS = float(np.dot(wnds[self.u_Mean_idxs], steering_coefs))
        vS = float(np.dot(wnds[self.v_Mean_idxs], steering_coefs))

        # 3 fixed climatological gradients + (uS, vS) => 5 predictors
        wnd_grad = np.append(self._clim_winds(clon, clat, ts), np.array([uS, vS], dtype=float))

        # scaling (length 5, consistent with predictors above)
        wnd_grad = wnd_grad * np.array([10e5, 10e5, 10e11, 1.0, 1.0], dtype=float)

        # prepend intercept => length 6 total, matches gradient_coefs shape (2,6)
        wnd_grad = np.append(np.array([1.0], dtype=float), wnd_grad)

        u_beta, v_beta = np.dot(wnd_grad, gradient_coefs.T)
        return u_beta, v_beta

    """ Generate a track with a starting position of (clon, clat) """

    def gen_track(self, clon, clat):
        # Make sure that tracks are sufficiently randomized.
        random_seed()

        # Create the weights for the beta-advection model (across time).
        self.Fs = self.gen_synthetic_f()
        self.Fs_i = interp1d(self.t_s, self.Fs, axis=1)

        track = np.full((self.total_steps+1, 2), np.nan)
        wind_track = np.full((self.total_steps, self.nWLvl), np.nan)
        v_trans_track = np.full((self.total_steps, 2), np.nan)

        track[0, 0] = clon
        track[0, 1] = clat
        lonC, latC = clon, clat
        for ts in range(0, self.total_steps):
            (v_bam, wind_track[ts, :]) = self._step_bam_track(
                lonC, latC, ts,
                self._calc_steering_coefs(),
                self._calc_gradient_coefs())
            v_trans_track[ts] = v_bam
            dx = v_bam[0] * self.dt_track
            dy = v_bam[1] * self.dt_track
            (lonC, latC) = sphere.to_sphere_dist(lonC, latC, dx, dy)
            track[ts+1, 0] = lonC
            track[ts+1, 1] = latC

            if not self.basin.in_basin(lonC, latC, 1):
                break

        return (track[:-1, :], v_trans_track, wind_track)
