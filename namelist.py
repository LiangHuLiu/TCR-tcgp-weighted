import os
import numpy as np

"""
Namelist file that serves as the configuration file for the TC-risk model.
"""

# ########################## ERA5 File System Parameters ###########################
src_directory = os.path.dirname(os.path.abspath(__file__))
base_directory = '%s/data/ACCESS-CM2/ssp126' % src_directory
output_directory = '%s/data/ACCESS-CM2/ssp126' % src_directory
exp_name = "SH_2060_2099_tcgp"
# For now, we support either 'GCM' or 'ERA5'. Different file types and variable
# names can be added by modifying the "input.py" file and adding the appropriate
# variable key words in the structure var_keys.
dataset_type = 'GCM'
exp_prefix = 'ssp126'

########################## GCM File System Parameters ###########################
# src_directory = os.path.dirname(os.path.abspath(__file__))
# base_directory = '%s/data/era5' % src_directory
# output_directory = '%s/data/era5' % src_directory
# exp_name = "SH_1980_2021_tcgp_weight_lat_weight_v4_cd_land_inland_wa"
# # For now, we support either 'GCM' or 'ERA5'. Different file types and variable
# # names can be added by modifying the "input.py" file and adding the appropriate
# # variable key words in the structure var_keys.
# dataset_type = 'ERA5'
# exp_prefix = 'era5'

# Variable naming based on dataset_type.
var_keys = {'ERA5': {'sst': 'sst', 'mslp': 'msl', 'temp': 't',
                     'sp_hum': 'q', 'u': 'u', 'v': 'v',
                     'lvl': 'level', 'lon': 'lon', 'lat': 'lat'},
            'GCM': {'sst': 'tos', 'mslp': 'psl', 'temp': 'ta',
                    'sp_hum': 'hus', 'u': 'ua', 'v': 'va',
                    'lvl': 'plev', 'lon': 'lon', 'lat': 'lat'}}
# 'sst' is sea-surface temperature (monthly-averaged)
# 'mslp' is mean sea-level pressure (monthly-averaged)
# 'temp' is temperature (monthly-averaged)
# 'sp_hum' is specific humidity (monthly-averaged)
# 'u' is zonal wind (daily)
# 'v' is meridional wind (daily)                    

########################### Data Input Parameters ###########################
data_ts = 'monthly'      # timestep of input data, 'monthly' or '6-hourly'
                         # resolutions are supported.
########################### Parallelism Parameters ##########################
n_procs = 40              # number of processes to use in dask
scheduler='processes'     
############################ TC Risk Parameters #############################
"""
These parameters configure the dates for the TC-risk model.
"""
start_year = 2060                     # year to start downscaling
start_month = 1                       # month of start_year to start downscaling
end_year = 2099                       # year to stop downscaling
end_month = 12                        # month of end_year to stop downscaling

# Historical IBTrACS baseline used for observed comparisons/plots.
obs_start_year = 1982
obs_end_year = 2021

"""
These parameters configure the output.
"""
output_interval_s = 3600              # output interval of tracks, seconds (does not change time integration)
total_track_time_days = 15            # total time to integrate tracks, days
tracks_per_year = 300                  # total number of tracks to simulate per year

"""
These parameters configure thermodynamics and thermodynamic constants.
"""
p_midlevel = 60000  # pressure (Pa) of which to calculate mid-level saturation entropy deficit
PI_reduc = 0.80     # reduction factor for potential intensity.
Ck = 1.2e-3         # surface enthalpy exchange coefficient over ocean.
Cd = 1.2e-3         # surface drag coefficient used mainly through the ratio Ck/Cd for potential intensity (Vpot) calculations.
Cd_land = 4.7e-3    # fallback coefficient used when storm is over land in calculation of Ck.
Cd_land_east_au = 4.7e-3  # east Australia land Ck coefficient; retains the previous calibrated value.
Cd_land_west_au = 3.8e-3  # west Australia coefficient, scaled from IBTrACS landfall decay (~0.80 of east Australia).
Cd_land_inland_wa = 2.5e-3  # lower inland WA value to slow overland decay after landfall.
Cd_land_au_split_lon = 135.0  # degrees east; points west of this use Cd_land_west_au.
Cd_land_inland_wa_bounds = (110.0, 126.0, -27.0, -16.0)  # lon_min, lon_max, lat_min, lat_max.
select_thermo = 1   # 1 for pseudoadiabatic, 2 for reversible thermodynamics
select_interp = 2   # 1 for computation, 2 for interpolation

"""
These parameters configure the genesis parameter calculations.
"""
genesis_levels = [200, 700, 850]       # hPa
genesis_rh_level = 700                 # hPa
tcgp_weight_scale = 450               # overall multiplier for weighted TCGP
# weight for tcgp = tcgp_weight_scale * (nu**w_nu) * (mu**w_mu) * (rho**w_rho) * (sigma**w_sigma)
# nu: potential intensity, mu: vorticity, rho: relative humidity, sigma: wind shear
# w_nu = 0 not means nu doesn't means it have no attribution to tcgp

# tcgp_weights = {
#     'nu': 1,
#     'mu': 1,
#     'rho': 1,
#     'sigma': 1,
# }

tcgp_weights = {
    'nu': 1.2458,
    'mu': 1.7021,
    'rho': 1.1600,
    'sigma': 1.3964,
}

# tcgp_monthly_scale_SH = [
#     1.20, 1.10, 1.00, 0.85, 0.80, 0.90,
#     1.00, 1.00, 1.00, 1.00, 1.05, 1.10,
# ]

# Smoothly shifts TCGP poleward inside selected SH basins, then rescales each
# basin/month total back to its original value so the seasonal cycle is preserved.
tcgp_latitude_weighting = {
    'enabled': True,
    'basins': ['SI', 'AU', 'SP'],
    'lat0': {'SI': 12.5, 'AU': 14.0, 'SP': 17.5},
    'width': {'SI': 1.3, 'AU': 1.0, 'SP': 1.4},
    'strength': {'SI': 55.0, 'AU': 80.0, 'SP': 100.0},
}

# Keep this off when using tcgp_latitude_weighting; otherwise the model applies
# both a TCGP latitude correction and the older post-TCGP low-latitude seed gate.
use_lowlat_vort_gate = False

"""
These parameters configure track and intensity constants.
"""
# Defines the steering levels (hPa) of the storm (see paper)
# If 250- and 850-hPa, uses two steering levels.
# If 250-, 500-, and 850-hPa, uses three steering levels.
# The steering_coefficients ('steering_coefs') should have the same
# length as the number of levels.
steering_levels = [200, 250, 700, 850]
steering_coefs = [0.0, 0.2, 0.0, 0.8]           # constant steering coefficients if not coupled

# Coefficients for climatological gradients.
# Intercept, dudy, dvdx, dzdy, dudp, dvdp.
# These coefficients are for SH storms only - WCA 2024-06-28
gradient_coefs = [[-0.603, -0.113, -0.169, 0.0, -0.099, -0.062],
                  [-0.075, -0.041, 0.0, -0.029, -0.033, -0.093]]
coupled_track = True                  # track coupled to intensity; overrides alpha
y_alpha = [0.1464, 0.8536]                # value of steering coefficient at 0 knots
m_alpha = [0.00231, -0.00231]         # change of each coefficient per unit storm intensity, 1 / kts
alpha_max = [0.3716, 0.8086]            # maximum value of each steering coefficient (coupled track only)
alpha_min = [0.1914, 0.6284]            # minimum value of each steering coefficient (coupled track only)
u_beta = -1.0                         # zonal beta drift, m/s
v_beta = 2.5                          # meridional beta drift, m/s
T_days = 20                           # period of the fourier series, days
seed_v_init_ms = 5                    # initial seed v intensity, m/s
seed_v_2d_threshold_ms = 6.5          # seed v threshold after 2 days, m/s
seed_v_threshold_ms = 15              # seed v threshold over entire lifetime, m/s
seed_vmax_threshold_ms = 18           # seed vmax threshold over entire lifetime, m/s
# Atmospheric boundary layer depth (FAST), m
atm_bl_depth = {'NA': 1400.0, 'EP': 1400.0, 'WP': 1800.0, 'AU': 1800.0,
                'SI': 1600.0, 'SP': 2000.0, 'NI': 1500.0}
# (WCA) Number of sine waves for the Fourier Series:
N_sine_waves = {'NA': 15, 'EP': 15, 'WP': 15, 'AU': 25,
                'SI': 15, 'SP': 25, 'NI': 15}
log_chi_fac = 0.5                     # addition to chi in log space
chi_fac = 1.3                         # addition to chi
lat_vort_fac = 2                      # sets where vorticity threshold decays toward equator
lat_vort_power = {'NA': 6, 'EP': 6,   # power decay towards the equator
                  'WP': 3.5, 'AU': 8,
                  'SI': 1.5, 'SP': 10, 'NI': 2.5}
# Initial m based on large-scale relative humidity
f_mInit = lambda rh: 0.20 / (1 + np.exp(-(rh - 0.55) * 10)) + 0.125

"""
Basins for which the model is enabled.
The basin bounds dictionary maps a basin identifier to the basin boundaries.
The bounds are ordered as (LL - Lower Left, UR - Upper Right):
[LL Longitude, LL Latitude, UR Longitude, UR Latitude].
Note the basins bounds are extended slightly to allow tracks to
extend slightly beyond the bounds, as this may be the case when a TC starts
in one basin and goes to another.
Identifiers: EP - Eastern Pacific
             NA - North Atlantic
             NI - North Indian
             SI - South Indian
             SP - South Pacific
             WP - Western Pacific
             GL - Global (no basin)
"""
basin_bounds = {'EP': ['180E', '0N', '290E', '60N'],
                'NA': ['260E', '0N', '360E', '60N'],
                'NI': ['30E', '0N', '100E', '50N'],
                'SI': ['20E', '45S', '100E', '0S'],
                'AU': ['100E', '45S', '180E', '0S'],
                'SP': ['180E', '45S', '250E', '0S'],
                'WP': ['100E', '0N', '180E', '60N'],
                'GL': ['0E', '45S', '360E', '0.1S']}  # WCA: Change to Southern Hemisphere
