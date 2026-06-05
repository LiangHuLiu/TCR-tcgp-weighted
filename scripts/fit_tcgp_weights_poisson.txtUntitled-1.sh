how to use this script:
qsub -I -P w85 -q normal -l storage=gdata/w85+scratch/w85+gdata/xp65,ncpus=16,walltime=3:00:00,mem=32GB,jobfs=4000MB -l wd
module purge
module use /g/data/xp65/public/modules
module load conda/analysis3
source /scratch/w85/lh9573/EXTRA_PYTHON_LIBS/tc_lin/bin/activate

python3 scripts/fit_tcgp_weights_poisson.py \
  --scale-min 0.1 --scale-max 50000 \
  --nu-min 0.1 --nu-max 2.0 \
  --mu-min 0.1 --mu-max 2.0 \
  --rho-min 0.1 --rho-max 2.0 \
  --sigma-min 0.1 --sigma-max 2.0 \
  --rebuild-cache


python3 scripts/fit_and_plot_tcgp.py \
  --scale-min 0.1 --scale-max 50000 \
  --nu-min 0.1 --nu-max 2.0 \
  --mu-min 0.1 --mu-max 2.0 \
  --rho-min 0.1 --rho-max 2.0 \
  --sigma-min 0.1 --sigma-max 2.0 \
  --rebuild-cache


results:

/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/scripts/fit_tcgp_weights_poisson.py:101: RuntimeWarning: All-NaN slice encountered
  vmax = np.nanmax(usa_wind, axis=1)
Feature cache: /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tcgp_monthly_features_SH_era5_198001_202112.npz (rebuilt)

Track files used for ensemble baseline:
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e0.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e1.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e2.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e3.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e4.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e5.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e6.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e7.nc
  /scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112_e8.nc

Observed monthly SH storms/year:
  Jan=5.619, Feb=5.738, Mar=4.500, Apr=2.595, May=0.595, Jun=0.167, Jul=0.214, Aug=0.071, Sep=0.214, Oct=0.595, Nov=1.571, Dec=3.357

Ensemble-track monthly baseline:
  Count RMSE=0.5180 storms/month
  Shape error (prop_rmse)=0.0184

Scale bounds: (0.1, 50000.0)
Weight bounds: [(0.1, 2.0), (0.1, 2.0), (0.1, 2.0), (0.1, 2.0)]

Proxy note:
  The fitted tcgp_weight_scale is estimated from the regression proxy to match the domain total count.
  It provides a flexible baseline scale for the model namelist.

Current weights:
  tcgp_weight_scale=6.9390e+02, nu=1.0000, mu=1.0000, rho=1.0000, sigma=1.0000
  Count RMSE=0.7387 storms/month
  Shape error (prop_rmse)=0.0293

Seasonal-fit weights:
  tcgp_weight_scale=4.4924e+02, nu=1.2458, mu=1.7021, rho=1.1600, sigma=1.3964
  Count RMSE=0.4638 storms/month
  Shape error (prop_rmse)=0.0184

Month  Obs/y  Ens/y   Current/y  Fitted/y
Jan   5.619   5.640      4.187     4.918
Feb   5.738   5.648      4.615     5.532
Mar   4.500   4.998      3.866     4.110
Apr   2.595   3.719      2.344     1.999
May   0.595   1.276      1.296     1.014
Jun   0.167   0.517      1.002     0.804
Jul   0.214   0.324      0.871     0.730
Aug   0.071   0.195      0.669     0.518
Sep   0.214   0.438      0.773     0.591
Oct   0.595   0.993      1.072     0.817
Nov   1.571   2.193      1.679     1.354
Dec   3.357   4.060      2.865     2.852

Suggested tcgp_weights = {
    'tcgp_weight_scale': 4.4924e+02,
    'nu': 1.2458,
    'mu': 1.7021,
    'rho': 1.1600,
    'sigma': 1.3964,
}