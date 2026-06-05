#!/usr/bin/env python3
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend for cluster compatibility
import matplotlib.pyplot as plt

# ==============================================================================
#                             USER CONFIGURATION
# ==============================================================================
# 1. Set the directory containing the namelist.py you want to use
NAMELIST_DIR = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021'

# 2. Set the directory where all plots and output files will be saved
OUTPUT_DIR = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tcgp_fit_plots'

# 3. Set the input file paths
THERMO_FILE = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/thermo_era5_198001_202112.nc'
ENV_WIND_FILE = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/env_wnd_era5_198001_202112.nc'
IBTRACS_FILE = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/IBTrACS.ALL.v04r01.nc'
TRACKS_PATTERN = ['/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tracks_GL_era5_198001_202112*.nc']
FEATURE_CACHE = '/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk/data/era5/SH_1980_2021/tcgp_monthly_features_SH_era5_198001_202112.npz'
# ==============================================================================

REPO_ROOT = Path('/scratch/w85/lh9573/tropical_cyclone_risk_craig/tropical_cyclone_risk')
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.path.insert(0, NAMELIST_DIR)  # Prioritize the custom namelist directory
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
import fit_tcgp_weights_poisson as fitter
import namelist

def main():
    # 1. Parse arguments (accepts all existing args from the poisson script)
    args = fitter.parse_args()
    
    # Override parsed arguments with user variables
    args.thermo = THERMO_FILE
    args.env_wind = ENV_WIND_FILE
    args.ibtracs = IBTRACS_FILE
    args.tracks = TRACKS_PATTERN
    args.feature_cache = FEATURE_CACHE

    # 2. Load actual current weights from namelist
    current_weights = np.array([
        namelist.tcgp_weights.get('nu', 1.0),
        namelist.tcgp_weights.get('mu', 1.0),
        namelist.tcgp_weights.get('rho', 1.0),
        namelist.tcgp_weights.get('sigma', 1.0)
    ], dtype=float)
    
    print("Loading environmental features...")
    X, W, cache_fn, cache_hit = fitter.load_or_build_monthly_features(args)
    y_counts = fitter.load_obs_monthly_counts(args.ibtracs, args.obs_start_year, args.obs_end_year)
    obs_years = max(args.obs_end_year - args.obs_start_year + 1, 1)
    y_rate = y_counts / obs_years
    
    print("Evaluating current weights...")
    scale_bounds = (args.scale_min, args.scale_max)
    weight_bounds = fitter.resolve_weight_bounds(args)
    
    current_scale = fitter.fit_scale_only(X, W, y_counts, current_weights, scale_bounds)
    current_rate = fitter.predict_monthly_rate(X, W, current_scale, current_weights, obs_years)
    
    print("Fitting optimized seasonal weights...")
    fitted_scale, fitted_weights = fitter.fit_seasonal_weights(
        X, W, y_counts, current_weights, scale_bounds, weight_bounds, 
        args.shape_metric, args.count_penalty, args.reg_penalty, obs_years, args.maxiter
    )
    fitted_weights = current_weights + args.damping * (fitted_weights - current_weights)
    fitted_scale = fitter.fit_scale_only(X, W, y_counts, fitted_weights, scale_bounds)
    fitted_rate = fitter.predict_monthly_rate(X, W, fitted_scale, fitted_weights, obs_years)

    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    current_rmse = fitter.rmse(current_rate, y_rate)
    current_shape_error = fitter.seasonal_shape_error(current_rate, y_rate, args.shape_metric)
    
    fitted_rmse = fitter.rmse(fitted_rate, y_rate)
    fitted_shape_error = fitter.seasonal_shape_error(fitted_rate, y_rate, args.shape_metric)

    print("\n=== Weights Comparison ===")
    print(f"Current (from namelist): scale={current_scale:6.2f}, nu={current_weights[0]:.4f}, mu={current_weights[1]:.4f}, rho={current_weights[2]:.4f}, sigma={current_weights[3]:.4f}")
    print(f"  Count RMSE = {current_rmse:0.4f} storms/month")
    print(f"  Shape error ({args.shape_metric}) = {current_shape_error:0.4f}")
    print(f"Fitted (poisson opt):    scale={fitted_scale:6.2f}, nu={fitted_weights[0]:.4f}, mu={fitted_weights[1]:.4f}, rho={fitted_weights[2]:.4f}, sigma={fitted_weights[3]:.4f}")
    print(f"  Count RMSE = {fitted_rmse:0.4f} storms/month")
    print(f"  Shape error ({args.shape_metric}) = {fitted_shape_error:0.4f}\n")

    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 3. Plotting TC Counts
    plt.figure(figsize=(10, 6))
    total_obs_rate = np.sum(y_rate)
    current_scaled = fitter.monthly_proportions(current_rate) * total_obs_rate
    fitted_scaled = fitter.monthly_proportions(fitted_rate) * total_obs_rate
    
    current_label = f"Current Weights\n(scale={current_scale:.1e}, nu={current_weights[0]:.2f}, mu={current_weights[1]:.2f}, rho={current_weights[2]:.2f}, sigma={current_weights[3]:.2f})"
    fitted_label = f"Fitted Weights\n(scale={fitted_scale:.1e}, nu={fitted_weights[0]:.2f}, mu={fitted_weights[1]:.2f}, rho={fitted_weights[2]:.2f}, sigma={fitted_weights[3]:.2f})"
    
    plt.plot(months, y_rate, 'k*-', markersize=10, linewidth=2, label='Observed (IBTrACS)')
    plt.plot(months, current_scaled, 'b-o', linewidth=2, label=current_label)
    plt.plot(months, fitted_scaled, 'r-o', linewidth=2, label=fitted_label)
    plt.ylabel('Storms per Year')
    plt.title(f'Monthly TC Counts (Scaled to {total_obs_rate:.1f}/year)')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    count_filename = f'tcgp_fit_counts_{timestamp}.png'
    plt.savefig(outdir / count_filename, dpi=200)
    plt.close()

    # 4. Plotting Components (Unweighted vs Current vs Fitted for distinct regions)
    import diagnose_tcgp_components as diag
    print("Computing regional monthly means for components...")
    
    current_weights_dict = {
        'nu': current_weights[0], 'mu': current_weights[1],
        'rho': current_weights[2], 'sigma': current_weights[3]
    }
    fitted_weights_dict = {
        'nu': fitted_weights[0], 'mu': fitted_weights[1],
        'rho': fitted_weights[2], 'sigma': fitted_weights[3]
    }
    
    ds_current, thermo_ds1, wnd_ds1 = diag.build_component_dataset(
        args.thermo, args.env_wind, current_weights_dict, current_scale
    )
    ds_fitted, thermo_ds2, wnd_ds2 = diag.build_component_dataset(
        args.thermo, args.env_wind, fitted_weights_dict, fitted_scale
    )

    plot_regions = [
        ("100E_130E_20S_5S", 100.0, 130.0, -20.0, -5.0),
        ("130E_160E_20S_5S", 130.0, 160.0, -20.0, -5.0),
        ("Total_100E_160E_20S_5S", 100.0, 160.0, -20.0, -5.0),
    ]

    for region_name, lon_min, lon_max, lat_min, lat_max in plot_regions:
        mask = diag._region_mask(ds_current["tcgp"], lon_min, lon_max, lat_min, lat_max)
        
        fig, axes = plt.subplots(3, 2, figsize=(16, 14), sharex=True)
        component_names = ['nu', 'mu', 'rho', 'sigma']
        component_titles = ['nu (Potential Intensity)', 'mu (Vorticity)', 'rho (Relative Humidity)', 'sigma (Wind Shear)']
        
        for i, comp in enumerate(component_names):
            ax = axes.flatten()[i]
            
            raw_val = diag._area_mean(ds_current[comp], mask).groupby("time.month").mean().sel(month=np.arange(1, 13)).data
            cur_val = diag._area_mean(ds_current[f"{comp}_weighted"], mask).groupby("time.month").mean().sel(month=np.arange(1, 13)).data
            fit_val = diag._area_mean(ds_fitted[f"{comp}_weighted"], mask).groupby("time.month").mean().sel(month=np.arange(1, 13)).data
            
            ax.plot(months, raw_val, 'k--x', linewidth=2, label='Unweighted (Raw Field)')
            ax.plot(months, cur_val, 'b-o', linewidth=2, label=f'Current (w={current_weights[i]:.2f})')
            ax.plot(months, fit_val, 'r-o', linewidth=2, label=f'Fitted (w={fitted_weights[i]:.2f})')
            ax.set_title(component_titles[i])
            ax.grid(True, alpha=0.5)
            ax.legend()
            
        # Plot TCGP overall basin shape
        ax_tcgp = axes.flatten()[4]
        raw_tcgp = diag._area_mean(ds_current["tcgp"], mask).groupby("time.month").mean().sel(month=np.arange(1, 13)).data
        cur_tcgp = diag._area_mean(ds_current["tcgp_weighted"], mask).groupby("time.month").mean().sel(month=np.arange(1, 13)).data
        fit_tcgp = diag._area_mean(ds_fitted["tcgp_weighted"], mask).groupby("time.month").mean().sel(month=np.arange(1, 13)).data
        
        # Scale raw TCGP so its sum matches the current TCGP for easy shape comparison
        raw_scale_factor = np.sum(cur_tcgp) / np.sum(raw_tcgp) if np.sum(raw_tcgp) > 0 else 1.0
        raw_tcgp_scaled = raw_tcgp * raw_scale_factor
        
        ax_tcgp.plot(months, raw_tcgp_scaled, 'k--x', linewidth=2, label='Unweighted (Scaled)')
        ax_tcgp.plot(months, cur_tcgp, 'b-o', linewidth=2, label=f'Current (scale={current_scale:.1e})')
        ax_tcgp.plot(months, fit_tcgp, 'r-o', linewidth=2, label=f'Fitted (scale={fitted_scale:.1e})')
        ax_tcgp.set_title('Total TCGP Shape')
        ax_tcgp.grid(True, alpha=0.5)
        ax_tcgp.legend()
        
        axes.flatten()[5].axis('off')
        
        fig.suptitle(f"Region: {lon_min:.0f}E-{lon_max:.0f}E, {abs(lat_min):.0f}S-{abs(lat_max):.0f}S", fontsize=16)
        plt.tight_layout()
        comp_filename = f'tcgp_fit_components_{region_name}_{timestamp}.png'
        plt.savefig(outdir / comp_filename, dpi=200)
        plt.close()

    thermo_ds1.close(); wnd_ds1.close()
    thermo_ds2.close(); wnd_ds2.close()

    print(f"Plots successfully saved to {outdir}")
    print(f" - {count_filename}")
    for region_name, *_ in plot_regions:
        print(f" - tcgp_fit_components_{region_name}_{timestamp}.png")

if __name__ == '__main__':
    main()