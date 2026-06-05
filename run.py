"""
Run TC downscaling model

Author: Jonathan Lin

Modified: Craig Arthur
 - enable multiple iterations and run plotting routines on completion, and tcgp

Modified: Liang Hu
 - tcgp weighted on four variables based on possion regression coefficients
"""

import os
import shutil
import namelist
import sys
from scripts import generate_land_masks, plotLMI, plotTracks
from util import compute
import subprocess

import warnings

warnings.filterwarnings("ignore", category=UserWarning)

if __name__ == '__main__':
    repo_root = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    f_base = '%s/%s/' % (namelist.output_directory, namelist.exp_name)
    os.makedirs(f_base, exist_ok = True)
    print('Saving model output to %s' % f_base)
    shutil.copyfile('./namelist.py', '%s/namelist.py' % f_base)
    
    # generate_land_masks.generate_land_masks()

    compute.compute_downscaling_inputs()
    print('Running tracks for basin %s...' % sys.argv[1])
    if len(sys.argv) < 3:
        compute.run_downscaling(sys.argv[1], namelist.data_ts)
    else:
        for n in range(int(sys.argv[2])):
            compute.run_downscaling(sys.argv[1], namelist.data_ts)


    # if os.getenv("RUN_PLOTS", "1") == "1":
    #     print('plotLMI...')
    #     plotLMI.plotLMI()
    #     print('plotTracks...')
    #     plotTracks.plotTracks(100)   # plots 100 sampled tracks (with possible duplicates)
    #     print('plotGenesis...')
    #     plotTracks.plotGenesis(500)  # randomly picks 500 indices and plots those genesis points, duplicates are possible.

    #     # script-style plotters
    #     for script in ["scripts/plotting.py", "scripts/plotDensity.py", "scripts/plotLandfall.py"]:
    #         print(script[:-3], '...')
    #         subprocess.run([sys.executable, script], check=True, cwd=repo_root, env=env)

    # if os.getenv("RUN_PLOTS", "1") == "1":
    #     for script in ["scripts/plotting.py"]:
    #         print(script[:-3], '...')
    #         subprocess.run([sys.executable, script], check=True, cwd=repo_root, env=env)


"""
The mapping for output png files

plotTracks.plotGenesis(500) in plotTracks.py output:
genesis.png,               Only downscaling used
If file exists already: genesis_e0.png, genesis_e1.png, etc.

plotTracks.plotTracks(100) in plotTracks.py output:
tracks.png,                Only downscaling used
If file exists already: tracks_e0.png, tracks_e1.png, etc.

plotLMI.plotLMI() in plotLMI.py output:
LMI_distribution.png,      Both downscaling and observed data used
LLMI_distribution.png,     Both downscaling and observed data used

plotting.py output:
track_density.png,                    Downscaling only
monthly_prop_TCs.png,                 Downscaling only
seed_genesis_prob.png,                Downscaling only
seasonal_tc_numbers.png,              Both downscaling and observed data used
seasonal_ess.run([sys.executable, script], check=True, cwd=repo_root, env=env)basin_pdi.png,               Both downscaling and observed data used
seasonal_pdi.png,                     Both downscaling and observed data used
monthly_TC_count.png,                 Both downscaling and observed data used
genesis_latitude_by_basin.png,        Both downscaling and observed data used
return_period_diff.png,               Both downscaling and observed data used

plotDensity.py output:
observed_track_density.AU.png,       Observation used only
mean_track_density.png,              Downscaling only
median_track_density.png,            Downscaling only
mean_track_density_difference.png,   Downscaling minus Observation
p90_track_density.png,               Downscaling only
p10_track_density.png,               Downscaling only

plotLandfall.py output:
landfall.png,                        Both downscaling and observed data used
agglandfall.png,                     Both downscaling and observed data used
"""
