#PBS -P w85
#PBS -q normal
#PBS -N tc-risk
#PBS -m ae
#PBS -M liang.hu@ga.gov.au
#PBS -l walltime=48:00:00
#PBS -l mem=190GB,ncpus=40,jobfs=400GB
#PBS -joe
#PBS -W umask=002
#PBS -l storage=gdata/w85+scratch/w85+gdata/xp65

# Move to submission directory (IMPORTANT!)
cd "$PBS_O_WORKDIR"

# Load modules cleanly
module purge
module load pbs
module load dot
module use /g/data/xp65/public/modules
module load conda/analysis3

# Activate your extra environment (after loading analysis3)
source /scratch/w85/lh9573/EXTRA_PYTHON_LIBS/tc_lin/bin/activate


export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1


# Check that namelist.py exists
if [[ ! -f namelist.py ]]; then
    echo "ERROR: namelist.py not found in $(pwd)"
    exit 1
fi

# # Update n_procs in namelist.py
sed -i "s/n_procs = [0-9]\+/n_procs = $PBS_NCPUS/" namelist.py

# Extract experiment name for logging
exp_name=$(sed -n 's/^exp_name = "\(.*\)"/\1/p' namelist.py)

# Wheather to run plotting scripts, 1 means "yes" while 0 means "no"
export RUN_PLOTS=1

# Run model
start=$(date +%s)
#          basin iterations
python3 run.py GL 1 > "tcr.${exp_name}_5.log" 2>&1
end=$(date +%s)

echo "Elapsed Time: $(($end - start)) seconds"