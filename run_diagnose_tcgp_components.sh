#PBS -P w85
#PBS -q normal
#PBS -N tcgp-diag
#PBS -m ae
#PBS -M liang.hu@ga.gov.au
#PBS -l walltime=12:00:00
#PBS -l mem=128GB,ncpus=4,jobfs=50GB
#PBS -joe
#PBS -W umask=002
#PBS -l storage=gdata/w85+scratch/w85+gdata/xp65

cd "$PBS_O_WORKDIR"

module purge
module load pbs
module load dot
module use /g/data/xp65/public/modules
module load conda/analysis3

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [[ ! -f scripts/diagnose_tcgp_components.py ]]; then
    echo "ERROR: scripts/diagnose_tcgp_components.py not found in $(pwd)"
    exit 1
fi

# Edit these if you want custom weights.
W_NU=${W_NU:-0.02}
W_MU=${W_MU:-0.7193}
W_RHO=${W_RHO:-0.8929}
W_SIGMA=${W_SIGMA:-0.2016}
TCGP_WEIGHT_SCALE=${TCGP_WEIGHT_SCALE:-1.0}

# Set EXTRA_ARGS from qsub if you want to skip heavy plots, for example:
# qsub -v EXTRA_ARGS='--skip-monthly-spatial' run_diagnose_tcgp_components.sh
EXTRA_ARGS=${EXTRA_ARGS:-}

OUTDIR=${OUTDIR:-data/era5/SH_1980_2021_weight/tcgp_component_diagnostics}
LOGFILE=${LOGFILE:-tcgp_component_diagnostics.log}

start=$(date +%s)
python3 scripts/diagnose_tcgp_components.py \
    --outdir "$OUTDIR" \
    --w-nu "$W_NU" \
    --w-mu "$W_MU" \
    --w-rho "$W_RHO" \
    --w-sigma "$W_SIGMA" \
    --tcgp-weight-scale "$TCGP_WEIGHT_SCALE" \
    $EXTRA_ARGS \
    > "$LOGFILE" 2>&1
status=$?
end=$(date +%s)

echo "Elapsed Time: $(($end - start)) seconds"
echo "Exit status: $status"
exit $status
