#!/bin/bash
#SBATCH --job-name=mc-tmr-gate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -p ps
#
# Gate of the TMR core of the Monte Carlo campaign: fv_core_tmr
# (fpga_validation/mc/rtl) against fv_core and A @ B through tb_fv_mc.v,
# properties P1-P4 of fpga_validation/mc/tests/test_mc_tmr.py.
#
#   FV_DIR=<dir holding fpga_validation> sbatch -o <log> fpga_validation/mc/speed/mc_tmr_gate.sbatch

set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis
FV_DIR=${FV_DIR:-$REPO}
FV=$FV_DIR/fpga_validation
RUN_DATE=${RUN_DATE:-$(date +%F)}
OUT=$REPO/runs/$RUN_DATE/mc_tmr_gate_${SLURM_JOB_ID}
mkdir -p "$OUT"

if [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh
else source /usr/share/Modules/init/bash; fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate $REPO/envs/framework
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PHASE1_ROOT=$REPO/phase1_fault_library

command -v iverilog >/dev/null || { echo "iverilog is not on PATH"; exit 2; }
{
  echo "run_date=$RUN_DATE job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
  echo "fv_dir=$FV_DIR"
  echo "phase1_commit=$(git -C $REPO rev-parse HEAD)"
  echo "fv_commit=$(git -C $FV_DIR rev-parse HEAD 2>/dev/null || echo none)"
  echo "iverilog=$(iverilog -V 2>&1 | head -1)"
  md5sum $FV/mc/rtl/*.v $FV/mc/tb_fv_mc.v $FV/mc/tests/*.py $FV/rtl/fv_array.v $FV/rtl/fv_core.v \
         $FV/host/fv_pack.py $PHASE1_ROOT/rtl/pe/pe_mul_exact.v $PHASE1_ROOT/rtl/pe/pe_*_mfault.v
} > "$OUT/PROVENANCE.txt"

if python -c "import xdist" 2>/dev/null; then PAR="-n ${SLURM_CPUS_PER_TASK:-4}"; else PAR=""; fi
cd $FV/mc
TESTS=${TESTS:-tests/test_mc_tmr.py}
srun python -m pytest -q --no-header -p no:cacheprovider $PAR $TESTS > "$OUT/pytest.txt" 2>&1
rc=$?
echo "pytest exit: $rc" >> "$OUT/pytest.txt"
tail -5 "$OUT/pytest.txt"
exit $rc
