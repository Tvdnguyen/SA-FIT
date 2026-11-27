#!/bin/bash
#SBATCH --job-name=fv-gate15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH -p ps
#
# Gate 15: the FPGA replay design (fpga_validation/rtl) against the simulation
# RTL of the library, through the bus program of fv_pack.py.
#
#   FV_DIR=<dir holding fpga_validation> sbatch -o <log> fpga_validation/speed/fv_gate.sbatch

set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis
FV_DIR=${FV_DIR:-$REPO}
RUN_DATE=${RUN_DATE:-$(date +%F)}
OUT=$REPO/runs/$RUN_DATE/fv_gate_${SLURM_JOB_ID}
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
  md5sum $FV_DIR/fpga_validation/rtl/*.v $FV_DIR/fpga_validation/tb/*.v $FV_DIR/fpga_validation/host/*.py \
         $FV_DIR/fpga_validation/tests/*.py $PHASE1_ROOT/rtl/pe/pe_*_mfault.v
} > "$OUT/PROVENANCE.txt"

if python -c "import xdist" 2>/dev/null; then PAR="-n ${SLURM_CPUS_PER_TASK:-4}"; else PAR=""; fi
cd $FV_DIR/fpga_validation
TESTS=${TESTS:-tests/test_fv_gate.py}
srun python -m pytest -q --no-header -p no:cacheprovider $PAR $TESTS > "$OUT/pytest.txt" 2>&1
rc=$?
echo "pytest exit: $rc" >> "$OUT/pytest.txt"
tail -5 "$OUT/pytest.txt"
exit $rc
