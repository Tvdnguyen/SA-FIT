#!/bin/bash
#SBATCH --job-name=p1gates
#SBATCH --output=runs/slurm/%x-%j.out
#SBATCH --error=runs/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -p ps
#
# The Phase-1 gate suite: the PE units, the array, tiled GEMM, Conv2d, Linear,
# the two model sweeps, the faulty PEs and the analytical-versus-RTL masks.
# Every one of them drives iverilog, so this belongs in a job.
#
# Its purpose after the multiplier became a module: the arithmetic must be
# unchanged, so all of these must stay green on pe_mul_exact.v.
#
#   sbatch phase1_fault_library/speed/pytest_gates.sbatch
#   TESTS="tests/test_gate1_pe_unit.py" sbatch phase1_fault_library/speed/pytest_gates.sbatch

set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis

if [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh
else source /usr/share/Modules/init/bash; fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate $REPO/envs/framework
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

cd $REPO/phase1_fault_library
mkdir -p $REPO/runs/slurm

command -v iverilog >/dev/null || { echo "iverilog is not on PATH"; exit 2; }
echo "commit=$(git rev-parse HEAD)"
echo "node=$SLURMD_NODENAME cpus=${SLURM_CPUS_PER_TASK:-1}"

TESTS="${TESTS:-tests/test_gate1_pe_unit.py tests/test_gate1_pe_is.py tests/test_gate1_pe_os.py \
tests/test_gate2_sa_single_tile.py tests/test_gate2_sa_single_tile_is.py tests/test_gate2_sa_single_tile_os.py \
tests/test_gate3_gemm_tiled.py tests/test_gate3_gemm_tiled_is.py tests/test_gate3_gemm_tiled_os.py \
tests/test_gate4_conv2d.py tests/test_gate4_conv2d_is.py tests/test_gate4_conv2d_os.py \
tests/test_gate5_linear.py tests/test_gate5_linear_is.py tests/test_gate5_linear_os.py \
tests/test_gate6_models.py tests/test_gate6_models_is.py tests/test_gate6_models_os.py \
tests/test_gate9_pe_faulty.py tests/test_gate11_analytical_vs_rtl.py}"

# Spread the gates over the allocated CPUs when the environment can; one worker
# per CPU, since each test spends its time inside a single iverilog process.
if python -c "import xdist" 2>/dev/null; then
    PAR="-n ${SLURM_CPUS_PER_TASK:-4}"
    echo "running with $PAR parallel workers"
else
    PAR=""
    echo "pytest-xdist is not installed; running serially"
fi

srun python -m pytest -q --no-header $PAR $TESTS
rc=$?
echo "pytest exit: $rc"
exit $rc
