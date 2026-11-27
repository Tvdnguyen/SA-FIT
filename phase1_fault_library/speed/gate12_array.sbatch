#!/bin/bash
# Gate 12 — full Algorithm 2 campaign for ONE layer, parallelized via
# SLURM array. Each array task processes the deterministic stride slice
# `tasks[task_id::total_shards]`. The merge step runs separately
# (gate12_merge.sbatch) after the array has fully completed.
#
# Submit (defaults: lenet5 L00 Conv2d on WS @ 8×8 — ~500K tasks):
#   sbatch speed/gate12_array.sbatch
#
# Override per layer via environment:
#   sbatch --export=ALL,LAYER_IDX=1,LAYER_TAG=L01_Conv2d_4 \
#       speed/gate12_array.sbatch
#
# Override array width (default: 64 shards × ~8K tasks each):
#   sbatch --array=0-127 speed/gate12_array.sbatch   # twice as many shards
#
# Per-shard wall-clock estimate (LeNet-5 conv1 at 64 shards):
#   total tasks ≈ 500K, tasks/shard ≈ 8K, ~50 ms/task → ~6–7 min/shard.

#SBATCH --job-name=gate12_array
#SBATCH --partition=ps
# Default: 30 total shards × max 28 concurrent (fits a 30-CPU quota).
# gate12_run.sh overrides this via `--array=...` on the sbatch command line.
#SBATCH --array=0-29%28
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm/%x-%A_%a.out
#SBATCH --error=runs/slurm/%x-%A_%a.err

set -euo pipefail
# gate12_run.sh submits with --export=ALL from inside its pre-flight allocation;
# that allocation's CPU binding must not reach this job's srun.
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE

# Pin scientific stack to 1 thread per process — otherwise PyTorch/BLAS in
# each ProcessPool worker spawns N threads, and (WORKERS × N) overwhelms the
# allocated CPU count, starving the iverilog subprocess of cycles. This is
# the #1 cause of "workers idle, no progress" hangs on Speed for large layers.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO_DIR=${REPO_DIR:-/speed-scratch/$USER/Framework_thesis}
ENV_PREFIX=${ENV_PREFIX:-$REPO_DIR/envs/framework}
PHASE1=${PHASE1:-$REPO_DIR}    # repo root IS phase1_fault_library on Speed

MODEL=${MODEL:-lenet5}
DATAFLOW=${DATAFLOW:-WS}
PE_R=${PE_R:-8}
PE_C=${PE_C:-8}
LAYER_IDX=${LAYER_IDX:-0}             # L00 Conv2d for LeNet-5
LAYER_TAG=${LAYER_TAG:-L00_Conv2d_0}
TOTAL_SHARDS=${TOTAL_SHARDS:-64}
WORKERS=${WORKERS:-1}                 # per-shard intra-process pool
CROSS_CHECK=${CROSS_CHECK:-1}         # 1 = keep predict==empirical assert; 0 = skip

TMAP=$PHASE1/runs/tmaps/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}.json.gz
OUTDIR=$PHASE1/runs/library/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}

mkdir -p runs/slurm
mkdir -p "$OUTDIR"

# Single-shard chain (gate12_layer.sh sets TOTAL_SHARDS=1): clear any stale
# shard files from a previous run so the merge step can't concat leftovers
# from a different sharding (e.g. an old 30-shard production run). Safe here
# because this mode has exactly ONE array task — no inter-task race. The
# multi-shard path (TOTAL_SHARDS>1) skips this; its tasks write disjoint shards.
if [ "$TOTAL_SHARDS" -eq 1 ]; then
    rm -f "$OUTDIR"/*__shard*.parquet 2>/dev/null || true
fi

# Activate env.
if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
else
    source /usr/share/Modules/init/bash
fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate "$ENV_PREFIX"

echo "Job   : $SLURM_ARRAY_JOB_ID task=$SLURM_ARRAY_TASK_ID"
echo "Node  : $SLURMD_NODENAME"
echo "Time  : $(date -Iseconds)"
echo "Python: $(which python)"

cd "$PHASE1"

CROSS_FLAG=""
if [ "$CROSS_CHECK" -eq 0 ]; then
    CROSS_FLAG="--no-cross-check"
fi

LIMIT=${LIMIT:-0}                     # 0 = full layer; >0 = first N tasks
LIMIT_FLAG=""
if [ "$LIMIT" -gt 0 ]; then
    LIMIT_FLAG="--limit $LIMIT"
fi

# Speed gives every job its own $TMPDIR on local-node SSD. The shard runner
# will create per-task scratch under there to avoid hammering scratch.
echo "TMPDIR=${TMPDIR:-/tmp}"

srun python -m phase1.algorithm2.shard_runner \
    --model "$MODEL" \
    --dataflow "$DATAFLOW" \
    --pe-rows "$PE_R" --pe-cols "$PE_C" \
    --layer-idx "$LAYER_IDX" \
    --tmap "$TMAP" \
    --out-dir "$OUTDIR" \
    --shard-id "$SLURM_ARRAY_TASK_ID" \
    --total-shards "$TOTAL_SHARDS" \
    --workers "$WORKERS" \
    --log-every 200 \
    $LIMIT_FLAG \
    $CROSS_FLAG
