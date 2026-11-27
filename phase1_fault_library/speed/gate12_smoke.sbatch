#!/bin/bash
# Gate 12 smoke — single shard, single core, small layer.
#
# Smallest production layer for fastest sanity check:
#   LeNet-5 L04 Linear(84 → 10) on WS @ 8×8 (gemm_M=1, gemm_K=84, gemm_N=10)
# Total tasks ≈ 64 PEs × ~30 active cycles × 3 registers ≈ 5–6K.
# Wall-clock on `ps` partition: ~1–3 min.
#
# Submit (from $REPO_DIR):
#   sbatch speed/gate12_smoke.sbatch
#
# Outputs:
#   runs/library/lenet5_WS_PE8x8/L04_Linear_15/*.parquet (one shard)
#   slurm-<jobid>.out
#
# Then merge:
#   python -m phase1.algorithm2.merge \
#       --shard-dir runs/library/lenet5_WS_PE8x8/L04_Linear_15/ \
#       --out       runs/library/lenet5_WS_PE8x8/L04_Linear_15.parquet

#SBATCH --job-name=gate12_smoke
#SBATCH --partition=ps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=runs/slurm/%x-%j.out
#SBATCH --error=runs/slurm/%x-%j.err

set -euo pipefail
# gate12_run.sh submits with --export=ALL from inside its pre-flight allocation;
# that allocation's CPU binding must not reach this job's srun.
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE

REPO_DIR=${REPO_DIR:-/speed-scratch/$USER/Framework_thesis}
ENV_PREFIX=${ENV_PREFIX:-$REPO_DIR/envs/framework}
PHASE1=${PHASE1:-$REPO_DIR}    # repo root IS phase1_fault_library on Speed

# Smoke is a CANARY: it always runs the smallest production layer
# (LeNet-5 L04 Linear, ~6K trials) regardless of what target the
# orchestrator is shipping to the production array. These vars are
# HARDCODED here — they intentionally ignore $MODEL/$LAYER_IDX etc. that
# gate12_run.sh propagates via --export=ALL,... to the other phases.
MODEL=lenet5
DATAFLOW=WS
PE_R=8
PE_C=8
LAYER_IDX=4
LAYER_TAG=L04_Linear_15

TMAP=$PHASE1/runs/tmaps/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}.json.gz
OUTDIR=$PHASE1/runs/library/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}

mkdir -p runs/slurm
mkdir -p "$OUTDIR"

# Activate the conda env created by speed/env_setup.sh.
if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
else
    source /usr/share/Modules/init/bash
fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate "$ENV_PREFIX"

echo "Job  : $SLURM_JOB_ID on $SLURMD_NODENAME"
echo "Time : $(date -Iseconds)"
echo "Python: $(which python)"

cd "$PHASE1"

srun python -m phase1.algorithm2.shard_runner \
    --model "$MODEL" \
    --dataflow "$DATAFLOW" \
    --pe-rows "$PE_R" --pe-cols "$PE_C" \
    --layer-idx "$LAYER_IDX" \
    --tmap "$TMAP" \
    --out-dir "$OUTDIR" \
    --shard-id 0 --total-shards 1 \
    --workers 1 \
    --log-every 50

# Auto-merge the single shard into the canonical per-layer Parquet.
srun python -m phase1.algorithm2.merge \
    --shard-dir "$OUTDIR" \
    --out       "$OUTDIR.parquet" \
    --remove-shards
