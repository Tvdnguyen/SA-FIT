#!/bin/bash
# Gate 12 — submit single-node single-job chain for ONE layer on Speed.
#
# Strategy: avoid SLURM's "1 task per node per user" policy by running the
# entire layer's task list as ONE sbatch task on ONE node with N workers.
# Equivalent to running gate12_local.sh, but on Speed with more CPUs.
#
# Usage:
#   bash speed/gate12_layer.sh MODEL DATAFLOW LAYER_IDX LAYER_TAG [PE_R] [PE_C] [WORKERS]
#
# Examples:
#   bash speed/gate12_layer.sh traffic_sign_net WS 0 L00_Conv2d_0
#   bash speed/gate12_layer.sh traffic_sign_net IS 3 L03_Linear_13
#   bash speed/gate12_layer.sh small_resnet OS 5 L05_Conv2d_X 16 16
#
# Outputs (when chain completes):
#   $PHASE1/runs/library/<model>_<DF>_PE<r>x<c>/<layer_tag>.parquet
#   verify exit 0 ⇒ Gate 12 closed for this layer.

set -euo pipefail

# --- Arg parsing ---------------------------------------------------------
if [ $# -lt 4 ]; then
    echo "Usage: bash $0 MODEL DATAFLOW LAYER_IDX LAYER_TAG [PE_R=8] [PE_C=8] [WORKERS=8]" >&2
    echo "" >&2
    echo "Examples:" >&2
    echo "  bash $0 traffic_sign_net WS 0 L00_Conv2d_0" >&2
    echo "  bash $0 small_resnet OS 5 L05_Conv2d_X 16 16" >&2
    exit 2
fi

MODEL=$1
DATAFLOW=$2
LAYER_IDX=$3
LAYER_TAG=$4
PE_R=${5:-8}
PE_C=${6:-8}
WORKERS=${7:-4}              # 4 CPU/job fits 5 concurrent jobs in 28-CPU quota

# --- Paths --------------------------------------------------------------
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PHASE1=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PHASE1"

TMAP=$PHASE1/runs/tmaps/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}.json.gz
OUTDIR=$PHASE1/runs/library/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}

# --- Validation ---------------------------------------------------------
if [ ! -f "$TMAP" ]; then
    echo "ERROR: T_map not found: $TMAP" >&2
    echo "       Available T_maps for this model:" >&2
    ls "$PHASE1/runs/tmaps/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/" 2>/dev/null >&2 || echo "       (none)" >&2
    exit 1
fi

mkdir -p "$OUTDIR"
mkdir -p runs/slurm

# --- SLURM resources ----------------------------------------------------
# 1 node, N CPUs, single Python task that runs N-worker ProcessPool.
# 7-day wallclock = SLURM partition max; takes the wall-time question off
# the table once and for all. The actual run still ends when tasks complete.
# Memory: ~2 GB per worker (PyTorch + iverilog + scratch). Bump to 4G/worker
# for safety on bigger layers.
CPUS_PER_TASK=$WORKERS
MEM=$((WORKERS * 4))G
TIME="7-00:00:00"

EXPORT_VARS="ALL"
# PHASE1 must travel with the job. The sbatch scripts default it to the repo
# root, which is correct only for the old flat clone; on the monorepo the
# `phase1` package lives under phase1_fault_library/ and a stale top-level
# `phase1/` (leftover __pycache__ from an earlier layout) shadows it, so the
# worker dies with "No module named phase1.algorithm2.shard_runner".
EXPORT_VARS="${EXPORT_VARS},PHASE1=${PHASE1}"
EXPORT_VARS="${EXPORT_VARS},MODEL=${MODEL}"
EXPORT_VARS="${EXPORT_VARS},DATAFLOW=${DATAFLOW}"
EXPORT_VARS="${EXPORT_VARS},PE_R=${PE_R}"
EXPORT_VARS="${EXPORT_VARS},PE_C=${PE_C}"
EXPORT_VARS="${EXPORT_VARS},LAYER_IDX=${LAYER_IDX}"
EXPORT_VARS="${EXPORT_VARS},LAYER_TAG=${LAYER_TAG}"
EXPORT_VARS="${EXPORT_VARS},TOTAL_SHARDS=1"
EXPORT_VARS="${EXPORT_VARS},WORKERS=${WORKERS}"
EXPORT_VARS="${EXPORT_VARS},CROSS_CHECK=1"

echo "Gate 12 single-job chain: $MODEL $LAYER_TAG $DATAFLOW PE=${PE_R}x${PE_C}"
echo "  T_map     : $TMAP"
echo "  outdir    : $OUTDIR"
echo "  resources : ${CPUS_PER_TASK} CPU, ${MEM} RAM, ${TIME} walltime, ${WORKERS} workers"

# --- Submit chain (array → merge → verify, afterok deps) ----------------
ARRAY_JOB=$(sbatch --parsable \
    --array=0%1 \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEM" \
    --time="$TIME" \
    --export="$EXPORT_VARS" \
    speed/gate12_array.sbatch)
echo "ARRAY=$ARRAY_JOB"

MERGE_JOB=$(sbatch --parsable \
    --dependency=afterok:"$ARRAY_JOB" \
    --export="$EXPORT_VARS" \
    speed/gate12_merge.sbatch)
echo "MERGE=$MERGE_JOB"

VERIFY_JOB=$(sbatch --parsable \
    --dependency=afterok:"$MERGE_JOB" \
    --export="$EXPORT_VARS" \
    speed/gate12_verify.sbatch)
echo "VERIFY=$VERIFY_JOB"

echo ""
echo "Chain submitted. Monitor with:"
echo "  squeue -u \$USER -o \"%.10i %.9P %.20j %.2t %.10M %.6D %R\""
echo ""
echo "When verify completes:"
echo "  sacct -j $VERIFY_JOB -o JobID%14,JobName%18,State%14,ExitCode,Elapsed"
echo "  cat runs/slurm/gate12_verify-${VERIFY_JOB}.out    # 9/9 [ok] lines = PASS"
