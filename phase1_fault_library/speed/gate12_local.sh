#!/bin/bash
# Gate 12 — pure-local orchestrator (no SLURM, no Speed).
#
# For development on the maintainer's Mac. Runs the full chain
#   smoke (L04 Linear)
#     → production (L00 Conv2d, configurable layer)
#         → merge
#             → verify
# all in the foreground using Python multiprocessing inside one shard.
# When this script exits 0, Gate 12 is closed *locally* — any remaining
# Speed-only issues are environment / SLURM, not algorithmic.
#
# Usage:
#   bash speed/gate12_local.sh                   # smoke + L00 full, ~30 min
#   LIMIT=20000 bash speed/gate12_local.sh       # smoke + L00 first 20K, ~5 min
#   LAYER_IDX=4 LAYER_TAG=L04_Linear_15 bash speed/gate12_local.sh   # smoke only twice
#   WORKERS=4 bash speed/gate12_local.sh         # fewer pool workers
#   SKIP_SMOKE=1 bash speed/gate12_local.sh      # skip the L04 canary
#   SKIP_PRODUCTION=1 bash speed/gate12_local.sh # smoke only

set -euo pipefail

# --- Paths (Mac dev tree) -------------------------------------------------
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PHASE1=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PHASE1"

# Allow caller to pre-set PYTHON; otherwise probe the project's local venv.
PYTHON=${PYTHON:-}
if [ -z "$PYTHON" ]; then
    if [ -x "$PHASE1/../.venv/bin/python" ]; then
        PYTHON="$PHASE1/../.venv/bin/python"
    elif command -v python >/dev/null; then
        PYTHON=$(command -v python)
    else
        echo "ERROR: cannot find python; set PYTHON env var." >&2
        exit 1
    fi
fi
echo "PYTHON=$PYTHON"

# --- Production target (overridable) -------------------------------------
MODEL=${MODEL:-lenet5}
DATAFLOW=${DATAFLOW:-WS}
PE_R=${PE_R:-8}
PE_C=${PE_C:-8}
LAYER_IDX=${LAYER_IDX:-0}
LAYER_TAG=${LAYER_TAG:-L00_Conv2d_0}
WORKERS=${WORKERS:-8}              # Mac M-series has ~8 cores; tweak as you like
LIMIT=${LIMIT:-0}                  # 0 = full layer; >0 = first N tasks
SKIP_SMOKE=${SKIP_SMOKE:-0}
SKIP_PRODUCTION=${SKIP_PRODUCTION:-0}

# --- Canary target (fixed) -----------------------------------------------
SMOKE_MODEL=lenet5
SMOKE_DATAFLOW=WS
SMOKE_PE_R=8
SMOKE_PE_C=8
SMOKE_LAYER_IDX=4
SMOKE_LAYER_TAG=L04_Linear_15

# --- Helper --------------------------------------------------------------
log_header() {
    echo
    echo "=========================================================="
    echo "$1"
    echo "=========================================================="
}

run_one_layer() {
    local model=$1 dataflow=$2 pe_r=$3 pe_c=$4 layer_idx=$5 layer_tag=$6
    local extra_args=${7:-}

    local tmap="$PHASE1/runs/tmaps/${model}_${dataflow}_PE${pe_r}x${pe_c}/${layer_tag}.json.gz"
    local outdir="$PHASE1/runs/library/${model}_${dataflow}_PE${pe_r}x${pe_c}/${layer_tag}"
    local merged="$PHASE1/runs/library/${model}_${dataflow}_PE${pe_r}x${pe_c}/${layer_tag}.parquet"

    if [ ! -f "$tmap" ]; then
        echo "ERROR: T_map not found: $tmap" >&2
        return 2
    fi
    mkdir -p "$outdir"

    log_header "[shard] $model $layer_tag $dataflow PE=${pe_r}x${pe_c}"
    echo "  tmap   = $tmap"
    echo "  outdir = $outdir"
    echo "  workers= $WORKERS"
    echo "  limit  = $LIMIT"

    $PYTHON -m phase1.algorithm2.shard_runner \
        --model "$model" --dataflow "$dataflow" \
        --pe-rows "$pe_r" --pe-cols "$pe_c" \
        --layer-idx "$layer_idx" \
        --tmap "$tmap" \
        --out-dir "$outdir" \
        --shard-id 0 --total-shards 1 \
        --workers "$WORKERS" \
        --limit "$LIMIT" \
        --log-every 500 \
        $extra_args

    log_header "[merge] $layer_tag"
    $PYTHON -m phase1.algorithm2.merge \
        --shard-dir "$outdir" --out "$merged" --remove-shards

    log_header "[verify] $layer_tag"
    if [ "$LIMIT" -gt 0 ]; then
        # Partial run — row count won't equal |enumerate_tasks|; override.
        $PYTHON -m phase1.algorithm2.verify \
            --parquet "$merged" --expected-rows "$LIMIT"
    else
        $PYTHON -m phase1.algorithm2.verify \
            --parquet "$merged" --tmap "$tmap"
    fi
}

# --- Phase 1: smoke ------------------------------------------------------
if [ "$SKIP_SMOKE" -eq 0 ]; then
    # Smoke ALWAYS runs the full canary (LIMIT=0 within this section).
    LIMIT_BACKUP=$LIMIT
    LIMIT=0
    run_one_layer "$SMOKE_MODEL" "$SMOKE_DATAFLOW" \
        "$SMOKE_PE_R" "$SMOKE_PE_C" \
        "$SMOKE_LAYER_IDX" "$SMOKE_LAYER_TAG"
    LIMIT=$LIMIT_BACKUP
else
    log_header "[smoke] SKIPPED"
fi

# --- Phase 2: production -------------------------------------------------
if [ "$SKIP_PRODUCTION" -eq 0 ]; then
    run_one_layer "$MODEL" "$DATAFLOW" "$PE_R" "$PE_C" \
        "$LAYER_IDX" "$LAYER_TAG"
else
    log_header "[production] SKIPPED"
fi

log_header "Gate 12 local — DONE"
