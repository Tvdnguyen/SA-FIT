#!/bin/bash
# Submit a batch of Gate-12 (Algorithm 2) layer chains for ONE model.
#
# Generalizes regen_traffic_sign_net.sh (which hard-codes the TrafficSignNet
# layer table and a fixed 5-batch split) to any model and any subset of
# (dataflow, layer). Layer TAGS are resolved from the committed T_maps, so the
# caller never types a tag and a typo cannot silently target the wrong layer.
#
#   bash speed/campaign_submit.sh MODEL "DF..." "IDX..." [WORKERS] [CPU_BUDGET]
#
# Examples:
#   bash speed/campaign_submit.sh lenet5 "WS" "0 1" 16          # 2 chains x 16 CPU
#   bash speed/campaign_submit.sh lenet5 "WS IS OS" "2 3 4" 10  # 9 chains -> REJECTED
#   bash speed/campaign_submit.sh small_resnet "IS" "0" 32      # 1 chain x 32 CPU
#
# The PE array size per model mirrors phase1/models/__init__.py:PE_LOCK — it is
# a property of the model, never a CLI choice.
#
# CPU budget: the script REFUSES to submit if n_chains * WORKERS exceeds
# CPU_BUDGET (default 32 = the account's GrpCPUs). Over-submitting does not
# fail; SLURM just queues the excess under AssocGrpCpuLimit, which silently
# serializes the campaign and makes wall-clock estimates wrong. Fail loud
# instead, so pacing stays explicit.
#
# Chains are fire-and-forget (array -> merge -> verify, afterok). Poll with:
#   squeue -u $USER -o "%.10i %.9P %.22j %.2t %.10M %.6D %R"
#   tail -3 runs/slurm/gate12_verify-<jobid>.out   # expect "[OK] Gate 12 verification"

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PHASE1=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PHASE1"

MODEL=${1:-}
DATAFLOWS=${2:-}
LAYER_IDXS=${3:-}
WORKERS=${4:-16}
CPU_BUDGET=${5:-32}

if [ -z "$MODEL" ] || [ -z "$DATAFLOWS" ] || [ -z "$LAYER_IDXS" ]; then
    echo "Usage: bash $0 MODEL \"DF...\" \"IDX...\" [WORKERS=16] [CPU_BUDGET=32]" >&2
    echo "  MODEL ∈ {lenet5, traffic_sign_net, small_resnet}" >&2
    echo "  DF    ∈ {WS, IS, OS}   IDX = layer ordinals (0-based)" >&2
    exit 2
fi

# PE array size per model — mirrors phase1/models/__init__.py:PE_LOCK.
case "$MODEL" in
    lenet5|traffic_sign_net) PE_R=8;  PE_C=8  ;;
    small_resnet)            PE_R=16; PE_C=16 ;;
    *) echo "ERROR: unknown MODEL '$MODEL'" >&2; exit 2 ;;
esac

# --- Resolve (DF, idx) -> layer tag from the committed T_maps ----------------
SPECS=()
for DF in $DATAFLOWS; do
    TMAPDIR="runs/tmaps/${MODEL}_${DF}_PE${PE_R}x${PE_C}"
    if [ ! -d "$TMAPDIR" ]; then
        echo "ERROR: no T_map directory $TMAPDIR (Algorithm 1 not run?)" >&2
        exit 1
    fi
    for IDX in $LAYER_IDXS; do
        LL=$(printf "%02d" "$IDX")
        MATCHES=( "$TMAPDIR"/L${LL}_*.json.gz )
        if [ ! -e "${MATCHES[0]}" ]; then
            echo "ERROR: no T_map for layer ${LL} in $TMAPDIR" >&2
            exit 1
        fi
        if [ "${#MATCHES[@]}" -ne 1 ]; then
            echo "ERROR: ${#MATCHES[@]} T_maps match L${LL} in $TMAPDIR" >&2
            exit 1
        fi
        TAG=$(basename "${MATCHES[0]}" .json.gz)
        SPECS+=( "${DF} ${IDX} ${TAG}" )
    done
done

N_CHAINS=${#SPECS[@]}
TOTAL_CPU=$(( N_CHAINS * WORKERS ))
echo "model=${MODEL} PE=${PE_R}x${PE_C} chains=${N_CHAINS} workers/chain=${WORKERS} total=${TOTAL_CPU} CPU (budget ${CPU_BUDGET})"
if [ "$TOTAL_CPU" -gt "$CPU_BUDGET" ]; then
    echo "ERROR: ${TOTAL_CPU} CPU exceeds the ${CPU_BUDGET}-CPU budget." >&2
    echo "       Submit fewer layers per batch, or lower WORKERS." >&2
    exit 1
fi

# --- Submit -----------------------------------------------------------------
for S in "${SPECS[@]}"; do
    set -- $S
    DF=$1; IDX=$2; TAG=$3
    echo "=== submit ${MODEL} ${DF} ${TAG} (idx=${IDX}, ${WORKERS} CPU) ==="
    bash "$SCRIPT_DIR/gate12_layer.sh" "$MODEL" "$DF" "$IDX" "$TAG" "$PE_R" "$PE_C" "$WORKERS"
    echo ""
done

echo "Submitted ${N_CHAINS} chain(s). When every verify prints [OK], submit the next batch."
echo "Monitor: squeue -u \$USER -o \"%.10i %.9P %.22j %.2t %.10M %.6D %R\""
