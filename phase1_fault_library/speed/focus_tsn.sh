#!/bin/bash
# Cancel every non-TrafficSignNet job in the running campaign and let TSN finish
# first.
#
#   bash speed/focus_tsn.sh [--dry-run]
#
# Why an ID boundary rather than a per-job lookup: SLURM does not expose a
# pending job's --export environment, so a queued gate12_array cannot be asked
# which model it is for. But rtl_full_campaign.sh submits in a fixed order
# (traffic_sign_net, then lenet5, then small_resnet) and each layer contributes
# three consecutive IDs (array, merge, verify), so the campaign is contiguous in
# ID space. The boundary is therefore ANCHORED IN OBSERVED DATA rather than
# assumed: every array that has already produced a log states its model in the
# output path, so the highest TSN array ID is read off the logs, and the last
# TSN job is that array's verify at +2.
#
# The script refuses to run if no TSN log is found — guessing the boundary would
# cancel the wrong half of the campaign.

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PHASE1=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PHASE1"

DRY=${1:-}

# --- derive the boundary from logs ------------------------------------------
MAX_TSN=""
MIN_OTHER=""
for f in runs/slurm/gate12_array-*.out; do
    [ -e "$f" ] || continue
    ID=$(basename "$f" | sed 's/gate12_array-//; s/_0\.out$//')
    case "$ID" in ''|*[!0-9]*) continue ;; esac
    M=$(grep -ohE 'library/[a-z_0-9]+_(WS|IS|OS)_PE[0-9]+x[0-9]+' "$f" 2>/dev/null \
        | head -1 | sed 's|library/||')
    [ -n "$M" ] || continue
    case "$M" in
        traffic_sign_net_*) if [ -z "$MAX_TSN" ] || [ "$ID" -gt "$MAX_TSN" ]; then MAX_TSN=$ID; fi ;;
        *)                  if [ -z "$MIN_OTHER" ] || [ "$ID" -lt "$MIN_OTHER" ]; then MIN_OTHER=$ID; fi ;;
    esac
done

if [ -z "$MAX_TSN" ]; then
    echo "ERROR: no TrafficSignNet array log found — cannot locate the boundary." >&2
    echo "       Refusing to guess; that would cancel the wrong half." >&2
    exit 2
fi

LAST_TSN=$((MAX_TSN + 2))          # array -> merge -> verify
echo "highest TSN array seen in logs : $MAX_TSN"
[ -n "$MIN_OTHER" ] && echo "lowest non-TSN array seen      : $MIN_OTHER"
echo "cancelling every campaign job with ID > $LAST_TSN"

if [ -n "$MIN_OTHER" ] && [ "$MIN_OTHER" -le "$LAST_TSN" ]; then
    echo "ERROR: a non-TSN array ($MIN_OTHER) sits at or below the TSN boundary" >&2
    echo "       ($LAST_TSN). The submission order assumption does not hold;" >&2
    echo "       cancel by hand." >&2
    exit 3
fi

# --- cancel ------------------------------------------------------------------
n=0
for J in $(squeue -u "$USER" -h -o "%i" | sed 's/_.*//' | sort -un); do
    [ "$J" -gt "$LAST_TSN" ] || continue
    if [ "$DRY" = "--dry-run" ]; then
        echo "  would cancel $J"
    else
        scancel "$J" && echo "  cancelled $J"
    fi
    n=$((n + 1))
done
echo "non-TSN jobs cancelled: $n"

# --- restore priority on the TSN work ---------------------------------------
# rtl_full_campaign's rescue recipe niced the queued arrays so starved merges
# could win a slot. With the queue now TSN-only that trade is over: the arrays
# should compete normally again, while merges stay ahead at nice 0.
m=0
for J in $(squeue -u "$USER" -t PENDING -h -o "%i %j" | awk '$2=="gate12_array"{print $1}'); do
    if [ "$DRY" != "--dry-run" ]; then
        scontrol update jobid="${J%%_*}" nice=0 2>/dev/null && m=$((m + 1))
    fi
done
echo "TSN arrays restored to nice=0: $m"

echo ""
echo "Remaining queue:"
squeue -u "$USER" -h -o "%T" | sort | uniq -c
echo "TSN merged: $(find runs/library/traffic_sign_net_* -name '*.parquet' -not -name '*__shard*' 2>/dev/null | wc -l)/15"
