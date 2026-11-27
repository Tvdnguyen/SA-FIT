#!/bin/bash
# Tier-1 sweep: diff every RTL layer that exists against its analytical twin.
#
#   bash speed/compare_all_layers.sh [RTL_ROOT] [ANA_ROOT]
#
# MUST run inside a Slurm allocation (sbatch, or salloc for an interactive
# check) -- never on speed-submit. Reading these Parquets is real work: a
# held-class layer carries tens of millions of coordinates.
#
# The RTL campaign finishes layers one at a time, and each one that lands is a
# free, full-scale Tier-1 validation of the analytical engine at production
# geometry — far stronger than the sampled Tier-2 it replaces. This walks
# whatever is present and reports per layer, so it can be re-run at any point in
# the campaign and simply covers more each time.
#
# A layer only counts as compared when BOTH sides exist; missing ones are listed
# so the coverage figure is never mistaken for the whole library.

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PHASE1=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PHASE1"

RTL_ROOT=${1:-runs/library}
ANA_ROOT=${2:-runs/library_analytical}

ok=0; bad=0; missing=0
declare -a FAILED=()

for RTL in $(find "$RTL_ROOT" -name '*.parquet' -not -name '*__shard*' | sort); do
    REL=${RTL#"$RTL_ROOT/"}
    ANA="$ANA_ROOT/$REL"
    if [ ! -f "$ANA" ]; then
        echo "MISSING analytical twin: $REL"
        missing=$((missing + 1))
        continue
    fi
    # srun, not bare python: inside an sbatch allocation this keeps the step
    # accounted to the job, and it makes the script unrunnable on the submit
    # node by accident (srun outside an allocation asks the scheduler).
    OUT=$(srun --ntasks=1 python -m phase1.algorithm2.compare_libraries \
              --a "$RTL" --b "$ANA" 2>&1)
    if echo "$OUT" | grep -q "row-identical"; then
        N=$(echo "$OUT" | grep "identical rows" | tr -dc '0-9')
        echo "OK    $REL  ($N tasks, 0 mismatches)"
        ok=$((ok + 1))
    else
        echo "FAIL  $REL"
        echo "$OUT" | tail -12 | sed 's/^/        /'
        FAILED+=("$REL")
        bad=$((bad + 1))
    fi
done

echo ""
echo "Tier-1 coverage: ${ok} identical, ${bad} mismatched, ${missing} without a twin"
echo "  RTL layers present : $(find "$RTL_ROOT" -name '*.parquet' -not -name '*__shard*' | wc -l) / 60"
if [ "$bad" -gt 0 ]; then
    echo "  MISMATCHED: ${FAILED[*]}"
    echo "  A mismatch falsifies Lemma lem:bitindep or the co-operand indexing."
    echo "  Do not generate analytically until it is understood."
    exit 1
fi
