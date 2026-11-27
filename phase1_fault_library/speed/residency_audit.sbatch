#!/bin/bash
# P1-1 — prove the residency column before any recomputed FIT number is trusted.
#
# Two parts, in order:
#   1. phase1.algorithm2.verify on all 60 (parquet, T_map) pairs. Check #9 is
#      the one that matters here: residency_cycles >= 1, exactly 1 on every
#      streaming-class row, and equal to the weight recomputed from the T_map
#      and the pass schedule. Every layer is run even after one fails, so the
#      log shows the whole picture instead of the first casualty.
#   2. phase1.algorithm2.residency_audit — the amplification table
#      A = sum(residency_cycles)/n_rows per (dataflow, register), written to
#      runs/<date>/residency_audit/. A is the factor a corrected FIT number is
#      expected to move by; without it a shift cannot be attributed.
#
# R31 (check #10) is bounded rather than exhaustive: it was closed by the
# campaign's own acceptance run and re-proving it is not what this job is for.
#
# Submit:
#   sbatch phase1_fault_library/speed/residency_audit.sbatch

#SBATCH --job-name=resid_audit
#SBATCH --partition=ps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=runs/slurm/%x-%j.out
#SBATCH --error=runs/slurm/%x-%j.err

set -uo pipefail

REPO_DIR=${REPO_DIR:-/speed-scratch/$USER/Framework_thesis}
ENV_PREFIX=${ENV_PREFIX:-$REPO_DIR/envs/framework}
# The repo root also carries an empty runs/library left over from an earlier
# layout. The library with data in it is the one under phase1_fault_library.
PHASE1=${PHASE1:-$REPO_DIR/phase1_fault_library}
LIBRARY=${LIBRARY:-$PHASE1/runs/library}
TMAPS=${TMAPS:-$PHASE1/runs/tmaps}
R31_SAMPLES=${R31_SAMPLES:-200}
R31_MAX_SCAN=${R31_MAX_SCAN:-50000}

# Every result lands under a dated root, never beside an older one. A number
# produced before the residency weighting was corrected and a number produced
# after are not comparable, and the two are indistinguishable once they share a
# filename. The date is taken at job start, not written by hand.
#
# The job id is in the name as well as the date, because two runs on the same
# day is the normal case the moment anything is being fixed, and a date alone
# would let the second silently overwrite the first.
RUN_DATE=${RUN_DATE:-$(date +%F)}
RESULT_DIR=${RESULT_DIR:-$PHASE1/runs/$RUN_DATE/residency_audit_${SLURM_JOB_ID:-local}}

mkdir -p "$REPO_DIR/runs/slurm" "$RESULT_DIR"

if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
else
    source /usr/share/Modules/init/bash
fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate "$ENV_PREFIX"

echo "Job ${SLURM_JOB_ID:-local} on ${SLURMD_NODENAME:-$(hostname)}"
echo "Python: $(which python)"
echo "Library: $LIBRARY"
echo "Results: $RESULT_DIR"

# Provenance beside the numbers. Which commit produced them is the first thing
# asked of any result that disagrees with an earlier one.
{
    echo "run_date=$RUN_DATE"
    echo "job_id=${SLURM_JOB_ID:-local}"
    echo "node=${SLURMD_NODENAME:-$(hostname)}"
    echo "commit=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "library=$LIBRARY"
    echo "r31_samples=$R31_SAMPLES"
} > "$RESULT_DIR/PROVENANCE.txt"

cd "$PHASE1"

if [ ! -d "$LIBRARY" ]; then
    echo "FATAL: library not found at $LIBRARY"
    exit 2
fi

n_ok=0
n_fail=0
failed_layers=""

for dir in "$LIBRARY"/*/; do
    ctx=$(basename "$dir")
    # <model>_<dataflow>_PE<rows>x<cols>
    dims=${ctx##*_PE}
    pe_r=${dims%x*}
    pe_c=${dims#*x}
    if [ -z "$pe_r" ] || [ -z "$pe_c" ]; then
        echo "SKIP $ctx: cannot read PE dimensions from the directory name"
        continue
    fi

    for pq in "$dir"*.parquet; do
        [ -e "$pq" ] || continue
        tag=$(basename "$pq" .parquet)
        tmap="$TMAPS/$ctx/$tag.json.gz"
        if [ ! -f "$tmap" ]; then
            echo "FAIL $ctx/$tag: T_map missing at $tmap"
            n_fail=$((n_fail + 1))
            failed_layers="$failed_layers $ctx/$tag(no-tmap)"
            continue
        fi

        echo "--- verify $ctx/$tag  (PE ${pe_r}x${pe_c})"
        srun --ntasks=1 python -m phase1.algorithm2.verify \
            --parquet "$pq" \
            --tmap "$tmap" \
            --pe-rows "$pe_r" \
            --pe-cols "$pe_c" \
            --r31-samples "$R31_SAMPLES" \
            --r31-max-scan "$R31_MAX_SCAN" \
            --quiet
        rc=$?
        if [ $rc -eq 0 ]; then
            n_ok=$((n_ok + 1))
        else
            n_fail=$((n_fail + 1))
            failed_layers="$failed_layers $ctx/$tag(rc=$rc)"
        fi
    done
done

echo
echo "=== verify summary: $n_ok passed, $n_fail failed ==="
if [ $n_fail -gt 0 ]; then
    echo "failed:$failed_layers"
fi
{
    echo "verify_passed=$n_ok"
    echo "verify_failed=$n_fail"
    echo "failed_layers=$failed_layers"
} > "$RESULT_DIR/verify_summary.txt"

echo
echo "=== amplification table ==="
srun --ntasks=1 python -m phase1.algorithm2.residency_audit \
    --library "$LIBRARY" \
    --tmaps "$TMAPS" \
    --output "$RESULT_DIR/residency_audit.csv" \
    | tee "$RESULT_DIR/residency_audit.log"
audit_rc=${PIPESTATUS[0]}

echo
if [ $n_fail -gt 0 ] || [ $audit_rc -ne 0 ]; then
    echo "P1-1 FAILED (verify_failures=$n_fail audit_rc=$audit_rc)"
    exit 1
fi
echo "P1-1 PASSED — residency column proved on all $n_ok layers"
