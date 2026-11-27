#!/bin/bash
# Generate the COMPLETE analytical fault library: 3 models x 3 dataflows x all
# layers, into runs/library_analytical/ (never runs/library/, which is the RTL
# ground truth and must stay untouched).
#
#   bash speed/analytical_full_library.sh [CPUS_PER_JOB=1]
#
# One SLURM job per (model, dataflow) = 9 jobs, each walking its own layers
# serially. Sizing rationale: the engine sustains ~12,000 tasks/s on a single
# core (measured, TrafficSignNet L02), so the largest campaign -- SmallResNet WS
# at 12.0 M tasks -- lands in ~17 min. Nine 1-CPU jobs therefore finish in about
# the time the biggest one takes, and leave the 15-CPU RTL campaign alone.
# Excess jobs queue under the 32-CPU cap; SLURM never preempts what is running,
# so the RTL side cannot be disturbed.
#
# The engine's trust boundary is Gate 13 (tests/test_gate13_analytical_engine.py)
# plus the Tier-1 diff against the RTL library. Generating before those are green
# is fine -- the files are in a separate tree and carry
# `phase1_library_generator: analytical` in their Parquet metadata -- but they
# MUST NOT be fed to Phase 2 until compare_libraries reports zero mismatches.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PHASE1=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PHASE1"

CPUS=${1:-1}
JOBDIR=/speed-scratch/$USER/tmp
mkdir -p "$JOBDIR"

cat > "$JOBDIR/analytical_campaign.sh" <<'INNER'
#!/bin/bash
#SBATCH --job-name=ana_lib
#SBATCH --output=/speed-scratch/n_trinh2/tmp/analib_%j.out
#SBATCH --error=/speed-scratch/n_trinh2/tmp/analib_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH -p ps
set -euo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/Modules/init/bash
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate /speed-scratch/$USER/Framework_thesis/envs/framework
cd /speed-scratch/$USER/Framework_thesis/phase1_fault_library

MODEL=$1; DF=$2; PE_R=$3; PE_C=$4; BASE=${5:-runs/library_analytical}
TMAPDIR=runs/tmaps/${MODEL}_${DF}_PE${PE_R}x${PE_C}
OUTROOT=$BASE/${MODEL}_${DF}_PE${PE_R}x${PE_C}
echo "=== ${MODEL} ${DF} PE${PE_R}x${PE_C} ==="
date

for TMAP in "$TMAPDIR"/L*.json.gz; do
    TAG=$(basename "$TMAP" .json.gz)
    IDX=$((10#${TAG:1:2}))
    OUT=$OUTROOT/$TAG
    FINAL=$OUTROOT/$TAG.parquet
    if [ -f "$FINAL" ]; then
        echo "--- $TAG already present, skipping"
        continue
    fi
    mkdir -p "$OUT"
    echo "--- $TAG (layer_idx=$IDX)"
    srun python -m phase1.algorithm2.shard_runner \
        --model "$MODEL" --dataflow "$DF" \
        --pe-rows "$PE_R" --pe-cols "$PE_C" \
        --layer-idx "$IDX" --tmap "$TMAP" \
        --out-dir "$OUT" --shard-id 0 --total-shards 1 \
        --workers 1 --engine analytical --no-cross-check \
        --log-every 500000
    srun python -m phase1.algorithm2.merge --shard-dir "$OUT" --out "$FINAL"
    rm -rf "$OUT"
done
date
echo "=== done ${MODEL} ${DF}; files: ==="
ls -l "$OUTROOT"/*.parquet
INNER

# ONLY="cifar_wide_kw 8 8" (specs separated by ';') limits the campaigns to those models.
# OUTROOT_BASE=<dir> writes the libraries under <dir> instead of runs/library_analytical.
if [ -n "${ONLY:-}" ]; then
    IFS=';' read -ra SPECS <<< "$ONLY"
else
    SPECS=("traffic_sign_net 8 8" "lenet5 8 8" "small_resnet 16 16")
fi
echo "submitting $((3 * ${#SPECS[@]})) analytical campaigns (${CPUS} CPU each)"
for SPEC in "${SPECS[@]}"; do
    set -- $SPEC
    MODEL=$1; PE_R=$2; PE_C=$3
    for DF in WS IS OS; do
        JID=$(sbatch --parsable --exclude=antenna1 --cpus-per-task="$CPUS" \
              "$JOBDIR/analytical_campaign.sh" "$MODEL" "$DF" "$PE_R" "$PE_C" "${OUTROOT_BASE:-runs/library_analytical}")
        echo "  $JID  $MODEL $DF PE${PE_R}x${PE_C}"
    done
done

echo ""
echo "Output: ${OUTROOT_BASE:-runs/library_analytical}/  (RTL ground truth in runs/library/ is untouched)"
echo "When done, validate before ANY Phase-2 use:"
echo "  python -m phase1.algorithm2.compare_libraries --a <rtl>.parquet --b <analytical>.parquet"
