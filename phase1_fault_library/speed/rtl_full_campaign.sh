#!/bin/bash
# Fire-and-forget RTL campaign: every (model, dataflow, layer) that does not yet
# have a merged Parquet under runs/library/.
#
#   bash speed/rtl_full_campaign.sh [WORKERS=8] [--dry-run]
#
# Each layer becomes the usual gate12_layer.sh chain (array -> merge -> verify,
# afterok). Layers already present are skipped, so re-running after a partial
# campaign resumes rather than redoes.
#
# Pacing: unlike campaign_submit.sh — which REFUSES to exceed the CPU budget so
# that a hand-driven batch keeps honest wall-clock estimates — this driver
# submits everything and lets SLURM queue the excess under AssocGrpCpuLimit.
# That is the right trade for an unattended multi-day run: no human in the loop
# between batches. The cost is that per-layer wall-clock no longer predicts
# campaign wall-clock; read progress from the parquet count, not from any single
# job's elapsed time.
#
# WHY THE DEFAULT IS 7, NOT 8. The chain is array -> merge -> verify, and merge
# and verify each need 2 CPUs. At WORKERS=8, four arrays consume exactly the
# 32-CPU cap and leave nothing for them: every finished layer's merge sits in
# AssocGrpCpuLimit while SLURM starts the next array instead. Observed on the
# first run — 27 layers finished computing and none of them merged, so the
# campaign produced shards and zero usable libraries. At 7, four arrays take 28
# and the remaining 4 CPUs keep merge+verify flowing. The ~12% throughput given
# up buys the difference between a campaign that finishes layers and one that
# only starts them.
#
# If a campaign is already running in the broken configuration, deprioritise the
# queued arrays so the ready merges win the next free slot:
#   for J in $(squeue -u $USER -t PENDING -h -o "%i %j" \
#              | awk '$2=="gate12_array"{print $1}'); do
#       scontrol update jobid=${J%%_*} nice=5000
#   done

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PHASE1=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$PHASE1"

WORKERS=${1:-7}
DRY=${2:-}

submitted=0
skipped=0

for SPEC in "traffic_sign_net 8 8" "lenet5 8 8" "small_resnet 16 16"; do
    set -- $SPEC
    MODEL=$1; PE_R=$2; PE_C=$3
    for DF in WS IS OS; do
        TMAPDIR="runs/tmaps/${MODEL}_${DF}_PE${PE_R}x${PE_C}"
        [ -d "$TMAPDIR" ] || { echo "no T_maps: $TMAPDIR" >&2; continue; }
        for TMAP in "$TMAPDIR"/L*.json.gz; do
            TAG=$(basename "$TMAP" .json.gz)
            IDX=$((10#${TAG:1:2}))
            FINAL="runs/library/${MODEL}_${DF}_PE${PE_R}x${PE_C}/${TAG}.parquet"
            if [ -f "$FINAL" ]; then
                echo "skip  ${MODEL} ${DF} ${TAG} (already merged)"
                skipped=$((skipped + 1))
                continue
            fi
            echo "SUBMIT ${MODEL} ${DF} ${TAG} (idx=${IDX}, ${WORKERS} CPU)"
            if [ "$DRY" != "--dry-run" ]; then
                bash "$SCRIPT_DIR/gate12_layer.sh" \
                    "$MODEL" "$DF" "$IDX" "$TAG" "$PE_R" "$PE_C" "$WORKERS" \
                    | grep -E '^(ARRAY|MERGE|VERIFY)='
            fi
            submitted=$((submitted + 1))
        done
    done
done

echo ""
echo "submitted=${submitted}  skipped=${skipped}"
echo "Progress:  find runs/library -name '*.parquet' | wc -l    # target 60"
echo "Queue:     squeue -u \$USER -o \"%.10i %.20j %.2t %.10M %.6D %R\""
