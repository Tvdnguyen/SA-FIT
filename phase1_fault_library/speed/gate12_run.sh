#!/bin/bash
# Gate 12 — ONE-COMMAND orchestrator. Submits smoke → array → merge →
# verify as a SLURM dependency chain so the user only issues ONE command
# and walks away. Email notifications inform when each phase finishes.
#
# Speed policy: the login node (speed-submit) is for `sbatch` only. So
# the pre-flight portion of this script (file/env existence checks,
# building the EXPORTS string) AUTO RE-LAUNCHES itself under `srun`
# (1 CPU, 1G, 10 min) when it detects it's on the login node. Once
# inside the allocation, the script runs the pre-flight + the four
# `sbatch` invocations and exits; SLURM then frees the 1-CPU allocation.
#
# Usage (defaults: LeNet-5 conv1 WS PE 8×8 — the canonical Gate 12 target):
#
#   bash speed/gate12_run.sh
#
# CPU budget defaults are tuned for a 30-CPU Speed quota:
#   TOTAL_SHARDS = 30   ← work splits into 30 shards, ~6-7 min each
#   MAX_PARALLEL = 28   ← at most 28 shards run concurrently (1 CPU/shard)
# leaves headroom for the merge / verify steps (each takes 2 CPU briefly).
#
# Override any of these via env vars:
#
#   MODEL=lenet5 LAYER_IDX=1 LAYER_TAG=L01_Conv2d_4 \
#       bash speed/gate12_run.sh
#
#   TOTAL_SHARDS=60 MAX_PARALLEL=28 bash speed/gate12_run.sh   # finer split
#   TOTAL_SHARDS=120 MAX_PARALLEL=28 bash speed/gate12_run.sh  # even finer
#   MAX_PARALLEL=0 bash speed/gate12_run.sh                    # no cap
#   SKIP_SMOKE=1 bash speed/gate12_run.sh                      # skip canary
#
# Flow:
#
#   [smoke] gate12_smoke.sbatch (L04 Linear, 1 shard, ~3 min) -- canary
#         ↓ afterok
#   [array] gate12_array.sbatch --array=0..N-1 (production layer, full sweep)
#         ↓ afterok
#   [merge] gate12_merge.sbatch (concat shards → 1 Parquet)
#         ↓ afterok
#   [verify] gate12_verify.sbatch (schema + invariants + row count)
#
# A FAIL in any phase aborts the chain (later jobs are auto-cancelled by
# SLURM's afterok semantics). Read the failure log under runs/slurm/.

set -euo pipefail

# --- Policy: login node (speed-submit) is ONLY for submitting jobs. -------
# Speed's etiquette says any work besides `sbatch` / `squeue` / file ops
# must run inside an allocation. The pre-flight steps below (existence
# checks, mkdir, env-string assembly) are trivially fast but still run
# inside a 1-CPU/1G/10-min interactive allocation per the policy. We
# auto-detect "am I on speed-submit?" and re-launch ourselves under
# `srun` so the user only ever issues `bash speed/gate12_run.sh`.
#
# When SLURM_JOB_ID is already set, we're inside an allocation already
# (either srun re-entry, or the user pre-allocated with `salloc`) and
# skip the relaunch.
if [ -z "${SLURM_JOB_ID:-}" ]; then
    HOST_SHORT=$(hostname -s 2>/dev/null || hostname)
    HOST_FQDN=$(hostname -f 2>/dev/null || hostname)
    case "$HOST_SHORT,$HOST_FQDN" in
        speed-submit,*|*,speed-submit*)
            echo "[gate12_run] on login node ($HOST_FQDN); re-launching pre-flight under srun..."
            exec srun --partition=ps \
                      --cpus-per-task=1 --mem=1G --time=00:10:00 \
                      --job-name=gate12_preflight \
                      bash "$(readlink -f "$0")" "$@"
            ;;
    esac
fi

# --- Paths ----------------------------------------------------------------
REPO_DIR=${REPO_DIR:-/speed-scratch/$USER/Framework_thesis}
ENV_PREFIX=${ENV_PREFIX:-$REPO_DIR/envs/framework}
# The GitHub repo root maps to phase1_fault_library/ on the dev machine;
# on Speed there is NO nested phase1_fault_library/ folder, so $PHASE1
# is the same as $REPO_DIR.
PHASE1=${PHASE1:-$REPO_DIR}

if [ ! -d "$PHASE1" ] || [ ! -d "$PHASE1/speed" ]; then
    echo "ERROR: cannot find the cloned repo at $PHASE1 (or it has no speed/)" >&2
    echo "       did you 'git clone git@github.com:...' into /speed-scratch/\$USER/Framework_thesis ?" >&2
    exit 1
fi
cd "$PHASE1"

# --- Production target (overridable) -------------------------------------
MODEL=${MODEL:-lenet5}
DATAFLOW=${DATAFLOW:-WS}
PE_R=${PE_R:-8}
PE_C=${PE_C:-8}
LAYER_IDX=${LAYER_IDX:-0}
LAYER_TAG=${LAYER_TAG:-L00_Conv2d_0}
# CPU budget tuned for the user's 30-CPU Speed quota:
#   TOTAL_SHARDS  = how many independent SLURM array tasks the layer is split into.
#   MAX_PARALLEL  = max array tasks running concurrently. Cap below the quota so
#                   merge/verify (2 CPU each) and any other small job can still
#                   schedule while the array is in flight.
# Reading: 'sbatch --array=0-(TOTAL_SHARDS-1)%MAX_PARALLEL'.
TOTAL_SHARDS=${TOTAL_SHARDS:-30}
MAX_PARALLEL=${MAX_PARALLEL:-28}
WORKERS=${WORKERS:-1}
CROSS_CHECK=${CROSS_CHECK:-1}
SKIP_SMOKE=${SKIP_SMOKE:-0}

# --- Pre-flight checks ---------------------------------------------------
if [ ! -d "$ENV_PREFIX" ]; then
    cat >&2 <<EOF
ERROR: conda env not found at:
  $ENV_PREFIX

One-time bootstrap (run interactively from speed-submit):

  salloc --partition=ps --cpus-per-task=4 --mem=10G --time=01:00:00
  bash $PHASE1/speed/env_setup.sh
  exit

Then re-run this script.
EOF
    exit 1
fi

TMAP=$PHASE1/runs/tmaps/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}.json.gz
if [ ! -f "$TMAP" ]; then
    cat >&2 <<EOF
ERROR: production T_map not found:
  $TMAP

This file is the Algorithm 1 output for the target layer. It should be
committed under runs/tmaps/. If you regenerated T_maps locally and forgot
to push, run on local:
  git add runs/tmaps && git commit -m "T_maps" && git push
EOF
    exit 1
fi

mkdir -p runs/slurm

# --- Common env vars passed to every sbatch -----------------------------
EXPORTS="ALL,REPO_DIR=$REPO_DIR,ENV_PREFIX=$ENV_PREFIX"
EXPORTS="$EXPORTS,MODEL=$MODEL,DATAFLOW=$DATAFLOW"
EXPORTS="$EXPORTS,PE_R=$PE_R,PE_C=$PE_C"
EXPORTS="$EXPORTS,LAYER_IDX=$LAYER_IDX,LAYER_TAG=$LAYER_TAG"
EXPORTS="$EXPORTS,TOTAL_SHARDS=$TOTAL_SHARDS,WORKERS=$WORKERS"
EXPORTS="$EXPORTS,CROSS_CHECK=$CROSS_CHECK,MAX_PARALLEL=$MAX_PARALLEL"

echo "=========================================================="
echo "Gate 12 production run  (host=$(hostname -s))"
[ -n "${SLURM_JOB_ID:-}" ] && echo "                         slurm_jobid=$SLURM_JOB_ID  <- pre-flight allocation"
echo "  model        = $MODEL"
echo "  dataflow     = $DATAFLOW"
echo "  PE           = ${PE_R}x${PE_C}"
echo "  layer        = $LAYER_TAG (idx=$LAYER_IDX)"
echo "  tmap         = $TMAP"
echo "  total shards = $TOTAL_SHARDS"
echo "  max parallel = $MAX_PARALLEL  (concurrent SLURM tasks; 1 CPU each)"
echo "  workers/shard= $WORKERS"
echo "  cross_check  = $CROSS_CHECK"
echo "  skip_smoke   = $SKIP_SMOKE"
echo "=========================================================="
echo

PREV_DEP=""

# --- Phase 1: smoke (canary, optional) ----------------------------------
if [ "$SKIP_SMOKE" -eq 0 ]; then
    SMOKE_ID=$(sbatch --parsable --export=$EXPORTS \
                 speed/gate12_smoke.sbatch)
    echo "[smoke ] job $SMOKE_ID (L04 Linear, ~3 min)"
    PREV_DEP="--dependency=afterok:$SMOKE_ID"
else
    echo "[smoke ] SKIPPED"
fi

# --- Phase 2: array (production) ----------------------------------------
# %MAX_PARALLEL caps concurrent array tasks so we never exceed the CPU quota.
# Without the cap, SLURM would queue past the quota anyway, but explicit is
# better: clearer to operators + the `%` syntax is the official idiom.
ARRAY_SPEC="0-$((TOTAL_SHARDS - 1))"
if [ "$MAX_PARALLEL" -gt 0 ] && [ "$MAX_PARALLEL" -lt "$TOTAL_SHARDS" ]; then
    ARRAY_SPEC="${ARRAY_SPEC}%${MAX_PARALLEL}"
fi
ARRAY_ID=$(sbatch --parsable $PREV_DEP \
             --array=$ARRAY_SPEC \
             --export=$EXPORTS \
             speed/gate12_array.sbatch)
echo "[array ] job $ARRAY_ID  (--array=$ARRAY_SPEC ; $TOTAL_SHARDS total, ≤$MAX_PARALLEL concurrent)"

# --- Phase 3: merge (after entire array completes) ----------------------
MERGE_ID=$(sbatch --parsable \
             --dependency=afterok:$ARRAY_ID \
             --export=$EXPORTS \
             speed/gate12_merge.sbatch)
echo "[merge ] job $MERGE_ID"

# --- Phase 4: verify (acceptance check) ---------------------------------
VERIFY_ID=$(sbatch --parsable \
              --dependency=afterok:$MERGE_ID \
              --export=$EXPORTS \
              speed/gate12_verify.sbatch)
echo "[verify] job $VERIFY_ID"

echo
echo "All jobs submitted. The chain will run unattended:"
echo "  squeue -u $USER                                            # see queue"
echo "  squeue -u $USER -j $ARRAY_ID -t PENDING,RUNNING            # array only"
echo "  watch -n 30 squeue -u $USER                                # live view"
echo "  tail -f $PHASE1/runs/slurm/gate12_array-${ARRAY_ID}_0.out  # one shard"
echo "  tail -f $PHASE1/runs/slurm/gate12_verify-${VERIFY_ID}.out  # final"
echo
echo "When the chain completes, the per-layer Parquet will be at:"
OUT="$PHASE1/runs/library/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}.parquet"
echo "  $OUT"
echo
echo "To push the Parquet back to GitHub:"
echo "  cd $PHASE1 && git add runs/library/"
echo "  git commit -m 'Gate 12: $MODEL $LAYER_TAG $DATAFLOW (Speed job $ARRAY_ID)'"
echo "  git push origin main"
