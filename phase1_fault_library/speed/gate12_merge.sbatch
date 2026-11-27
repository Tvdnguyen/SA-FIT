#!/bin/bash
# Merge step — run AFTER the gate12_array array job has completed. Combines
# all per-shard Parquet files for one layer into the canonical per-layer
# Parquet, then deletes the shards.
#
# Submit:
#   sbatch --dependency=afterok:<array_job_id> speed/gate12_merge.sbatch
# Or stand-alone once the array is finished:
#   sbatch speed/gate12_merge.sbatch
#
# Override layer with the same env vars as gate12_array.sbatch.

#SBATCH --job-name=gate12_merge
#SBATCH --partition=ps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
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

MODEL=${MODEL:-lenet5}
DATAFLOW=${DATAFLOW:-WS}
PE_R=${PE_R:-8}
PE_C=${PE_C:-8}
LAYER_TAG=${LAYER_TAG:-L00_Conv2d_0}

OUTDIR=$PHASE1/runs/library/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}
OUT_FILE=$PHASE1/runs/library/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}.parquet

mkdir -p runs/slurm

if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
else
    source /usr/share/Modules/init/bash
fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate "$ENV_PREFIX"

cd "$PHASE1"

srun python -m phase1.algorithm2.merge \
    --shard-dir "$OUTDIR" \
    --out       "$OUT_FILE" \
    --remove-shards
