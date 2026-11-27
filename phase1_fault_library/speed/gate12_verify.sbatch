#!/bin/bash
# Gate 12 final acceptance check — read the merged per-layer Parquet and
# enforce schema + row-level invariants + (PE, reg, cycle) uniqueness +
# row count == |enumerate_tasks(T_map)|. Non-zero exit if any check fails.
#
# Submit (typically chained after gate12_merge):
#   sbatch --dependency=afterok:<merge_id> speed/gate12_verify.sbatch
# Or stand-alone:
#   sbatch speed/gate12_verify.sbatch

#SBATCH --job-name=gate12_verify
#SBATCH --partition=ps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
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

TMAP=$PHASE1/runs/tmaps/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}.json.gz
PARQUET=$PHASE1/runs/library/${MODEL}_${DATAFLOW}_PE${PE_R}x${PE_C}/${LAYER_TAG}.parquet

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

srun python -m phase1.algorithm2.verify \
    --parquet  "$PARQUET" \
    --tmap     "$TMAP" \
    --pe-rows  "$PE_R" \
    --pe-cols  "$PE_C"
