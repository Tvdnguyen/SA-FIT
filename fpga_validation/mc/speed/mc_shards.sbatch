#!/bin/bash
#SBATCH --job-name=mc-shard
#SBATCH -p ps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=08:00:00
#SBATCH -o /speed-scratch/n_trinh2/mc_campaign/slurm/%x-%A_%a.out
#
# One shard of a Monte Carlo campaign per array task: line OFFSET + task of SHARDS, fields
#   net df W mode n_total ntasks task seed pkg [extra fv_mc.py arguments ...]
# A shard whose output exists is skipped, so a wave can be resubmitted.
set -uo pipefail
CODE=${CODE:?set CODE}
SHARDS=${SHARDS:?set SHARDS}
OUTROOT=${OUTROOT:?set OUTROOT}
MAIN=/speed-scratch/n_trinh2/Framework_thesis
line=$(sed -n "$(( ${OFFSET:-0} + SLURM_ARRAY_TASK_ID + 1 ))p" $SHARDS)
[ -z "$line" ] && exit 0
read -r net df w mode n nt t seed pkg extra <<< "$line"
tag=${net}_${df}_acc${w}_${mode}_s${seed}_t$(printf %04d $t)
OUT=$OUTROOT/$net
mkdir -p $OUT
[ -f $OUT/$tag.npz ] && exit 0
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=${TMPDIR:-/tmp}/mcsh_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
cd $CODE/fpga_validation/mc
srun python fv_mc.py --pkg $pkg --df $df --acc-bits $w --mode $mode --n $n --ntasks $nt --task $t --seed $seed \
  --work $W --out $OUT/$tag.npz $extra > $OUT/$tag.log 2>&1
rc=$?
rm -rf $W
exit $rc
