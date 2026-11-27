#!/bin/bash
#SBATCH --job-name=mc-replay
#SBATCH -p ps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --array=0-127
#SBATCH -o /speed-scratch/n_trinh2/mc_campaign/slurm/%x-%A_%a.out
#
# The eight PYNQ-Z2 campaigns (4 x W bits, 4 x 32 bits; 16,519 upsets each) replayed in simulation by
# fv_mc.py --mode replay on the packages the board used: verdict for verdict against the board.
set -uo pipefail
CODE=${CODE:?set CODE}
MAIN=/speed-scratch/n_trinh2/Framework_thesis
B22=/speed-scratch/n_trinh2/SEULine/runs/2026-10-22/board_1506515
RUN_DATE=${RUN_DATE:-$(date +%F)}
OUT=$MAIN/runs/$RUN_DATE/mc_replay_${SLURM_ARRAY_JOB_ID}
mkdir -p $OUT
i=$SLURM_ARRAY_TASK_ID
camp=(lenet5:WS:19 kws_cnn:OS:22 traffic_sign_net:IS:19 cifar_colt:OS:22 lenet5:WS:32 kws_cnn:OS:32
      traffic_sign_net:IS:32 cifar_colt:OS:32)
c=$((i / 16)); part=$((i % 16))
IFS=: read net df w <<< "${camp[$c]}"
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ $i -eq 0 ] && { echo "date $(date +%FT%T) job $SLURM_ARRAY_JOB_ID node $SLURMD_NODENAME code $CODE";
  md5sum $CODE/fpga_validation/host/*.py $CODE/fpga_validation/rtl/*.v $CODE/fpga_validation/mc/*.py \
         $CODE/fpga_validation/mc/*.v $CODE/phase1_fault_library/rtl/pe/*.v $B22/*/board_*.npz $CODE/board_sfi/*.json; } \
  > $OUT/PROVENANCE.txt
W=${TMPDIR:-/tmp}/mcrep_${SLURM_ARRAY_JOB_ID}_$i
cd $CODE/fpga_validation/mc
srun python fv_mc.py --pkg $B22/$net/board_$net.npz --df $df --acc-bits $w --mode replay \
  --replay $CODE/board_sfi/sfi_${net}_${df}_acc${w}_all.json --task $part --ntasks 16 --work $W \
  --out $OUT/replay_${net}_${df}_acc${w}_p$(printf %02d $part).npz
rc=$?
rm -rf $W
exit $rc
