#!/bin/bash
#SBATCH --job-name=mc-gate
#SBATCH -p ps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH -o /speed-scratch/n_trinh2/mc_campaign/slurm/%x-%A_%a.out
#
# Gates of the Monte Carlo flow (mc_gate.py): task 0 G1 (tb_fv_mc against tb_fv), tasks 1-7 G2/G3 on the
# packages of the framework's commit, 8-11 G2/G3 on the board packages, 12 G4 (package differences).
#   CODE=<bundle> sbatch --array=0-4,8-12 mc_gate.sbatch ; CODE=<bundle> sbatch --array=5-7 -d afterok:<pkg job> ...
set -uo pipefail
CODE=${CODE:?set CODE}
MAIN=/speed-scratch/n_trinh2/Framework_thesis
SL=/speed-scratch/n_trinh2/SEULine
B22=$SL/runs/2026-10-22/board_1506515
B23=$SL/runs/2026-10-23/board_1515306
NEW=${NEW_PKG:-$MAIN/runs/2026-10-30/mc_pkg_1552111}
RUN_DATE=${RUN_DATE:-$(date +%F)}
OUT=$MAIN/runs/$RUN_DATE/mc_gate_${GATE_TAG:-$SLURM_ARRAY_JOB_ID}
mkdir -p $OUT
i=$SLURM_ARRAY_TASK_ID
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
W=${TMPDIR:-/tmp}/mcgate_${SLURM_ARRAY_JOB_ID}_$i
judge=($B23/lenet5/board_lenet5.npz $B23/cifar_colt/board_cifar_colt.npz $B23/traffic_sign_net/board_traffic_sign_net.npz
       $B23/kws_cnn/board_kws_cnn.npz $NEW/resnet8/board_resnet8.npz $NEW/alexnet/board_alexnet.npz $NEW/vgg16/board_vgg16.npz)
board=($B22/lenet5/board_lenet5.npz $B22/cifar_colt/board_cifar_colt.npz $B22/traffic_sign_net/board_traffic_sign_net.npz
       $B22/kws_cnn/board_kws_cnn.npz)
{ echo "date $(date +%FT%T) job ${SLURM_ARRAY_JOB_ID}_$i node $SLURMD_NODENAME code $CODE"
  md5sum $CODE/fpga_validation/host/*.py $CODE/fpga_validation/rtl/*.v $CODE/fpga_validation/tb/*.v \
         $CODE/fpga_validation/mc/*.py $CODE/fpga_validation/mc/*.v $CODE/phase1_fault_library/rtl/pe/*.v
  iverilog -V 2>&1 | head -1; } > $OUT/PROVENANCE_$i.txt
cd $CODE/fpga_validation/mc
if [ $i -eq 0 ]; then
  srun python mc_gate.py --work $W --out $OUT/g1.json
elif [ $i -le 7 ]; then
  srun python mc_gate.py --skip-g1 --pkgs ${judge[$((i-1))]} --work $W --out $OUT/g23_judge_$i.json
elif [ $i -le 11 ]; then
  srun python mc_gate.py --skip-g1 --pkgs ${board[$((i-8))]} --work $W --out $OUT/g23_board_$i.json
else
  srun python mc_gate.py --skip-g1 --board-pkgs $(IFS=,; echo "${board[*]}") \
    --judge-pkgs $(IFS=,; echo "${judge[*]:0:4}") --work $W --out $OUT/g4.json
fi
rc=$?
rm -rf $W
exit $rc
