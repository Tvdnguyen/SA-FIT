#!/bin/bash
#SBATCH --job-name=swfi
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 6:00:00
#SBATCH --array=0-55
#SBATCH --output=/speed-scratch/n_trinh2/paper_build/swfi/log/swfi-%A_%a.out
MAIN=/speed-scratch/$USER/Framework_thesis; SL=/speed-scratch/$USER/SEULine
RUN_DATE=${RUN_DATE:-$(date +%F)}
D=$MAIN/runs/$RUN_DATE/swfi_$SLURM_ARRAY_JOB_ID; mkdir -p $D/tasks
NETS=(lenet5 cifar_colt traffic_sign_net kws_cnn resnet8 alexnet vgg16)
PKGS=($SL/runs/2026-10-23/board_1515306/lenet5/board_lenet5.npz
      $SL/runs/2026-10-23/board_1515306/cifar_colt/board_cifar_colt.npz
      $SL/runs/2026-10-23/board_1515306/traffic_sign_net/board_traffic_sign_net.npz
      $SL/runs/2026-10-23/board_1515306/kws_cnn/board_kws_cnn.npz
      $MAIN/runs/2026-10-30/mc_pkg_1553197/resnet8/board_resnet8.npz
      $MAIN/runs/2026-10-30/mc_pkg_1552111/alexnet/board_alexnet.npz
      $MAIN/runs/2026-10-30/mc_pkg_1552111/vgg16/board_vgg16.npz)
i=$((SLURM_ARRAY_TASK_ID / 8)); t=$((SLURM_ARRAY_TASK_ID % 8))
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
[ $SLURM_ARRAY_TASK_ID -eq 0 ] && echo "date $(date -Is) job $SLURM_ARRAY_JOB_ID script $(md5sum /speed-scratch/$USER/paper_build/swfi/swfi.py) chain code_v3 n=5000 x 8 tasks per network" >> $D/PROVENANCE.txt
srun python /speed-scratch/$USER/paper_build/swfi/swfi.py run --pkg ${PKGS[$i]} --net ${NETS[$i]} --n 5000 \
  --seed $((20261101 + 100 * i + t)) --out $D/tasks/${NETS[$i]}_$t.json
