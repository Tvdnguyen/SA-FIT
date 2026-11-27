#!/bin/bash
#SBATCH --job-name=accwb
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH -t 1-00:00:00
# One block of the W-bit re-judge at 16x16 or 32x32 (accwidth.py of the 8x8 run, plus --width).
# TASKS lines: mode model df layer block blocks n seed root tmaps pe. W from widths.txt (need.sbatch).
SL=/speed-scratch/$USER/SEULine; MAIN=/speed-scratch/$USER/Framework_thesis
D=$MAIN/runs/2026-10-29/accwidth_bigsa; REPO=$SL/repo_dev28
TID=${SLURM_ARRAY_TASK_ID:-0}
read -r mode m df l blk nb n seed ROOT TMD pe < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
W=$(awk -v p=$pe -v d=$df '$1==p && $2==d {print $3}' $D/widths.txt)
[ -n "$W" ] || { echo "no width for PE $pe $df"; exit 1; }
CKD=$MAIN/ckpts; CALD=$MAIN/runs/calib; DAT=$MAIN/data; EXTRA=""
case $m in
  lenet5) MODULE=phase2.models.lenet5_float:LeNet5Float; CKPT=LeNet5Float_mnist.pt; DSN=mnist ;;
  traffic_sign_net) MODULE=phase2.models.traffic_sign_net_float:TrafficSignNetFloat; CKPT=TrafficSignNetFloat_gtsrb.pt; DSN=gtsrb ;;
  cifar_colt) MODULE=phase2.models.cifar_colt_float:CifarColtFloat; CKPT=CifarColtFloat_cifar2020.pt; DSN=cifar10_colt ;;
  resnet8) MODULE=phase2.models.resnet8_float:ResNet8Float; CKPT=ResNet8Float_cifar10.pt; DSN=cifar10
     EXTRA="--pool-rails $SL/runs/2026-10-17/poolrail_1474308/poolrail_resnet8.json --avgpool-rail input --avgpool-range 24.77621841430664" ;;
  alexnet) MODULE=phase2.models.alexnet_float:AlexNetFloat; CKPT=AlexNetFloat_cifar10.pt; DSN=cifar10
     CKD=$SL/ckpts; CALD=$SL/calib ;;
  kws_cnn) MODULE=phase2.models.kws_cnn_float:KWSCNNFloat; CKPT=KWSCNNFloat_speech_commands.pt; DSN=speech_commands
     CKD=$SL/ckpts; CALD=$SL/calib; DAT=$SL/data ;;
  vgg16) MODULE=phase2.models.vgg16_float:VGG16Float; CKPT=VGG16Float_cifar10.pt; DSN=cifar10_colt
     CKD=$SL/ckpts; CALD=$SL/calib ;;
esac
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export PYTHONPATH=$REPO/phase2_formal_verification:$REPO/phase1_fault_library OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SEULINE_MAIN=$MAIN
cd $REPO
echo "date $(date -Is) job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$TID node $SLURMD_NODENAME repo $(git -C $REPO rev-parse --short HEAD) task '$mode $m $df $l $blk $nb $n $seed $(basename $ROOT) pe$pe W$W' accwidth $(md5sum $D/accwidth.py | cut -c1-12)" >> $D/PROVENANCE.txt
srun python $D/accwidth.py $mode --model-name $m --dataflow $df --model-module $MODULE --checkpoint $CKD/$CKPT \
  --dataset $DAT --dataset-name $DSN --calib $CALD/$m.calib.json --tmap-root $TMD --target-layer $l --block $blk \
  --blocks $nb --n $n --seed $seed --root $ROOT --pop-out $D/pop --pe-rows $pe --pe-cols $pe --width $W --no-f2 $EXTRA
