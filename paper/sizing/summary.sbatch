#!/bin/bash
#SBATCH --job-name=accw-sum
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 1:00:00
MAIN=/speed-scratch/$USER/Framework_thesis; D=$MAIN/runs/2026-10-28/accwidth; S=/speed-scratch/$USER/SEULine/runs/2026-10-23
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
cd $D; mkdir -p summary
grep -l '"disagree": [1-9]' blocks/*.json | head; echo "blocks: $(ls blocks/*.json | wc -l)"
for spec in "lenet5_WS 1515059" "cifar_colt_OS 1515065" "traffic_sign_net_IS 1515071" "kws_cnn_OS 1515077" "resnet8_IS 1515176" "alexnet_OS 1515182" "vgg16_OS 1515286"; do
  read -r mp job <<< "$spec"
  for w in 19 22; do
    srun python accwidth.py summary --acefit $S/acefit_$job/acefit_${mp}_PE8.json --run-dir blocks --width $w --out summary/${mp}_w$w.json
  done
done
