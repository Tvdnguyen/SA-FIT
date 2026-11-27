#!/bin/bash
#SBATCH --job-name=figs-w
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 0:30:00
#SBATCH --output=/speed-scratch/n_trinh2/Framework_thesis/runs/2026-10-29/figs_w/figs-%j.out
MAIN=/speed-scratch/$USER/Framework_thesis; SL=/speed-scratch/$USER/SEULine
D=$MAIN/runs/2026-10-29/figs_w
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
echo "date $(date -Is) job $SLURM_JOB_ID node $SLURMD_NODENAME script $(md5sum /speed-scratch/$USER/paper_build/figs_w.py)" >> $D/PROVENANCE.txt
A=""; for j in 1515059 1515065 1515071 1515077 1515176 1515182 1515286; do A="$A $SL/runs/2026-10-23/acefit_$j"; done
srun python /speed-scratch/$USER/paper_build/figs_w.py --acefit32 $A --accw $MAIN/runs/2026-10-28/accwidth \
  --pefit32 $MAIN/runs/2026-10-27/pefit_1530735 --out $D
