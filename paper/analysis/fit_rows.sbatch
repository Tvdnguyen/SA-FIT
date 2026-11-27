#!/bin/bash
#SBATCH --job-name=fitrows
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 0:10:00
#SBATCH --output=/speed-scratch/n_trinh2/paper_build/fitex/fitrows-%j.out
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate /speed-scratch/$USER/Framework_thesis/envs/framework
srun python /speed-scratch/n_trinh2/paper_build/fitex/fit_rows.py
