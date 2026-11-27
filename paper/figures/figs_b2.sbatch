#!/bin/bash
#SBATCH --job-name=pe-figs
#SBATCH --output=/speed-scratch/n_trinh2/pe_crossfit_2026-11-07/logs/figs-%j.out
#SBATCH --error=/speed-scratch/n_trinh2/pe_crossfit_2026-11-07/logs/figs-%j.err
#SBATCH -p ps
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0:20:00
D=/speed-scratch/n_trinh2/pe_crossfit_2026-11-07
MAIN=/speed-scratch/n_trinh2/Framework_thesis
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export PYTHONDONTWRITEBYTECODE=1
cd $D
srun python figs_b2.py $MAIN/runs/2026-10-28/accwidth $D/results/1567226 $D/figs
which pdftoppm && for f in fig_pemap_rep fig_concentration; do pdftoppm -png -r 220 -singlefile figs/$f.pdf figs/$f; done
ls -la figs
