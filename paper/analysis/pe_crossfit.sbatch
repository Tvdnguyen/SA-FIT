#!/bin/bash
#SBATCH --job-name=pe-cf
#SBATCH --output=/speed-scratch/n_trinh2/pe_crossfit_2026-11-07/logs/cf-%A_%a.out
#SBATCH --error=/speed-scratch/n_trinh2/pe_crossfit_2026-11-07/logs/cf-%A_%a.err
#SBATCH -p ps
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=2:00:00
set -uo pipefail
D=/speed-scratch/n_trinh2/pe_crossfit_2026-11-07
MAIN=/speed-scratch/n_trinh2/Framework_thesis
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
read -r net df < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $D/cfgs.txt)
srun python $D/pe_crossfit.py /speed-scratch/n_trinh2/mc_campaign/code_v4/fpga_validation/mc/host --accw $MAIN/runs/2026-10-28/accwidth --net $net --df $df --out $D/results/$SLURM_ARRAY_JOB_ID/cf_${net}_${df}.json
