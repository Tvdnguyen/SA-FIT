#!/bin/bash
#SBATCH --job-name=pefit
#SBATCH -p ps
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=/speed-scratch/n_trinh2/paper_build/pefit-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/Modules/init/bash
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate /speed-scratch/n_trinh2/Framework_thesis/envs/framework
IDS="1515059 1515065 1515071 1515077 1515176 1515182 1515286"
DIRS=$(for j in $IDS; do ls -d /speed-scratch/n_trinh2/SEULine/runs/*/acefit_$j 2>/dev/null | head -1; done)
OUT=/speed-scratch/n_trinh2/Framework_thesis/runs/$(date +%F)/pefit_$SLURM_JOB_ID
mkdir -p $OUT
{ echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME date=$(date -Is)"; echo "inputs:"; echo "$DIRS"; md5sum /speed-scratch/n_trinh2/paper_build/pe_fit.py; } > $OUT/PROVENANCE.txt
srun python /speed-scratch/n_trinh2/paper_build/pe_fit.py --acefit $DIRS --out $OUT
echo "PEFIT_DONE $OUT" > /speed-scratch/n_trinh2/paper_build/LATEST_PEFIT.txt
