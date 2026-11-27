#!/bin/bash
#SBATCH --job-name=dfsel
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=0:10:00
#SBATCH --output=/speed-scratch/n_trinh2/paper_build/dfsel-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/Modules/init/bash
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate /speed-scratch/n_trinh2/Framework_thesis/envs/framework
S=/speed-scratch/n_trinh2
IDS="1515059 1515065 1515071 1515077 1515176 1515182 1515286"
DIRS=$(for j in $IDS; do ls -d $S/SEULine/runs/*/acefit_$j 2>/dev/null | head -1; done)
OUT=$S/Framework_thesis/runs/$(date +%F)/dfsel_$SLURM_JOB_ID
mkdir -p $OUT
{ echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME date=$(date -Is)"; echo "acefit:"; echo "$DIRS"; md5sum $S/paper_build/dfsel.py; } > $OUT/PROVENANCE.txt
srun python $S/paper_build/dfsel.py --acefit $DIRS --out $OUT
