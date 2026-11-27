#!/bin/bash
#SBATCH --job-name=prot-combo
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 0:15:00
#SBATCH --output=/speed-scratch/n_trinh2/paper_build/combo-%j.out
MAIN=/speed-scratch/$USER/Framework_thesis
RUN_DATE=${RUN_DATE:-$(date +%F)}
D=$MAIN/runs/$RUN_DATE/combo_$SLURM_JOB_ID; mkdir -p $D
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
echo "date $(date -Is) job $SLURM_JOB_ID node $SLURMD_NODENAME script $(md5sum /speed-scratch/$USER/paper_build/combo.py)" >> $D/PROVENANCE.txt
srun python /speed-scratch/$USER/paper_build/combo.py $MAIN/runs/2026-10-28/accwidth $MAIN/runs/2026-10-30/mc_fw_space_1553044/fw_space_summary.csv $D/combo.json | tee $D/combo.txt
