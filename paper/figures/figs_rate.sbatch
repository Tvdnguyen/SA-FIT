#!/bin/bash
#SBATCH --job-name=figs-rate
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 0:20:00
#SBATCH --output=/speed-scratch/n_trinh2/paper_build/figrate-%j.out
MAIN=/speed-scratch/$USER/Framework_thesis; SL=/speed-scratch/$USER/SEULine
RUN_DATE=${RUN_DATE:-$(date +%F)}
D=$MAIN/runs/$RUN_DATE/figs_rate_$SLURM_JOB_ID; mkdir -p $D
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
echo "date $(date -Is) job $SLURM_JOB_ID node $SLURMD_NODENAME script $(md5sum /speed-scratch/$USER/paper_build/figs_rate.py)" >> $D/PROVENANCE.txt
A=""; for j in 1515059 1515065 1515071 1515077 1515176 1515182 1515286; do A="$A $SL/runs/2026-10-23/acefit_$j"; done
echo "inputs acefit32:$A accw: $MAIN/runs/2026-10-28/accwidth" >> $D/PROVENANCE.txt
srun python /speed-scratch/$USER/paper_build/figs_rate.py --acefit32 $A --accw $MAIN/runs/2026-10-28/accwidth --out $D | tee $D/numbers.txt
export PATH=/encs/bin:$PATH
for f in fig_layerfit fig_layersel fig_pemap_rep fig_concentration; do pdftoppm -r 220 -png -singlefile $D/$f.pdf $D/$f; done
echo "OUT $D"; ls $D
