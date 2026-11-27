#!/bin/bash
#SBATCH --job-name=accwb-need
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 2:00:00
# Array accumulator width per (PE, dataflow) at 16x16 and 32x32, from the T_maps of every network.
SL=/speed-scratch/$USER/SEULine; MAIN=/speed-scratch/$USER/Framework_thesis
D=$MAIN/runs/2026-10-29/accwidth_bigsa; REPO=$SL/repo_dev28
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export PYTHONPATH=$REPO/phase2_formal_verification:$REPO/phase1_fault_library OMP_NUM_THREADS=1
cd $REPO
echo "need date $(date -Is) job $SLURM_JOB_ID node $SLURMD_NODENAME repo $(git -C $REPO rev-parse --short HEAD)" >> $D/PROVENANCE.txt
srun python $D/need.py $D/need_in.txt $D/widths.txt
cat $D/widths.txt
