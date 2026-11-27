#!/bin/bash
#SBATCH --job-name=accwb-post
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH -t 8:00:00
# FIT, schedule, per-PE split and dataflow selection of the 16x16 and 32x32 arrays with the sized accumulator,
# from the W-bit populations under pop/, with the tools of the 32-bit big-array runs.
SL=/speed-scratch/$USER/SEULine; MAIN=/speed-scratch/$USER/Framework_thesis; BS=/speed-scratch/$USER/paper_build/bigsa
D=$MAIN/runs/2026-10-29/accwidth_bigsa; O0=$D/post_$SLURM_JOB_ID; P=$D/pop; D8=$MAIN/runs/2026-10-28/accwidth
REPO=$SL/repo_dev28
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export PYTHONPATH=$REPO/phase2_formal_verification:$REPO/phase1_fault_library OMP_NUM_THREADS=1
cd $REPO
echo "post date $(date -Is) job $SLURM_JOB_ID node $SLURMD_NODENAME repo $(git -C $REPO rev-parse --short HEAD)" >> $D/PROVENANCE.txt
echo "blocks with a check disagreement: $(grep -l '"check_disagree": [1-9]' $P/*/*/*/*.accwidth.json | wc -l)"
echo "blocks with an overflow: $(grep -l '"overflow": [1-9]' $P/*/*/*/*.accwidth.json | wc -l)"
echo "blocks: $(ls $P/*/*/*/*.accwidth.json | wc -l) (expected $(cat $D/tasks.txt | wc -l))"
declare -A DIRS
mkdir -p $O0
while read -r -u 3 m pe L tm groot runs; do
  R=$(for s in $runs; do echo $P/$(basename ${s%%:*}); done | paste -sd,),$P/$(basename $groot)
  O=$O0/acefit_w_${m}_pe$pe; mkdir -p $O
  srun python tools_local/seuline/acefit.py --model $m --pe $pe --roots $R --tmap-root $tm --fit-bit 9.09e-5 --boot 2000 \
    --pop-dir acepop8 --gate-dir acegate8 --out $O || { echo "acefit $m pe$pe failed"; continue; }
  for df in IS OS WS; do
    srun python tools_local/seuline/aceschedule.py --acefit $O/acefit_${m}_${df}_PE$pe.json --out $O/schedule || echo "schedule $m $df pe$pe failed"
  done
  DIRS[$pe]="${DIRS[$pe]} $O"
done 3< $D/nets.txt
srun python $BS/dfsel_pe.py --pe 16 --acefit ${DIRS[16]} --out $O0/dfsel_w_PE16
srun python $BS/dfsel_pe.py --pe 32 --acefit ${DIRS[32]} --out $O0/dfsel_w_PE32
srun python $SL/../paper_build/pe_fit.py --acefit ${DIRS[16]} ${DIRS[32]} --out $O0/pefit_w
srun python $BS/bigsa_tables.py --dfsel 8:$D8/dfsel_w 16:$O0/dfsel_w_PE16 32:$O0/dfsel_w_PE32 \
  --acefit $D8/acefit_w_* ${DIRS[16]} ${DIRS[32]} --pefit $D8/pefit_w $O0/pefit_w --out $O0/tables || echo "tables failed"
cat $O0/dfsel_w_PE16/dfsel.csv $O0/dfsel_w_PE32/dfsel.csv
echo POST_DONE
