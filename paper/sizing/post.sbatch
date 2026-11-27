#!/bin/bash
#SBATCH --job-name=accw-post
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH -t 6:00:00
# FIT, schedule, per-PE split and dataflow selection of the arrays with the sized accumulator,
# from the W-bit populations under pop/, with the tools of the 32-bit runs.
SL=/speed-scratch/$USER/SEULine; MAIN=/speed-scratch/$USER/Framework_thesis
D=$MAIN/runs/2026-10-28/accwidth; P=$D/pop; T=$D/tools
REPO=$SL/repo_dev28
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
export PYTHONPATH=$REPO/phase2_upset_evaluation:$REPO/phase1_fault_library OMP_NUM_THREADS=1
cd $REPO
echo "post date $(date -Is) job $SLURM_JOB_ID node $SLURMD_NODENAME repo $(git -C $REPO rev-parse --short HEAD)" >> $D/PROVENANCE.txt
echo "blocks with a check disagreement: $(grep -l '"check_disagree": [1-9]' $P/*/*/*/*.accwidth.json | wc -l)"
echo "blocks with an overflow: $(grep -l '"overflow": [1-9]' $P/*/*/*/*.accwidth.json | wc -l)"
echo "blocks: $(ls $P/*/*/*/*.accwidth.json | wc -l)"
TM=$MAIN/phase1_fault_library/runs/tmaps
DIRS=""
for spec in "lenet5 acepop_1514997,acepop_1515058 $TM" "cifar_colt acepop_1515063,acepop_1515064 $TM" \
            "traffic_sign_net acepop_1515069,acepop_1515070 $TM" "resnet8 acepop_1515174,acepop_1515175 $TM" \
            "kws_cnn acepop_1515075,acepop_1515076 $SL/runs/2026-10-18/gate8_1476697/tmaps" \
            "alexnet acepop_1515180,acepop_1515181 $SL/runs/2026-10-18/gate8_1476670/tmaps" \
            "vgg16 acepop_1515186,acepop_1515284,acepop_1515285 $SL/runs/2026-10-18/gate8_1476856/tmaps"; do
  read -r m roots tm <<< "$spec"
  R=$(echo $roots | tr ',' '\n' | sed "s|^|$P/|" | paste -sd,)
  O=$D/acefit_w_$m; mkdir -p $O
  srun python tools_local/seuline/acefit.py --model $m --pe 8 --roots $R --tmap-root $tm --fit-bit 9.09e-5 --boot 2000 \
    --pop-dir acepop8 --gate-dir acegate8 --out $O || { echo "acefit $m failed"; continue; }
  for df in IS OS WS; do
    srun python tools_local/seuline/aceschedule.py --acefit $O/acefit_${m}_${df}_PE8.json --out $O/schedule || echo "schedule $m $df failed"
  done
  DIRS="$DIRS $O"
done
srun python $T/pe_fit.py --acefit $DIRS --out $D/pefit_w
srun python $T/dfsel.py --acefit $DIRS --out $D/dfsel_w
cat $D/dfsel_w/*.csv 2>/dev/null | head -30
