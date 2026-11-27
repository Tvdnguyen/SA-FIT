#!/bin/bash
#SBATCH --job-name=fv-dryrun
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH -p ps
#
# Dry run of the board replay on Speed, one (network, dataflow) per array task:
#   1. replay set: 150 failing + 150 safe ACE register-cycles from the INT8-judged exact samples;
#   2. replay with the FPGA design's RTL (tb backend) for the struck pass, every other pass and
#      layer exact in numpy (fault-free passes are covered by Gates 15 and 16);
#   3. clean inference of 2 images with every pass of every layer on the tb backend.
#
#   sbatch --array=0-11 --export=ALL,FV_DIR=<dir holding fpga_validation> -o <log> fv_dryrun.sbatch

set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis
FV_DIR=${FV_DIR:-$REPO}
H=$FV_DIR/fpga_validation/host
S=/speed-scratch/$USER/SEULine/runs/2026-10-22
PKG_ROOT=${PKG_ROOT:-$S/board_1506515}
RUN_DATE=${RUN_DATE:-$(date +%F)}
NETS=(lenet5 kws_cnn traffic_sign_net cifar_colt)
RUN8=(${RUN8_IDS:-1505301 1505458 1505455 1505364})
DFS=(IS OS WS)
i=$SLURM_ARRAY_TASK_ID
net=${NETS[$(( i / 3 ))]}; r8=${RUN8[$(( i / 3 ))]}; df=${DFS[$(( i % 3 ))]}
OUT=$REPO/runs/$RUN_DATE/fv_dryrun_${SLURM_ARRAY_JOB_ID}/${net}_${df}
mkdir -p $OUT

if [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh
else source /usr/share/Modules/init/bash; fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate $REPO/envs/framework
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PHASE1_ROOT=$REPO/phase1_fault_library

A8=$(ls -d /speed-scratch/$USER/SEULine/runs/*/acepop_${r8}/*_${df}/acepop8 | head -1)
PKG=$PKG_ROOT/$net/board_${net}.npz
{
  echo "run_date=$RUN_DATE job=${SLURM_ARRAY_JOB_ID}_$i node=$SLURMD_NODENAME net=$net df=$df"
  echo "acepop8=$A8 pkg=$PKG fv_dir=$FV_DIR"
  md5sum $H/*.py $FV_DIR/fpga_validation/rtl/*.v $FV_DIR/fpga_validation/tb/*.v $PKG
} > $OUT/PROVENANCE.txt
W=${TMPDIR:-/tmp}/fvdry_${SLURM_ARRAY_JOB_ID}_$i; mkdir -p $W
cd $H
srun --ntasks=1 python make_replay_set.py --acepop8 $A8 --n 150 --seed 1 --out $OUT/replay_${net}_${df}_PE8.npz \
  > $OUT/replay_set.txt 2>&1 || { cat $OUT/replay_set.txt; exit 1; }
t0=$(date +%s)
srun --ntasks=1 python fv_replay.py --pkg $PKG --df $df --mode replay --replay $OUT/replay_${net}_${df}_PE8.npz \
  --backend tb --pl-layers pass --work $W/replay --out $OUT/dry_replay.json > $OUT/dry_replay.txt 2>&1
echo "replay exit=$? seconds=$(( $(date +%s) - t0 ))" >> $OUT/steps.txt
t0=$(date +%s)
srun --ntasks=1 python fv_replay.py --pkg $PKG --df $df --mode clean --images 2 \
  --backend tb --pl-layers all --work $W/clean --out $OUT/dry_clean.json > $OUT/dry_clean.txt 2>&1
echo "clean exit=$? seconds=$(( $(date +%s) - t0 ))" >> $OUT/steps.txt
rm -rf $W
cat $OUT/steps.txt; tail -20 $OUT/dry_replay.txt; tail -12 $OUT/dry_clean.txt
