#!/bin/bash
#SBATCH --job-name=same-wl
#SBATCH --output=/speed-scratch/n_trinh2/timing_same_2026-11-06/logs/same-%A_%a.out
#SBATCH --error=/speed-scratch/n_trinh2/timing_same_2026-11-06/logs/same-%A_%a.err
#SBATCH -p ps
#SBATCH --constraint=speed1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=2:00:00
set -uo pipefail
TF=/speed-scratch/n_trinh2/timing_frame_2026-11-06
SW=/speed-scratch/n_trinh2/timing_same_2026-11-06
source $TF/scripts/stage2_args.sh
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
read -r m df l < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $SW/tasks.txt)
net_info $m
case $df in WS) d=0;; IS) d=1;; OS) d=2;; esac
case $m in
  lenet5|alexnet) SRC=$TF/results/stage2_1565715/n400/${m}_${df} ;;
  *) SRC=$TF/results/stage2_1566138/n400_pe8/${m}_${df} ;;
esac
L=$(printf 'L%02d_b000' $l)
export VLT_BIN=$TF/results/vlt_build/df$d/obj/Vtb FV_MC_DIR=/speed-scratch/n_trinh2/mc_campaign/code_v4/fpga_validation/mc
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PHASE1_ROOT=$MAIN/phase1_fault_library
W=${TMPDIR:-/tmp}/same_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
echo "task $SLURM_ARRAY_TASK_ID $m $df L$l node=$SLURMD_NODENAME $(lscpu | grep 'Model name')"
cd $FV_MC_DIR
srun /usr/bin/time -f "TIME step=rtl net=$m df=$df l=$l wall=%e user=%U sys=%S maxrss_kb=%M" \
  python $SW/same_rtl.py --pkg $PKG --df $df --layer $l --run-npz $SRC/acepop8/$L.npz --gate-npz $SRC/acegate8/$L.npz \
  --work $W --out $SW/results/$SLURM_ARRAY_JOB_ID/rtl/${m}_${df}_L$(printf %02d $l).json || exit 1
rm -rf $W
OUT=$SW/results/$SLURM_ARRAY_JOB_ID/stage2/${m}_${df}
mkdir -p $OUT
export PYTHONPATH=$REPO/phase2_upset_evaluation:$REPO/phase1_fault_library
export SEULINE_MAIN=$MAIN SEULINE_OUT=$OUT GIT_COMMIT=$(git -C $REPO rev-parse HEAD)
cd $OUT
COMMON="--model-name $m --dataflow $df --model-module $MODULE --checkpoint $CKD/$CKPT --dataset $DAT --dataset-name $DSN --calib $CALD/$m.calib.json --tmap-root $TMD --pe-rows 8 --pe-cols 8 --rails a $RAILARGS --no-f2 --target-layer $l --n 400 --output $OUT"
for mode in run8 gate8; do
  srun /usr/bin/time -f "TIME step=$mode net=$m df=$df l=$l wall=%e user=%U sys=%S maxrss_kb=%M" python -m phase2.seuline.acepop $mode $COMMON || exit 1
done
