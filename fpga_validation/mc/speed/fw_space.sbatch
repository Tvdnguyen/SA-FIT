#!/bin/bash
#SBATCH --job-name=mc-fwspace
#SBATCH -p ps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=mc_fw_space-%j.out
#
# Framework FIT of the selected configuration of every network over the fault space that the RTL Monte
# Carlo injector reaches, i.e. without the load-interval stratum, with bootstrap intervals, from the W-bit
# Stage-2 samples of runs/2026-10-28/accwidth. With the stratum, the same estimator must reproduce
# acefit, pe_fit and tab_tradeoff.tex, otherwise the job exits non-zero. Reads its inputs only and writes
# runs/<date>/mc_fw_space_<job>/ (one JSON per network, summary and check CSVs, log, PROVENANCE.txt).
#
#   cd <dir holding fpga_validation> && sbatch fpga_validation/mc/speed/fw_space.sbatch
#   (or --export=ALL,CODE=<dir holding fpga_validation>, as the other mc jobs; ACCW, RUN_DATE, BOOT, SEED
#   likewise). runs/<date>/mc_fw_space_<job>/fw_space.json is the --fw input of mc_agg.py.

set -uo pipefail
if [ -z "${SLURM_JOB_ID:-}" ]; then echo "submit with sbatch; nothing runs outside a job"; exit 1; fi
REPO=/speed-scratch/$USER/Framework_thesis
FV_DIR=${FV_DIR:-${CODE:-$SLURM_SUBMIT_DIR}}
MC=$FV_DIR/fpga_validation/mc
SCRIPT=$MC/host/fw_space.py
ACCW=${ACCW:-$REPO/runs/2026-10-28/accwidth}
BOOT=${BOOT:-1000}
SEED=${SEED:-20261030}
RUN_DATE=${RUN_DATE:-$(date +%F)}
OUT=$REPO/runs/$RUN_DATE/mc_fw_space_$SLURM_JOB_ID
[ -f "$SCRIPT" ] || { echo "no $SCRIPT: set FV_DIR to the directory holding fpga_validation"; exit 1; }
[ -d "$ACCW/pop" ] || { echo "no $ACCW/pop"; exit 1; }
mkdir -p $OUT

set +u
if [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh
else source /usr/share/Modules/init/bash; fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate $REPO/envs/framework
set -u
NT=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT

{
  echo "run_date=$RUN_DATE job=$SLURM_JOB_ID node=$SLURMD_NODENAME start=$(date -Is)"
  echo "script=$SCRIPT md5=$(md5sum < $SCRIPT | cut -c1-32)"
  echo "sbatch=$MC/speed/fw_space.sbatch md5=$(md5sum < $MC/speed/fw_space.sbatch | cut -c1-32)"
  echo "framework_repo=$REPO commit=$(git -C $REPO rev-parse HEAD)"
  echo "arguments: --accw $ACCW --boot $BOOT --seed $SEED (default configurations: lenet5 WS, cifar_colt IS,"
  echo "  resnet8 IS, alexnet WS, vgg16 IS, traffic_sign_net IS, kws_cnn WS; W = 19)"
  echo "estimator: tools_local/seuline/acefit.py, aceschedule.py, schedule.py and phase2/seuline/acepop.py at"
  echo "  SEULine commit b2f5dc8d28; per-PE split $ACCW/tools/pe_fit.py md5=$(md5sum < $ACCW/tools/pe_fit.py | cut -c1-32)"
  echo "inputs: W-bit populations of $ACCW/accwidth.py md5=$(md5sum < $ACCW/accwidth.py | cut -c1-32)"
  grep '^post' $ACCW/PROVENANCE.txt | sed 's/^/  accwidth /'
  md5sum $ACCW/acefit_w_*/acefit_*_PE8.json $ACCW/acefit_w_*/schedule/acebudget_*_PE8.csv $ACCW/pefit_w/pefit_*_PE8.json
  echo "npz blocks: <roots of each acefit json>/<map>/{acepop8,acegate8}/L*_b*.npz (count per map in fw_space_<map>.json)"
} > $OUT/PROVENANCE.txt

cd $OUT
srun --ntasks=1 --cpus-per-task=$NT python $SCRIPT --accw $ACCW --boot $BOOT --seed $SEED --out $OUT 2>&1 | tee $OUT/fw_space.log
rc=${PIPESTATUS[0]}
echo "end=$(date -Is) exit=$rc" >> $OUT/PROVENANCE.txt
echo "FW_SPACE_DONE $OUT exit=$rc"
exit $rc
