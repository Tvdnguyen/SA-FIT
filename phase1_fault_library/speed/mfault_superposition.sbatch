#!/bin/bash
#SBATCH --job-name=mfsup
#SBATCH --output=runs/slurm/%x-%A_%a.out
#SBATCH --error=runs/slurm/%x-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH -p ps
#
# Interaction of two-strike events on the multi-register RTL (pilot E1), one
# (dataflow, array size) per array task:
#   sbatch --array=0-5 --export=ALL,RUN_DATE=<date> phase1_fault_library/speed/mfault_superposition.sbatch
set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis
if [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh
else source /usr/share/Modules/init/bash; fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate $REPO/envs/framework
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
command -v iverilog >/dev/null || { echo "iverilog is not on PATH"; exit 2; }

RUN_DATE=${RUN_DATE:-$(date +%F)}
OUT=$REPO/runs/$RUN_DATE/mfsup_$SLURM_ARRAY_JOB_ID; mkdir -p $OUT
DFS=(WS IS OS); PES=(4 8)
i=$SLURM_ARRAY_TASK_ID
df=${DFS[$(( i / 2 ))]}; pe=${PES[$(( i % 2 ))]}
if [ "$i" = "0" ]; then
  { echo "run_date=$RUN_DATE"; echo "array_job_id=$SLURM_ARRAY_JOB_ID"; echo "commit=$(cd $REPO && git rev-parse HEAD)";
    echo "script=phase1_fault_library/speed/mfault_superposition.sbatch";
    echo "module=phase1.fault_mapping.mfault_superposition events=500 tile=8 p_zero=0.4"; } > $OUT/PROVENANCE.txt
fi
cd $REPO/phase1_fault_library
echo "task $i df=$df pe=$pe node=$SLURMD_NODENAME"
srun python -m phase1.fault_mapping.mfault_superposition --out $OUT/${df}_pe${pe} \
  --events 500 --seed $i --pe $pe --tile 8 --p-zero 0.4 --dataflows $df
rc=$?
rm -rf $OUT/${df}_pe${pe}/work_*
exit $rc
