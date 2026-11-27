#!/bin/bash
#SBATCH --job-name=same-agg
#SBATCH --output=/speed-scratch/n_trinh2/timing_same_2026-11-06/logs/agg-%j.out
#SBATCH --error=/speed-scratch/n_trinh2/timing_same_2026-11-06/logs/agg-%j.err
#SBATCH -p ps
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:20:00
set -uo pipefail
SW=/speed-scratch/n_trinh2/timing_same_2026-11-06
source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate /speed-scratch/n_trinh2/Framework_thesis/envs/framework
J=$1
srun python $SW/same_agg.py $J | tee $SW/results/$J/same_workload.txt
{
  echo "Same-workload timing, run date $(date +%F), array job $J, aggregation job $SLURM_JOB_ID, node $SLURMD_NODENAME"
  echo "CPU: Intel Xeon Gold 6130 @ 2.10GHz (--constraint=speed1), one Slurm CPU, one thread; RTL replay then Stage 2 on the same core in each task"
  echo "SEULine repo_dev30 $(git -C /speed-scratch/n_trinh2/SEULine/repo_dev30 rev-parse HEAD); fv_mc.py md5 $(md5sum /speed-scratch/n_trinh2/mc_campaign/code_v4/fpga_validation/mc/fv_mc.py | cut -d' ' -f1)"
  echo "Inputs: Stage 2 samples n=400 per layer of jobs 1565715 and 1566138; Verilator binaries results/vlt_build/df{0,1,2}, 8x8, 32-bit accumulator; packages of stage2_args.sh"
  echo "Stage 1 seconds: papertiming_1521331 (not re-measured). Projection: 16,500 run and 2,000 gate samples per layer, as the Stage 2 timing."
} > $SW/results/$J/PROVENANCE.txt
