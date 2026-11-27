#!/bin/bash
#SBATCH --job-name=bigsa-post
#SBATCH -p ps
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=8:00:00
#SBATCH --output=/speed-scratch/n_trinh2/paper_build/bigsa/logs/post-%j.out
# Dataflow selection (dfsel_pe.py = tools/dfsel.py with --pe), per-PE FIT (tools/pe_fit.py, unchanged) and the
# paper-table CSVs at 8x8, 16x16 and 32x32. Env: ACE8, ACE16, ACE32 = acefit job ids; PEFIT8 = the 8x8 pe_fit dir
# of the paper; TIMING = optional "N:paper_timing.csv ..." list.
source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/Modules/init/bash
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate /speed-scratch/n_trinh2/Framework_thesis/envs/framework
S=/speed-scratch/n_trinh2; BS=$S/paper_build/bigsa
dirs() { for j in $*; do ls -d $S/SEULine/runs/*/acefit_$j 2>/dev/null | head -1; done; }
D8=$(dirs $ACE8); D16=$(dirs $ACE16); D32=$(dirs $ACE32)
OUT=$S/Framework_thesis/runs/$(date +%F)/bigsa_$SLURM_JOB_ID
mkdir -p $OUT
{ echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME date=$(date -Is)"
  echo "acefit PE8:"; echo "$D8"; echo "acefit PE16:"; echo "$D16"; echo "acefit PE32:"; echo "$D32"
  echo "pefit PE8: $PEFIT8"; echo "timing: ${TIMING:-none}"
  md5sum $BS/dfsel_pe.py $S/paper_build/pe_fit.py $BS/bigsa_tables.py; } > $OUT/PROVENANCE.txt
set -e
srun -n1 python $BS/dfsel_pe.py --pe 8 --acefit $D8 --out $OUT/dfsel_PE8
srun -n1 python $BS/dfsel_pe.py --pe 16 --acefit $D16 --out $OUT/dfsel_PE16
srun -n1 python $BS/dfsel_pe.py --pe 32 --acefit $D32 --out $OUT/dfsel_PE32
cmp $OUT/dfsel_PE8/dfsel.csv $S/Framework_thesis/runs/2026-10-28/dfsel_1531154/dfsel.csv && echo "dfsel PE8 == dfsel_1531154"
srun -n1 python $S/paper_build/pe_fit.py --acefit $D16 $D32 --out $OUT/pefit
srun -n1 python $BS/bigsa_tables.py --dfsel 8:$OUT/dfsel_PE8 16:$OUT/dfsel_PE16 32:$OUT/dfsel_PE32 \
  --acefit $D8 $D16 $D32 --pefit $PEFIT8 $OUT/pefit ${TIMING:+--timing $TIMING} --out $OUT/tables
echo "POST_DONE $OUT"
