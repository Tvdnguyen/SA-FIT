#!/bin/bash
#SBATCH --job-name=fv-fpga
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH -p ps
#
# F1 of the FPGA validation, one dataflow per array task (0 WS, 1 IS, 2 OS):
#   1. out-of-context place and route of fv_top on the Zynq-7020 (reports, netlist);
#   2. one bus program of back-to-back passes on the RTL (iverilog) and on the
#      post-route functional netlist (xsim); the read-backs must be identical;
#   3. bitstream and .hwh of the PYNQ-Z2 design (Zynq PS + fv_top).
#
#   sbatch --array=0-2 --export=ALL,FV_DIR=<dir holding fpga_validation> -o <log> fv_fpga.sbatch

set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis
FV_DIR=${FV_DIR:-$REPO}
FV=$FV_DIR/fpga_validation
P1=$REPO/phase1_fault_library
RUN_DATE=${RUN_DATE:-$(date +%F)}
PE=${PE:-8}; DEPTH=${DEPTH:-512}; export ACC_BITS=${ACC_BITS:-32}; LEN=${LEN:-64}; PERIOD=${PERIOD:-10.0}; FCLK=${FCLK:-100}
DFS=(WS IS OS); i=$SLURM_ARRAY_TASK_ID; DF=${DFS[$i]}; df=$(echo $DF | tr A-Z a-z)
SUF=""; [ "$ACC_BITS" = 32 ] || SUF=_acc$ACC_BITS
OUT=$REPO/runs/$RUN_DATE/fv_fpga_${SLURM_ARRAY_JOB_ID}/${df}_${PE}x${PE}$SUF
mkdir -p $OUT

if [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh
else source /usr/share/Modules/init/bash; fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"
conda activate $REPO/envs/framework
set +u; source /CMC/tools/xilinx/Vitis_2025.1/2025.1/Vivado/settings64.sh; set -u
export XILINX_LOCAL_USER_DATA=no

RTL="$P1/rtl/pe/pe_mul_exact.v $P1/rtl/pe/pe_ws_mfault.v $P1/rtl/pe/pe_is_mfault.v $P1/rtl/pe/pe_os_mfault.v \
$FV/rtl/fv_array.v $FV/rtl/fv_core.v $FV/rtl/fv_top.v"
{
  echo "run_date=$RUN_DATE job=${SLURM_ARRAY_JOB_ID}_$i node=$SLURMD_NODENAME df=$DF pe=$PE depth=$DEPTH len=$LEN acc_bits=$ACC_BITS"
  echo "period_ns=$PERIOD fclk_mhz=$FCLK part=xc7z020clg400-1 vivado=/CMC/tools/xilinx/Vitis_2025.1"
  echo "phase1_commit=$(git -C $REPO rev-parse HEAD) fv_dir=$FV_DIR"
  md5sum $RTL $FV/tb/tb_fv.v $FV/host/*.py $FV/tcl/*.tcl
} > $OUT/PROVENANCE.txt

W=${TMPDIR:-/tmp}/fv_${SLURM_ARRAY_JOB_ID}_$i; rm -rf $W; mkdir -p $W/rtl $W/ooc $W/xsim $W/bd

# 1. program, RTL reference
cd $FV/host
srun --ntasks=1 python make_check_program.py --df $DF --pe $PE --length $LEN --passes 20 --seed $((100+i)) --acc-bits $ACC_BITS --out $OUT \
  > $OUT/program.txt 2>&1 || { echo "program generation failed"; exit 1; }
cp $OUT/fv_prog.txt $W/rtl/ && cp $OUT/fv_prog.txt $W/xsim/
cd $W/rtl
iverilog -g2012 -o sim -s tb_fv -P tb_fv.DF=$i -P tb_fv.PE_ROWS=$PE -P tb_fv.PE_COLS=$PE -P tb_fv.DEPTH=$DEPTH -P tb_fv.ACC_BITS=$ACC_BITS \
  $RTL $FV/tb/tb_fv.v > $OUT/iverilog.txt 2>&1 || { echo "iverilog failed"; cat $OUT/iverilog.txt; exit 1; }
srun --ntasks=1 vvp sim +PROG=fv_prog.txt > $OUT/rtl_sim.txt 2>&1
cp fv_out.txt $OUT/rtl_out.txt

# 2. out-of-context place and route, post-route netlist simulation
cd $W/ooc
t0=$(date +%s)
srun --ntasks=1 vivado -mode batch -nojournal -log $OUT/ooc_vivado.log -source $FV/tcl/impl_ooc.tcl \
  -tclargs $OUT/ooc $i $PE $PE $DEPTH $PERIOD 8 $RTL > $OUT/ooc_stdout.txt 2>&1
echo "ooc exit=$? seconds=$(( $(date +%s) - t0 ))" >> $OUT/steps.txt
cd $W/xsim
GLBL=$XILINX_VIVADO/data/verilog/src/glbl.v
xvlog -d NETLIST $OUT/ooc/fv_top_funcsim.v $FV/tb/tb_fv.v $GLBL > $OUT/xvlog.txt 2>&1 \
 && xelab -debug off -L unisims_ver -L secureip tb_fv glbl -s fvsnap > $OUT/xelab.txt 2>&1 \
 && srun --ntasks=1 xsim fvsnap -R -testplusarg PROG=fv_prog.txt > $OUT/xsim.txt 2>&1
cp fv_out.txt $OUT/netlist_out.txt 2>/dev/null
if cmp -s $OUT/rtl_out.txt $OUT/netlist_out.txt && [ -s $OUT/rtl_out.txt ]; then
  echo "netlist_check=PASS words=$(wc -l < $OUT/rtl_out.txt)" >> $OUT/steps.txt
else
  echo "netlist_check=FAIL" >> $OUT/steps.txt
fi

# 3. PYNQ-Z2 bitstream
cd $W/bd
t0=$(date +%s)
srun --ntasks=1 vivado -mode batch -nojournal -log $OUT/bd_vivado.log -source $FV/tcl/build_pynq.tcl \
  -tclargs $OUT/pynq fv_${df}$SUF $i $PE $PE $DEPTH $FCLK 8 $RTL > $OUT/bd_stdout.txt 2>&1
echo "bd exit=$? seconds=$(( $(date +%s) - t0 ))" >> $OUT/steps.txt
ls -la $OUT/pynq >> $OUT/steps.txt 2>&1
cat $OUT/steps.txt
rm -rf $W
