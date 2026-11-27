#!/bin/bash
#SBATCH --job-name=schedhw
#SBATCH -p ps
#SBATCH --ntasks=1
#SBATCH --output=/speed-scratch/n_trinh2/paper_build/sched/%x-%A_%a.out
# Cost of the layer redundancy schedule on the WS, IS and OS arrays, with the
# unprotected arrays of the same run, implemented out of context as every
# variant of synth_protect.sbatch.
#   MODE=prep     testbenches tb_sched (IS), tb_sched_os, tb_sched_ws on 4x4 and 8x8,
#                 then the variant wrappers; one task, no Vivado
#   MODE=impl     --array=0-7, one variant per task
#   MODE=collect  one task: the result.json of every variant in one table
# SRC holds the schedule RTL and testbenches that are not in the repository copy.
set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis
SRC=${SRC:-/speed-scratch/$USER/paper_build/sched}
MODE=${MODE:?set MODE}
OUT=${OUT:?set OUT}
RTL=$REPO/fpga_hardening/rtl
MUL=$REPO/phase1_fault_library/rtl/pe/pe_mul_exact.v
mkdir -p $OUT/variants
echo "$(date +%FT%T) mode=$MODE task=${SLURM_ARRAY_TASK_ID:-0} job=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID} node=$SLURMD_NODENAME commit=$(git -C $REPO rev-parse HEAD) src_md5=$(cat $SRC/*.v | md5sum | cut -c1-12)" >> $OUT/PROVENANCE.txt
N=8

case $MODE in
  prep)
    source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
    eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $REPO/envs/framework
    w=${TMPDIR:-/tmp}/schedtb_$SLURM_JOB_ID; mkdir -p $w
    : > $OUT/unit_test.log
    for n in 4 8; do
      srun --ntasks=1 iverilog -g2005 -D ROWS=$n -D COLS=$n -o $w/is_$n.vvp $REPO/fpga_hardening/tb/tb_sched.v \
        $MUL $RTL/hreg.v $RTL/dreg.v $RTL/pe_is_p.v $RTL/sa_is_p.v $RTL/sa_is_sched.v >> $OUT/unit_test.log 2>&1 &&
      srun --ntasks=1 vvp -n $w/is_$n.vvp >> $OUT/unit_test.log 2>&1
      srun --ntasks=1 iverilog -g2005 -D ROWS=$n -D COLS=$n -o $w/os_$n.vvp $SRC/tb_sched_os.v \
        $MUL $RTL/hreg.v $RTL/dreg.v $RTL/pe_os_p.v $RTL/sa_os_p.v $SRC/sa_os_sched.v >> $OUT/unit_test.log 2>&1 &&
      srun --ntasks=1 vvp -n $w/os_$n.vvp >> $OUT/unit_test.log 2>&1
      srun --ntasks=1 iverilog -g2005 -D ROWS=$n -D COLS=$n -o $w/ws_$n.vvp $SRC/tb_sched_ws.v \
        $MUL $RTL/hreg.v $RTL/dreg.v $RTL/pe_ws_p.v $RTL/sa_ws_p.v $SRC/sa_ws_sched.v >> $OUT/unit_test.log 2>&1 &&
      srun --ntasks=1 vvp -n $w/ws_$n.vvp >> $OUT/unit_test.log 2>&1
    done
    cat $OUT/unit_test.log
    rm -rf $w
    [ "$(grep -c SCHED_PASS $OUT/unit_test.log)" = 6 ] || { echo "schedule testbenches failed"; exit 1; }
    A=$((N*8)); P=$((N*32)); Q=$((N*N*32)); I=$((N*N*8))
    vw() {  # name module params ports(port:dir:width ...) conns
      local hw=$1 mod=$2 par=$3; shift 3
      { echo "\`timescale 1ns/1ps"; echo "\`default_nettype none"; echo "module hw_$hw ("
        local first=1 p
        for p in "$@"; do
          IFS=: read -r name dir width <<< "$p"
          [ $first = 1 ] || echo ","
          first=0
          if [ "$width" = 1 ]; then printf "    %s wire %s" "$dir" "$name"; else printf "    %s wire [%d:0] %s" "$dir" $((width-1)) "$name"; fi
        done
        echo; echo ");"
        echo "    $mod #(.PE_ROWS($N), .PE_COLS($N)$par) u ("
        first=1
        for p in "$@"; do
          IFS=: read -r name dir width <<< "$p"
          [ $first = 1 ] || echo ","
          first=0
          printf "        .%s(%s)" "$name" "$name"
        done
        echo; echo "    );"; echo "endmodule"; echo "\`default_nettype wire"; } > $OUT/variants/$hw.v
    }
    PLAINRC="rc_load:input:1 rc_min:input:32 rc_max:input:32 err:output:1"
    vw IS8_base sa_is_p ", .KIND(0)" clk:input:1 rst:input:1 in_load:input:1 in_bus:input:$I w_bus:input:$A psum_bus:output:$P $PLAINRC
    vw OS8_base sa_os_p ", .KIND(0)" clk:input:1 rst:input:1 clear:input:1 a_bus:input:$A b_bus:input:$A psum_bus:output:$Q $PLAINRC
    vw WS8_base sa_ws_p ", .KIND(0)" clk:input:1 rst:input:1 w_load:input:1 w_bus:input:$I a_bus:input:$A psum_bus:output:$P $PLAINRC
    SCHI="clk:input:1 rst:input:1 in_load:input:1 in_bus:input:$I w_bus:input:$A psum_bus:output:$P dup:input:1 chk_en:input:1 ref_bus:input:$P cmp_en:input:$N err_clr:input:1 err:output:1"
    SCHO="clk:input:1 rst:input:1 clear:input:1 a_bus:input:$A b_bus:input:$A psum_bus:output:$Q dup:input:1 chk_en:input:1 ref_bus:input:$Q cmp_en:input:$N err_clr:input:1 err:output:1"
    vw IS8_sched12 sa_is_sched ", .RUNG1(1), .RUNG2(1)" $SCHI
    vw OS8_sched1  sa_os_sched ", .RUNG1(1), .RUNG2(0)" $SCHO
    vw OS8_sched2  sa_os_sched ", .RUNG1(0), .RUNG2(1)" $SCHO
    vw OS8_sched12 sa_os_sched ", .RUNG1(1), .RUNG2(1)" $SCHO
    vw WS8_sched1  sa_ws_sched "" clk:input:1 rst:input:1 w_load:input:1 w_bus:input:$I a_bus:input:$A psum_bus:output:$P ref_bus:input:$P cmp_en:input:$N err_clr:input:1 err:output:1
    printf "IS8_base\tis\nOS8_base\tos\nWS8_base\tws\nIS8_sched12\tis\nOS8_sched1\tos\nOS8_sched2\tos\nOS8_sched12\tos\nWS8_sched1\tws\n" > $OUT/hw_list.tsv
    cat $OUT/hw_list.tsv ;;
  impl)
    line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $OUT/hw_list.tsv)
    [ -n "$line" ] || { echo "no variant at index $SLURM_ARRAY_TASK_ID"; exit 0; }
    read -r hw dfl <<< "$line"
    set +u; source /CMC/tools/xilinx/Vitis_2025.1/2025.1/Vivado/settings64.sh; set -u
    export XILINX_LOCAL_USER_DATA=no
    o=$OUT/$hw; mkdir -p $o
    w=${TMPDIR:-/tmp}/viv_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $w; cd $w
    extra=""
    case $dfl in
      is) extra=$RTL/sa_is_sched.v ;;
      *)  extra=$SRC/sa_${dfl}_sched.v ;;
    esac
    srun --ntasks=1 vivado -mode batch -nojournal -log $o/vivado.log \
      -source $REPO/fpga_hardening/tcl/impl_variant.tcl \
      -tclargs $hw hw_$hw $o xc7a200tsbg484-1 10.0 2 \
      $MUL $RTL/hreg.v $RTL/dreg.v $RTL/pe_${dfl}_p.v $RTL/sa_${dfl}_p.v $extra $OUT/variants/$hw.v \
      > $o/stdout.txt 2>&1
    rc=$?
    cd /; rm -rf $w
    rm -f $o/routed.dcp $o/funcsim.v
    [ -f $o/result.json ] && cat $o/result.json
    exit $rc ;;
  collect)
    for d in $OUT/*/result.json; do cat $d; echo; done > $OUT/results.jsonl
    cat $OUT/results.jsonl ;;
  *) echo "unknown MODE $MODE"; exit 2 ;;
esac
