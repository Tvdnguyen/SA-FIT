#!/bin/bash
#SBATCH --job-name=accwprot
#SBATCH -p ps
#SBATCH --ntasks=1
# Protections of the guideline on the arrays whose accumulator holds the bound of the pass
# (19 bits under WS and IS): TMR of the five critical PEs of every network at W bits, and the
# comparators of the layer redundancy schedule (IS levels 1 and 2, WS level 1), implemented out
# of context like accwhw and schedhw, against the unprotected W-bit arrays of this run.
#   MODE=prep     the variant wrappers and hw_list.tsv
#   MODE=impl     --array=0-10, one variant per task
#   MODE=collect  results.jsonl
set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis
SRC=/speed-scratch/$USER/paper_build/sched
MODE=${MODE:?set MODE}
OUT=${OUT:?set OUT}
RTL=$REPO/fpga_hardening/rtl
MUL=$REPO/phase1_fault_library/rtl/pe/pe_mul_exact.v
mkdir -p $OUT/variants
echo "$(date +%FT%T) mode=$MODE task=${SLURM_ARRAY_TASK_ID:-0} job=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID} node=$SLURMD_NODENAME commit=$(git -C $REPO rev-parse HEAD)" >> $OUT/PROVENANCE.txt
N=8
ACC=19
case $MODE in
  prep)
    vw() {  # name module params ports(port:dir:width ...)
      local hw=$1 mod=$2 params=$3; shift 3
      { echo "\`timescale 1ns/1ps"; echo "\`default_nettype none"; echo "module hw_$hw ("
        local first=1 p
        for p in "$@"; do
          IFS=: read -r name dir width <<< "$p"
          [ $first = 1 ] || echo ","
          first=0
          if [ "$width" = 1 ]; then printf "    %s wire %s" "$dir" "$name"; else printf "    %s wire [%d:0] %s" "$dir" $((width-1)) "$name"; fi
        done
        echo; echo ");"
        echo "    $mod #($params) u ("
        first=1
        for p in "$@"; do
          IFS=: read -r name dir width <<< "$p"
          [ $first = 1 ] || echo ","
          first=0
          printf "        .%s(%s)" "$name" "$name"
        done
        echo; echo "    );"; echo "endmodule"; echo "\`default_nettype wire"; } > $OUT/variants/$hw.v
    }
    mask() {  # PE (r,c) -> bit r*N + c of PSET, as in synth_protect.sbatch
      local m=0 rc r c
      for rc in "$@"; do IFS=, read -r r c <<< "$rc"; m=$(( m | (1 << (r*N + c)) )); done
      printf "64'h%016x" $m
    }
    A=$((N*8)); I=$((N*N*8)); P=$((N*ACC))
    RC="rc_load:input:1 rc_min:input:$ACC rc_max:input:$ACC err:output:1"
    PIS="clk:input:1 rst:input:1 in_load:input:1 in_bus:input:$I w_bus:input:$A psum_bus:output:$P"
    PWS="clk:input:1 rst:input:1 w_load:input:1 w_bus:input:$I a_bus:input:$A psum_bus:output:$P"
    BASE=".PE_ROWS($N), .PE_COLS($N), .ACC_BITS($ACC)"
    {
      vw IS8_acc19 sa_is_p "$BASE, .KIND(0)" $PIS $RC; printf "IS8_acc19\tis\n"
      vw WS8_acc19 sa_ws_p "$BASE, .KIND(0)" $PWS $RC; printf "WS8_acc19\tws\n"
      vw IS8_acc19_sched12 sa_is_sched "$BASE, .RUNG1(1), .RUNG2(1)" $PIS \
        dup:input:1 chk_en:input:1 ref_bus:input:$P cmp_en:input:$N err_clr:input:1 err:output:1
      printf "IS8_acc19_sched12\tis\n"
      vw WS8_acc19_sched1 sa_ws_sched "$BASE" $PWS \
        ref_bus:input:$P cmp_en:input:$N err_clr:input:1 err:output:1
      printf "WS8_acc19_sched1\tws\n"
      # critical sets of K = 5 PEs at W bits (tab_pe_sel, selected dataflow of each network)
      for spec in "lenet5 WS 3,0 7,5 2,5 1,0 1,1" \
                  "cifar_colt IS 0,1 0,2 0,0 0,4 0,7" \
                  "resnet8 IS 0,7 1,0 2,5 3,4 6,1" \
                  "alexnet WS 2,6 0,2 3,2 0,7 0,3" \
                  "vgg16 IS 3,4 5,4 5,2 1,7 5,0" \
                  "traffic_sign_net IS 0,0 0,3 0,7 0,2 0,4" \
                  "kws_cnn WS 4,1 3,2 4,4 2,2 1,4"; do
        set -- $spec; net=$1; df=$2; shift 2; m=$(mask "$@")
        hw=${net}_${df}_acc19_tmr_top5
        if [ $df = IS ]; then vw $hw sa_is_p "$BASE, .KIND(1), .PSET($m)" $PIS $RC; printf "%s\tis\n" $hw
        else vw $hw sa_ws_p "$BASE, .KIND(1), .PSET($m)" $PWS $RC; printf "%s\tws\n" $hw; fi
      done
    } > $OUT/hw_list.tsv
    cat $OUT/hw_list.tsv
    grep -h "PSET\|sched #" $OUT/variants/*.v ;;
  impl)
    line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $OUT/hw_list.tsv)
    read -r hw dfl <<< "$line"
    case $dfl in
      is) extra=$RTL/sa_is_sched.v ;;
      *)  extra=$SRC/sa_${dfl}_sched.v ;;
    esac
    set +u; source /CMC/tools/xilinx/Vitis_2025.1/2025.1/Vivado/settings64.sh; set -u
    export XILINX_LOCAL_USER_DATA=no
    o=$OUT/$hw; mkdir -p $o
    w=${TMPDIR:-/tmp}/viv_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $w; cd $w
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
esac
