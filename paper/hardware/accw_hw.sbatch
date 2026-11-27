#!/bin/bash
#SBATCH --job-name=accwhw
#SBATCH -p ps
#SBATCH --ntasks=1
# Arrays whose accumulator holds the bound of the pass instead of 32 bits (19 bits under WS and IS,
# 8 products; 22 bits under OS, a K tile of 64), implemented out of context as the unprotected arrays
# of sched_hw.sbatch, against which they are compared.
#   MODE=prep     the variant wrappers; MODE=impl --array=0-2; MODE=collect
set -uo pipefail
REPO=/speed-scratch/$USER/Framework_thesis
MODE=${MODE:?set MODE}
OUT=${OUT:?set OUT}
RTL=$REPO/fpga_hardening/rtl
MUL=$REPO/phase1_fault_library/rtl/pe/pe_mul_exact.v
mkdir -p $OUT/variants
echo "$(date +%FT%T) mode=$MODE task=${SLURM_ARRAY_TASK_ID:-0} job=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID} node=$SLURMD_NODENAME commit=$(git -C $REPO rev-parse HEAD)" >> $OUT/PROVENANCE.txt
N=8
case $MODE in
  prep)
    vw() {  # name module accbits ports(port:dir:width ...)
      local hw=$1 mod=$2 acc=$3; shift 3
      { echo "\`timescale 1ns/1ps"; echo "\`default_nettype none"; echo "module hw_$hw ("
        local first=1 p
        for p in "$@"; do
          IFS=: read -r name dir width <<< "$p"
          [ $first = 1 ] || echo ","
          first=0
          if [ "$width" = 1 ]; then printf "    %s wire %s" "$dir" "$name"; else printf "    %s wire [%d:0] %s" "$dir" $((width-1)) "$name"; fi
        done
        echo; echo ");"
        echo "    $mod #(.PE_ROWS($N), .PE_COLS($N), .ACC_BITS($acc), .KIND(0)) u ("
        first=1
        for p in "$@"; do
          IFS=: read -r name dir width <<< "$p"
          [ $first = 1 ] || echo ","
          first=0
          printf "        .%s(%s)" "$name" "$name"
        done
        echo; echo "    );"; echo "endmodule"; echo "\`default_nettype wire"; } > $OUT/variants/$hw.v
    }
    A=$((N*8)); I=$((N*N*8))
    for spec in "IS8_acc19 is 19" "WS8_acc19 ws 19" "OS8_acc22 os 22"; do
      read -r hw dfl acc <<< "$spec"
      RC="rc_load:input:1 rc_min:input:$acc rc_max:input:$acc err:output:1"
      case $dfl in
        is) vw $hw sa_is_p $acc clk:input:1 rst:input:1 in_load:input:1 in_bus:input:$I w_bus:input:$A psum_bus:output:$((N*acc)) $RC ;;
        ws) vw $hw sa_ws_p $acc clk:input:1 rst:input:1 w_load:input:1 w_bus:input:$I a_bus:input:$A psum_bus:output:$((N*acc)) $RC ;;
        os) vw $hw sa_os_p $acc clk:input:1 rst:input:1 clear:input:1 a_bus:input:$A b_bus:input:$A psum_bus:output:$((N*N*acc)) $RC ;;
      esac
      printf "%s\t%s\n" $hw $dfl
    done > $OUT/hw_list.tsv
    cat $OUT/hw_list.tsv ;;
  impl)
    line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $OUT/hw_list.tsv)
    read -r hw dfl <<< "$line"
    set +u; source /CMC/tools/xilinx/Vitis_2025.1/2025.1/Vivado/settings64.sh; set -u
    export XILINX_LOCAL_USER_DATA=no
    o=$OUT/$hw; mkdir -p $o
    w=${TMPDIR:-/tmp}/viv_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p $w; cd $w
    srun --ntasks=1 vivado -mode batch -nojournal -log $o/vivado.log \
      -source $REPO/fpga_hardening/tcl/impl_variant.tcl \
      -tclargs $hw hw_$hw $o xc7a200tsbg484-1 10.0 2 \
      $MUL $RTL/hreg.v $RTL/dreg.v $RTL/pe_${dfl}_p.v $RTL/sa_${dfl}_p.v $OUT/variants/$hw.v \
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
