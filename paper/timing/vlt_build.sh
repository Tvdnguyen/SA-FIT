#!/bin/bash
# Verilator build of tb_fv_mc.v for DF (0 WS, 1 IS, 2 OS), 8x8, 32-bit accumulator.
set -euo pipefail
DF=$1; OUT=$2; PEN=${3:-8}; ACC=${4:-32}
CODE=/speed-scratch/n_trinh2/mc_campaign/code_v4/fpga_validation
PE=/speed-scratch/n_trinh2/Framework_thesis/phase1_fault_library/rtl/pe
mkdir -p $OUT
cd $OUT
unset CXXFLAGS CPPFLAGS CFLAGS LDFLAGS DEBUG_CXXFLAGS DEBUG_CPPFLAGS DEBUG_CFLAGS
export CXX=/usr/bin/g++ CC=/usr/bin/gcc
verilator --binary --timing -j ${SLURM_CPUS_PER_TASK:-4} -Wno-fatal -Wno-lint -Wno-style --top-module tb_fv_mc \
  -GDF=$DF -GPE_ROWS=$PEN -GPE_COLS=$PEN -GDEPTH=512 -GACC_BITS=$ACC -O3 --x-assign fast --x-initial fast \
  -CFLAGS "-O3" -LDFLAGS "-O3" --Mdir obj -o Vtb --MAKEFLAGS CXX=/usr/bin/g++ --MAKEFLAGS LINK=/usr/bin/g++ --MAKEFLAGS AR=/usr/bin/ar --MAKEFLAGS OBJCACHE= \
  $PE/pe_mul_exact.v $PE/pe_ws_mfault.v $PE/pe_is_mfault.v $PE/pe_os_mfault.v \
  $CODE/rtl/fv_array.v $CODE/rtl/fv_core.v $CODE/mc/tb_fv_mc.v
ls -la $OUT/obj/Vtb
