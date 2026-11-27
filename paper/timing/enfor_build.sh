#!/bin/bash
# Rebuild the verilated 8x8 meshes from the C++ in the repository with this node's g++ and the repository's flags,
# so that no prebuilt object of the repository is linked.
set -euo pipefail
E=$1
INC=$E/rtl/lib/verilator-include/include
for cfg in CustomGemminiOSMediumSoCConfig CustomGemminiWSMediumSoCConfig; do
  cd $E/rtl/verilated/$cfg
  mkdir -p prebuilt_unused
  mv -f *.o *.a VMesh prebuilt_unused/ 2>/dev/null || true
  F="-O3 -fPIC -std=gnu++14 -I. -I$INC -I$INC/vltstd -DVM_COVERAGE=0 -DVM_SC=0 -DVM_TRACE=0 -DVM_TRACE_FST=0 -DVM_TRACE_VCD=0 -faligned-new -fcf-protection=none -Wno-bool-operation -Wno-sign-compare -Wno-uninitialized -Wno-unused-but-set-variable -Wno-unused-parameter -Wno-unused-variable -Wno-shadow"
  g++ $F -c VMesh__ALL.cpp -o VMesh__ALL.o
  ar rcs VMesh__ALL.a VMesh__ALL.o
  g++ $F -c $INC/verilated.cpp -o verilated.o
  ls -la VMesh__ALL.a verilated.o
done
