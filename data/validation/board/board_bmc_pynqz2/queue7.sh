#!/bin/bash
# Board validation of the FIT that the protections remove (fv_bmc.py), after queue6.
#   group  unprotected design, samples only in the protected group (sizes from the framework's removed F)
#   sched  protected layers executed with redundancy on the array (host levels 1 and 2)
#   tmr    TMR bitstream of the five critical PEs, samples in their flip-flops, copy drawn
#   pair   every failing upset of the uniform and group campaigns in the group, run on the protected design
cd /home/xilinx/fv_replay
for f in /etc/profile.d/xrt_setup.sh /etc/profile.d/boardname.sh /etc/profile.d/pynq_venv.sh; do source $f; done
while pgrep -f "queue6.sh" > /dev/null; do sleep 60; done
echo "$(date -Is) queue7 (protections: group, sched, tmr, pair) starts" >> out/progress.txt
md5sum fv_bmc.py fv_mc.py fv_sfi.py fv_pack.py fv_replay.py fv_gemm.py board_chain.py *.bit pkg/*.npz >> out/PROVENANCE.txt
mkdir -p out/bmc
run() {  # tag, then fv_bmc.py arguments
  local tag=$1; shift
  echo "$(date -Is) bmc $tag" >> out/progress.txt
  python fv_bmc.py "$@" --resume --out out/bmc/$tag.json < /dev/null > out/bmc/$tag.log 2>&1
  echo "$(date -Is) done bmc $tag exit=$?" >> out/progress.txt
}
clean_tmr() {  # net df bit
  python fv_replay.py --bit $3 --pkg pkg/board_$1.npz --df $2 --acc-bits 19 --mode clean --images $4 \
    --out out/bmc/clean_${3%.bit}.json < /dev/null > out/bmc/clean_${3%.bit}.log 2>&1
  echo "$(date -Is) clean ${3%.bit} exit=$?" >> out/progress.txt
}
U=out
#                net             df  sched10           sched25              hset                               n10   n25   ntmr  nprot imgs
while read -r net df s10 s25 hs n10 n25 nt np k; do
  d=$(echo $df | tr A-Z a-z); b=fv_${d}_acc19.bit; tb=fv_${d}_acc19_tmr_$net.bit
  P="--pkg pkg/board_$net.npz --df $df --acc-bits 19"
  [ $n10 -gt 0 ] && run ${net}_sched10_group --bit $b $P --mode group --schedule $s10 --n $n10 --seed 101
  [ $n25 -gt 0 ] && run ${net}_sched25_group --bit $b $P --mode group --schedule $s25 --n $n25 --seed 102
  [ $nt -gt 0 ]  && run ${net}_tmr5_group    --bit $b $P --mode group --hset "$hs" --n $nt --seed 103
  run ${net}_sched10_prot --bit $b $P --mode sched --schedule $s10 --n $np --seed 111
  run ${net}_sched25_prot --bit $b $P --mode sched --schedule $s25 --n $np --seed 112
  R=$U/sfi_${net}_${df}_acc19_all.json
  g10=$R; [ -f out/bmc/${net}_sched10_group.json ] && g10=$R,out/bmc/${net}_sched10_group.json
  g25=$R; [ -f out/bmc/${net}_sched25_group.json ] && g25=$R,out/bmc/${net}_sched25_group.json
  gt=$R;  [ -f out/bmc/${net}_tmr5_group.json ]    && gt=$R,out/bmc/${net}_tmr5_group.json
  run ${net}_sched10_pair --bit $b $P --mode pair --schedule $s10 --rows $g10
  run ${net}_sched25_pair --bit $b $P --mode pair --schedule $s25 --rows $g25
  until [ -f $tb ] && [ -f ${tb%.bit}.hwh ]; do sleep 60; done
  clean_tmr $net $df $tb $k
  run ${net}_tmr5_prot --bit $tb $P --mode tmr --hset "$hs" --n $np --seed 113
  run ${net}_tmr5_pair --bit $tb $P --mode pair --hset "$hs" --rows $gt
done <<'L'
lenet5 WS 4:1 1:1,4:1 3,0;7,5;2,5;1,0;1,1 12000 20000 20000 2000 20
traffic_sign_net IS 3:2,4:2 0:1,3:2,4:2 0,0;0,3;0,7;0,2;0,4 8000 6000 6000 2000 10
kws_cnn WS 3:1,4:1 2:1,3:1,4:1 4,1;3,2;4,4;2,2;1,4 12000 8000 4000 2000 20
cifar_colt IS 0:1,3:2,4:2 0:1,2:1,3:2,4:2 0,1;0,2;0,0;0,4;0,7 0 0 1500 1000 3
L
echo "end queue7 $(date -Is)" >> out/progress.txt
