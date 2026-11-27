#!/bin/bash
# SFI on the selected configurations of KWS (WS, 19 bits) and COLT (IS, 19 bits), after a
# fault-free check of each bitstream on the package images.
cd /home/xilinx/fv_replay
for f in /etc/profile.d/xrt_setup.sh /etc/profile.d/boardname.sh /etc/profile.d/pynq_venv.sh; do source $f; done
echo "$(date -Is) queue6 (SFI, selected configurations KWS WS19, COLT IS19) starts" >> out/progress.txt
md5sum fv_sfi.py fv_pack.py fv_replay.py fv_ws_acc19.bit fv_is_acc19.bit pkg/board_kws_cnn.npz pkg/board_cifar_colt.npz >> out/PROVENANCE.txt
for job in "kws_cnn WS 19 20" "cifar_colt IS 19 3"; do
  set -- $job; n=$1; d=$2; w=$3; k=$4; df=$(echo $d | tr A-Z a-z)
  b=fv_${df}_acc$w.bit
  python fv_replay.py --bit $b --pkg pkg/board_$n.npz --df $d --acc-bits $w --mode clean --images $k --out out/clean_${n}_${d}_acc$w.json > out/clean_${n}_${d}_acc$w.log 2>&1; rc=$?
  echo "$(date -Is) clean $n $d acc$w exit=$rc" >> out/progress.txt
  o=out/sfi_${n}_${d}_acc${w}_all
  echo "$(date -Is) sfi $n $d acc$w pool all" >> out/progress.txt
  python fv_sfi.py --bit $b --pkg pkg/board_$n.npz --df $d --acc-bits $w --n 16519 --image-pool all --resume --out $o.json > $o.log 2>&1; rc=$?
  echo "$(date -Is) done sfi $n $d acc$w pool all exit=$rc" >> out/progress.txt
done
echo "end queue6 $(date -Is)" >> out/progress.txt
