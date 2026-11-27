#!/bin/bash
# Shards of a Monte Carlo campaign on the lab host, P at a time (never /tmp; one work dir per shard).
#   bash run_shards_lab.sh <shards file> <P> <outroot> [first line] [last line]
# Fields per line as in mc_shards.sbatch; pkg paths are rewritten to $HOME/mc_runs/pkg/<file>.
set -uo pipefail
LIST=$1; P=$2; OUTROOT=$3; FIRST=${4:-1}; LAST=${5:-999999}
BASE=$HOME/mc_runs
export CODE=$BASE/code_v1 OUTROOT BASE
export PATH=$BASE/env/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $OUTROOT
run_one() {
  read -r net df w mode n nt t seed pkg extra <<< "$1"
  pkg=$BASE/pkg/$(basename $(dirname $pkg))_$(basename $pkg)
  tag=${net}_${df}_acc${w}_${mode}_s${seed}_t$(printf %04d $t)
  out=$OUTROOT/$net; mkdir -p $out
  [ -f $out/$tag.npz ] && return 0
  W=$BASE/work/$tag
  ( cd $CODE/fpga_validation/mc && python fv_mc.py --pkg $pkg --df $df --acc-bits $w --mode $mode --n $n \
      --ntasks $nt --task $t --seed $seed --work $W --out $out/$tag.npz $extra ) > $out/$tag.log 2>&1
  rm -rf $W
}
export -f run_one
sed -n "${FIRST},${LAST}p" $LIST | xargs -P $P -I{} bash -c 'run_one "{}"'
echo XONG_MARKER
