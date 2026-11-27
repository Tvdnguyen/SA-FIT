#!/bin/bash
# Larger arrays (16x16, 32x32) for resnet8, alexnet, vgg16, traffic_sign_net. Mirrors exactly:
#   f4_chain.sh       gate8 (RTL T_maps + bit-exact check, GATE8_PE=G, one task per (net, df, layer))
#   fix_campaign2.sh  acepop run8 (n 16,500 per layer, 8 blocks, seed 20261022; VGG 4,000 @20261022 + 12,500 @20261023)
#                     + acepop gate8 (n 2,000, seed 20261022) -> acefit (POP_DIR acepop8, GATE_DIR acegate8, + schedule)
# Same sbatch (SEULine scratch/sl46.sbatch) and worktree (repo_dev28, commit b2f5dc8) as fix_campaign2.sh.
# Login node: file writes + sbatch only.
set -u
SL=/speed-scratch/n_trinh2/SEULine; S=$SL/scratch/sl46.sbatch; REPO=$SL/repo_dev28
BS=/speed-scratch/n_trinh2/paper_build/bigsa; TK=$BS/tasks
RD=${RD:-$(date +%F)}
EXC="antenna1,speed-43,magic,magic-node-[01-10]"
TG=${TG:-12}; TR=${TR:-8}; TS=${TS:-4}
PR="POOL_RAILS=$SL/runs/2026-10-17/poolrail_1474308/poolrail_resnet8.json,AVGPOOL_RAIL=input,AVGPOOL_RANGE=24.77621841430664"
LOG=$BS/campaign_ids.txt
cd $SL
arr() { # tag mode model n_layers blocks n seed mem pe tmaps dep extra -> job id
  local tag=$1 mode=$2 m=$3 L=$4 nb=$5 n=$6 seed=$7 mem=$8 pe=$9 tm=${10} dep=${11} ex=${12:-} th=$TR
  [ $mode = gate8 ] && th=$TS
  local f=$TK/bs_${tag}_${mode}.txt
  : > $f
  for df in IS OS WS; do for ((l=0; l<L; l++)); do for ((b=0; b<nb; b++)); do echo "$m $df $l $b $nb" >> $f; done; done; done
  sbatch --parsable -J bigsa-$tag-$mode -d afterok:$dep --array=0-$(( $(wc -l < $f) - 1 ))%$th -c 1 --mem=$mem -t 1-00:00:00 \
    --exclude=$EXC --export=ALL,RUN_DATE=$RD,REPO_DIR=$REPO,MODE=acepop,AP_MODE=$mode,N_RC=$n,SEED=$seed,PE=$pe,TMAPS=$tm${ex:+,$ex},TASKS=$f $S
}
net() { # tag model n_layers pe gate8_mem acepop_mem extra
  local tag=$1 m=$2 L=$3 pe=$4 gmem=$5 mem=$6 ex=${7:-}
  local fg=$TK/bs_${tag}_tmap.txt
  : > $fg
  for df in IS OS WS; do for ((l=0; l<L; l++)); do echo "$m $df $l" >> $fg; done; done
  local T8=$(sbatch --parsable -J bigsa-$tag-tmap --array=0-$(( $(wc -l < $fg) - 1 ))%$TG -c 1 --mem=$gmem -t 1-00:00:00 \
    --exclude=$EXC --export=ALL,RUN_DATE=$RD,REPO_DIR=$REPO,PE=$pe,MODE=gate8,GATE8_PE=$pe,TASKS=$fg $S)
  local tm=$SL/runs/$RD/gate8_$T8/tmaps
  local A R2=""
  if [ $m = vgg16 ]; then
    A=$(arr ${tag}a run8 $m $L 8 4000 20261022 $mem $pe $tm $T8 "$ex")
    R2=$(arr ${tag}b run8 $m $L 25 12500 20261023 $mem $pe $tm $T8 "$ex")
  else
    A=$(arr $tag run8 $m $L 8 16500 20261022 $mem $pe $tm $T8 "$ex")
  fi
  local G=$(arr $tag gate8 $m $L 1 2000 20261022 $mem $pe $tm $T8 "$ex")
  local roots=$SL/runs/$RD/acepop_$A${R2:+,$SL/runs/$RD/acepop_$R2},$SL/runs/$RD/acepop_$G
  echo "$m $pe $roots $tm" > $TK/bs_${tag}_fit.txt
  local F=$(sbatch --parsable -J bigsa-$tag-fit -d afterok:$A${R2:+:$R2}:$G -c 1 --mem=16G -t 2:00:00 --exclude=$EXC \
    --export=ALL,RUN_DATE=$RD,REPO_DIR=$REPO,MODE=acefit,POP_DIR=acepop8,GATE_DIR=acegate8,TASKS=$TK/bs_${tag}_fit.txt $S)
  echo "$tag model=$m pe=$pe tmap(gate8) $T8 run8 $A${R2:+ + $R2} gate8 $G acefit $F" | tee -a $LOG
}
echo "# submitted $(date -Is) RD=$RD repo=$REPO sbatch=$S" >> $LOG
for G in ${GRIDS:-16 32}; do
  net tsn_pe$G traffic_sign_net 5 $G 16G 16G
  net alexnet_pe$G alexnet 6 $G 16G 24G
  net resnet8_pe$G resnet8 10 $G 16G 16G "$PR"
  net vgg16_pe$G vgg16 16 $G 32G 48G
done
