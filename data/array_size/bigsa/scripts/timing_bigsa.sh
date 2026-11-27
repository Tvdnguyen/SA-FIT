#!/bin/bash
# Framework timing at 16x16 / 32x32, mirroring SEULine scratch/timing_campaign.sh (speed1, one core per task, sl47 +
# repo_dev29): Stage 1 library build (gate8 T-maps -> analytical -> schema 4 -> routing) and Stage 2 (time8: acepop
# run8 + gate8 on the INT8 judge, N_T 400 per layer, projected to n 16,500 / 2,000), then stagetiming + papertiming.
# Only PE (and GATE8_PE, the routing grid and the production T_maps of time8) change. No poolcount (array-independent).
# Login node: file writes + sbatch only. GRIDS="16 32", TH = throttle per array.
set -u
SL=/speed-scratch/n_trinh2/SEULine; S=$SL/scratch/sl47.sbatch; REPO=$SL/repo_dev29
BS=/speed-scratch/n_trinh2/paper_build/bigsa; TK=$BS/tasks
RD=${RD:-$(date +%F)}; RR=$SL/runs/$RD
EXC="antenna1,speed-43,magic,magic-node-[01-10]"; TH=${TH:-3}; C1="--constraint=speed1 -c 1 --exclude=$EXC"
PR="POOL_RAILS=$SL/runs/2026-10-17/poolrail_1474308/poolrail_resnet8.json,AVGPOOL_RAIL=input,AVGPOOL_RANGE=24.77621841430664"
LOG=$BS/campaign_ids.txt
cd $SL
tmaps() { # model G -> production T_map root at that grid
  local R21=$SL/runs/2026-10-21 R28=$SL/runs/2026-10-28
  case "$1 $2" in
    lenet5\ 16|kws_cnn\ 16|cifar_colt\ 16) echo $R21/gate8_1492280/tmaps ;;
    lenet5\ 32|kws_cnn\ 32|cifar_colt\ 32) echo $R21/gate8_1492287/tmaps ;;
    traffic_sign_net\ 16) echo $R28/gate8_1532010/tmaps ;; alexnet\ 16) echo $R28/gate8_1532026/tmaps ;;
    resnet8\ 16) echo $R28/gate8_1532030/tmaps ;; vgg16\ 16) echo $R28/gate8_1532058/tmaps ;;
    traffic_sign_net\ 32) echo $R28/gate8_1532063/tmaps ;; alexnet\ 32) echo $R28/gate8_1532091/tmaps ;;
    resnet8\ 32) echo $R28/gate8_1532095/tmaps ;; vgg16\ 32) echo $R28/gate8_1532099/tmaps ;;
  esac
}
for G in ${GRIDS:-16 32}; do
  ST_IDS=""; T8_IDS=""; T8_ROOTS=""; fst=$TK/tm${G}_stagetiming.txt; : > $fst
  net() { # tag model n_layers mem bigmem extra
    local tag=$1 m=$2 L=$3 mem=$4 big=$5 ex=${6:-}
    local fg=$TK/tm${G}_${tag}_g8.txt fa=$TK/tm${G}_${tag}_an.txt fr=$TK/tm${G}_${tag}_r5.txt
    : > $fg; : > $fa; : > $fr
    local ls=$(seq -s, 0 $((L - 1))); ls=${ls%,}
    for df in IS OS WS; do
      echo "$m $df $ls" >> $fg
      for ((l=0; l<L; l++)); do echo "$m $df $l" >> $fa; echo "$m $df $l $G" >> $fr; done
    done
    local X="ALL,RUN_DATE=$RD,REPO_DIR=$REPO,PE=$G"
    local sh=""; [ $m = vgg16 ] && sh=",SHARDS=8"
    local Gj=$(sbatch --parsable -J bigsa-tm$G-g8-$tag --array=0-2%$TH $C1 --mem=$mem -t 3-00:00:00 \
      --export=$X,MODE=gate8,GATE8_PE=$G,TASKS=$fg $S)
    local A=$(sbatch --parsable -J bigsa-tm$G-an-$tag --array=0-$((3 * L - 1))%$TH $C1 --mem=$big -t 2-00:00:00 -d afterok:$Gj \
      --export=$X,MODE=analytical,TMAPS=$RR/gate8_$Gj/tmaps$sh,TASKS=$fa $S)
    local B=$(sbatch --parsable -J bigsa-tm$G-l4-$tag --array=0-$((3 * L - 1))%$TH $C1 --mem=$big -t 1-00:00:00 -d afterok:$A \
      --export=$X,MODE=lib4,TMAPS=$RR/gate8_$Gj/tmaps,P1LIB=$RR/analytical_$A,TASKS=$fa $S)
    local R=$(sbatch --parsable -J bigsa-tm$G-r5-$tag --array=0-$((3 * L - 1))%$TH $C1 --mem=$big -t 1-00:00:00 -d afterok:$B \
      --export=$X,MODE=routing,TMAPS=$RR/gate8_$Gj/tmaps,LIB=$RR/lib4_$B/library_v4,TASKS=$fr $S)
    echo "$m gate8=$Gj:$fg analytical=$A:$fa lib4=$B:$fa routing=$R:$fr" >> $fst
    ST_IDS="$ST_IDS:$R"
    local tm=$(tmaps $m $G)
    local dep=$(echo $tm | grep -o "gate8_15320[0-9][0-9]" | cut -d_ -f2)
    local T=$(sbatch --parsable -J bigsa-tm$G-t8-$tag --array=0-$((3 * L - 1))%$TH $C1 --mem=$mem -t 1-00:00:00 ${dep:+-d afterok:$dep} \
      --export=$X,MODE=time8,N_T=400,TMAPS=$tm${ex:+,$ex},TASKS=$fa $S)
    T8_IDS="$T8_IDS:$T"; T8_ROOTS="$T8_ROOTS${T8_ROOTS:+,}$RR/time8_$T"
    echo "timing PE$G $tag: gate8 $Gj analytical $A lib4 $B routing $R time8 $T (tmaps $tm)" | tee -a $LOG
  }
  net lenet5 lenet5 5 16G 32G
  net colt cifar_colt 5 16G 32G
  net tsn traffic_sign_net 5 16G 32G
  net kws kws_cnn 5 16G 32G
  net resnet8 resnet8 10 16G 32G "$PR"
  net alexnet alexnet 6 24G 64G
  net vgg16 vgg16 16 32G 128G
  ST=$(sbatch --parsable -J bigsa-tm$G-stagetiming --array=0-6 -c 1 --mem=4G -t 0:30:00 --exclude=$EXC -d afterany$ST_IDS \
    --export=ALL,RUN_DATE=$RD,REPO_DIR=$REPO,MODE=stagetiming,TASKS=$fst $S)
  files=""; for m in lenet5 cifar_colt traffic_sign_net kws_cnn resnet8 alexnet vgg16; do
    files="$files${files:+,}$RR/stagetiming_$ST/stage1_$m.json"; done
  printf "%s\n%s\n" "$files" "$T8_ROOTS" > $TK/tm${G}_paper.txt
  PT=$(sbatch --parsable -J bigsa-tm$G-paper -c 1 --mem=4G -t 0:30:00 --exclude=$EXC -d afterok:$ST$T8_IDS \
    --export=ALL,RUN_DATE=$RD,REPO_DIR=$REPO,MODE=papertiming,TASKS=$TK/tm${G}_paper.txt $S)
  echo "timing PE$G: stagetiming $ST papertiming $PT -> $RR/papertiming_$PT/paper_timing.csv" | tee -a $LOG
done
