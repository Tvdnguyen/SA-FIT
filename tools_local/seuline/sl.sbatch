#!/bin/bash
#SBATCH --job-name=sl-job
#SBATCH --output=/speed-scratch/n_trinh2/SEULine/slurm/%x-%A_%a.out
#SBATCH --error=/speed-scratch/n_trinh2/SEULine/slurm/%x-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -p ps
#SBATCH --exclude=antenna1
# Jobs of the framework on a Slurm cluster. MODE selects the step; resources are given at submission.
#   MODE=train | importvgg | kwsdata  train or import a network; keyword-spotting features
#   MODE=calib       INT8 calibration of model M
#   MODE=twingap     the INT8 chain against the float network
#   MODE=poolrail    input range of every average pooling of model M over its calibration images
#   MODE=gate8       Stage 1: fault-free RTL simulation of every layer, T_maps (Gate 8)
#   MODE=analytical  Stage 1: library of a layer from the routing model, merged per map
#   MODE=lib4        Stage 1: k-index of the library (schema 4)
#   MODE=routing     Stage 1: routing masks of the library (schema 5)
#   MODE=acepop      Stage 2: draw live register-cycles of a layer and judge every bit (AP_MODE=run8 | gate8)
#   MODE=acefit      Stage 3: FIT per layer and PE with bootstrap intervals, and the layer redundancy schedule
#   MODE=board       export the INT8 network and stimuli for the board and the RTL Monte Carlo
#   MODE=time8 | stagetiming | papertiming | poolcount | papercounts  timing and counts
#   MODE=test        pytest of TESTS
set -uo pipefail
SL=/speed-scratch/$USER/SEULine
MAIN=/speed-scratch/$USER/Framework_thesis
# Checkpoints, calibrations and T_maps of the main repository; a model brought in by SEULine keeps
# its own under $SL (set in info), and CKPT_DIR, CALIB_DIR and TMAPS override either.
CKD=${CKPT_DIR:-$MAIN/ckpts}
CALD=${CALIB_DIR:-$MAIN/runs/calib}
TMD=${TMAPS:-$MAIN/phase1_fault_library/runs/tmaps}
DAT=${DATA_ROOT:-$MAIN/data}
# REPO_DIR=$SL/repo_dev gives a second checkout, so new code is tested while jobs read repo/.
REPO=${REPO_DIR:-$SL/repo}
MODE=${MODE:?set MODE}
JOB=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
RUN_DATE=${RUN_DATE:-$(date +%F)}
OUT=${OUT:-$SL/runs/$RUN_DATE/${MODE}_$JOB}
mkdir -p $OUT $SL/slurm

provenance() {
  { echo "date $(date +%FT%T) mode=$MODE job=$JOB task=${SLURM_ARRAY_TASK_ID:-0} node=$SLURMD_NODENAME"
    echo "commit $(git -C $REPO rev-parse HEAD 2>/dev/null || echo none) branch seuline"
    echo "inputs main=$MAIN $*"; } >> $OUT/PROVENANCE.txt
}

env_up() {
  source /etc/profile.d/modules.sh; module load anaconda3/2023.03/default
  eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"; conda activate $MAIN/envs/framework
  export PYTHONPATH=$REPO/phase2_upset_evaluation:$REPO/phase1_fault_library
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
  export SEULINE_MAIN=$MAIN SEULINE_OUT=$OUT GIT_COMMIT=$(git -C $REPO rev-parse HEAD)
  cd $REPO
}
info() {
  case $1 in
    lenet5) MODULE=phase2.models.lenet5_float:LeNet5Float; CKPT=LeNet5Float_mnist.pt; DSN=mnist ;;
    traffic_sign_net) MODULE=phase2.models.traffic_sign_net_float:TrafficSignNetFloat
            CKPT=TrafficSignNetFloat_gtsrb.pt; DSN=gtsrb ;;
    small_resnet) MODULE=phase2.models.small_resnet_float:SmallResNetFloatModule
            CKPT=SmallResNetFloat_cifar10.pt; DSN=cifar10 ;;
    cifar_wide_kw) MODULE=phase2.models.cifar_wide_kw_float:CifarWideKWFloat
            CKPT=CifarWideKWFloat_oval21.pt; DSN=cifar10_oval ;;
    cifar_base_kw) MODULE=phase2.models.cifar_base_kw_float:CifarBaseKWFloat
            CKPT=CifarBaseKWFloat_oval21.pt; DSN=cifar10_oval ;;
    cifar_deep_kw) MODULE=phase2.models.cifar_deep_kw_float:CifarDeepKWFloat
            CKPT=CifarDeepKWFloat_oval21.pt; DSN=cifar10_oval ;;
    cifar_colt) MODULE=phase2.models.cifar_colt_float:CifarColtFloat
            CKPT=CifarColtFloat_cifar2020.pt; DSN=cifar10_colt ;;
    resnet8) MODULE=phase2.models.resnet8_float:ResNet8Float; CKPT=ResNet8Float_cifar10.pt; DSN=cifar10 ;;
    alexnet) MODULE=phase2.models.alexnet_float:AlexNetFloat; CKPT=AlexNetFloat_cifar10.pt; DSN=cifar10
            CKD=${CKPT_DIR:-$SL/ckpts}; CALD=${CALIB_DIR:-$SL/calib}; TMD=${TMAPS:-$SL/tmaps} ;;
    kws_cnn) MODULE=phase2.models.kws_cnn_float:KWSCNNFloat; CKPT=KWSCNNFloat_speech_commands.pt; DSN=speech_commands
            CKD=${CKPT_DIR:-$SL/ckpts}; CALD=${CALIB_DIR:-$SL/calib}; TMD=${TMAPS:-$SL/tmaps}
            DAT=${DATA_ROOT:-$SL/data}; INSHAPE=${INSHAPE:-1,49,10} ;;
    vgg16) MODULE=phase2.models.vgg16_float:VGG16Float; CKPT=VGG16Float_cifar10.pt; DSN=cifar10_colt
            CKD=${CKPT_DIR:-$SL/ckpts}; CALD=${CALIB_DIR:-$SL/calib}; TMD=${TMAPS:-$SL/tmaps} ;;
    *) echo "unknown model $1"; exit 2 ;;
  esac
}
TID=${SLURM_ARRAY_TASK_ID:-0}

case $MODE in
  routing)
    # Library schema 5 (phase1.algorithm2.routing_masks): TASKS lines "model df layer grid";
    # LIB the schema-4 root; the schema-5 files go to $OUT/<map>/ under their schema-4 names.
    env_up
    read -r m df l g < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    info $m
    ll=$(printf %02d $l)
    map=${m}_${df}_PE${g}x${g}
    src=$(ls ${LIB:?set LIB}/$map/L${ll}_*.parquet)
    tm=$(ls $TMD/$map/L${ll}_*.json.gz)
    provenance "task='$m $df $l $g' lib=$src tmap=$tm"
    mkdir -p $OUT/$map
    srun python -m phase1.algorithm2.routing_masks --library $src --tmap $tm --model $m \
      --dataflow $df --layer-idx $l --pe-rows $g --pe-cols $g --out $OUT/$map/$(basename $src) ;;
  train)
    # Train model M (tools_local/seuline/train_cifar.py --arch ARCH, default M) on one GPU
    # (-p pg --gpus=1); the twin goes to $CKD/$CKPT, which must not exist yet.
    env_up
    info ${M:?set M}
    [ -e $CKD/$CKPT ] && { echo "$CKD/$CKPT exists; move it away first"; exit 1; }
    provenance "model=$M arch=${ARCH:-$M} ckpt=$CKD/$CKPT epochs=${EPOCHS:-default} lr=${LR:-default}"
    if [ "$M" = kws_cnn ]; then
      srun python tools_local/seuline/train_kws.py --data $DAT/speech_commands_mfcc --out $CKD/$CKPT \
        --work $OUT/train ${STEPS:+--steps $STEPS}
    else
      srun python tools_local/seuline/train_cifar.py --arch ${ARCH:-$M} --data $DAT --out $CKD/$CKPT \
        --work $OUT/train ${EPOCHS:+--epochs $EPOCHS} ${LR:+--lr $LR}
    fi ;;
  importvgg)
    # Pretrained CIFAR-10 VGG-16-BN of chenyaofo/pytorch-cifar-models (release asset found through the
    # GitHub API), BN folded (tools_local/seuline/import_vgg16.py) -> $CKD/$CKPT of vgg16.
    env_up
    info vgg16
    [ -e $CKD/$CKPT ] && { echo "$CKD/$CKPT exists"; exit 1; }
    url=$(curl -sSf https://api.github.com/repos/chenyaofo/pytorch-cifar-models/releases \
      | grep -o '"browser_download_url": *"[^"]*cifar10_vgg16_bn[^"]*"' | head -1 | sed 's/.*"\(https[^"]*\)"/\1/')
    [ -n "$url" ] || { echo "no cifar10_vgg16_bn asset found"; exit 1; }
    provenance "url=$url"
    curl -sSfL -o $OUT/$(basename $url) $url || exit 1
    srun python tools_local/seuline/import_vgg16.py --weights $OUT/$(basename $url) --url $url --data $DAT \
      --out $CKD/$CKPT ;;
  twingap)
    # Float twin against the integer network under rails (a) (tools_local/twin_gap.py of main, 518a135):
    # model M, IMAGES clean-correct test images, AVGPOOL_RANGE for a pooling rail -> $OUT/twingap_$M.json.
    env_up
    info ${M:?set M}
    provenance "model=$M ckpt=$CKD/$CKPT calib=$CALD/$M.calib.json images=${IMAGES:-1000} pool=${AVGPOOL_RANGE:-none}"
    srun python tools_local/twin_gap.py --model-name $M --model-module $MODULE --checkpoint $CKD/$CKPT \
      --dataset $DAT --dataset-name $DSN --calib $CALD/$M.calib.json --images ${IMAGES:-1000} \
      ${AVGPOOL_RANGE:+--avgpool-rail input --avgpool-range $AVGPOOL_RANGE} --out $OUT/twingap_$M.json ;;
  kwsdata)
    # Speech Commands v0.02 as tensors (tools_local/seuline/kws_data.py) -> $SL/data/speech_commands_mfcc.
    env_up
    D=${DATA_ROOT:-$SL/data}
    [ -e $D/speech_commands_mfcc/test.pt ] && { echo "$D/speech_commands_mfcc exists"; exit 1; }
    provenance "root=$D/speech_commands_v0.02 test=$D/speech_commands_test_set_v0.02"
    srun python tools_local/seuline/kws_data.py --root $D/speech_commands_v0.02 \
      --test-root $D/speech_commands_test_set_v0.02 --out $D/speech_commands_mfcc ;;
  calib)
    # INT8 calibration of model M (phase2.calibrate) -> $CALD/$M.calib.json, which must not exist yet.
    env_up
    info ${M:?set M}
    [ -e $CALD/$M.calib.json ] && { echo "$CALD/$M.calib.json exists"; exit 1; }
    mkdir -p $CALD
    provenance "model=$M ckpt=$CKD/$CKPT shape=${INSHAPE:-3,32,32} fidelity=${NOFID:+off}"
    srun python -m phase2.calibrate --model-module $MODULE --checkpoint $CKD/$CKPT --model-name $M \
      --input-shape ${INSHAPE:-3,32,32} --dataset $DAT --dataset-name $DSN ${NOFID:+--no-fidelity} \
      --output $CALD/$M.calib.json ;;
  gate8)
    # Algorithm 1 T_maps on the bit-exact array (Gate 8 test, iverilog) -> $OUT/tmaps/<model>_<df>_PE<N>x<N> (GATE8_PE=N
    # overrides the model's locked array size).
    # Model M, all dataflows and layers; or, with TASKS, one line "model df layers" per array task
    # (layers a comma list, GATE8_LAYERS of the test). TESTS4=1 first runs Gate 4 (convolution driver).
    env_up
    cd $REPO/phase1_fault_library
    PAR=""; python -c "import xdist" 2>/dev/null && PAR="-n ${SLURM_CPUS_PER_TASK:-1}"
    if [ -n "${TESTS4:-}" ]; then
      srun python -m pytest -q --no-header $PAR tests/test_gate4_conv2d.py 2>&1 | tee $OUT/pytest_gate4.out
      grep -q " failed" $OUT/pytest_gate4.out && exit 1
    fi
    if [ -n "${TASKS:-}" ]; then
      read -r m df ls < <(sed -n "$((TID + 1))p" $TASKS)
      provenance "task='$m $df $ls' gate4=${TESTS4:-0}"
      log=$OUT/pytest_gate8_${m}_${df}_L${ls//,/_}.out
      GATE8_LAYERS=$ls TMAP_ROOT=$OUT/tmaps srun python -m pytest -q --no-header tests/test_gate8_model_profile.py \
        -k "${m}_${df}_seed0" 2>&1 | tee $log
    else
      provenance "model=${M:?set M} gate4=${TESTS4:-0}"
      log=$OUT/pytest_gate8.out
      TMAP_ROOT=$OUT/tmaps srun python -m pytest -q --no-header $PAR tests/test_gate8_model_profile.py -k "$M" 2>&1 \
        | tee $log
    fi
    grep -q " passed" $log && ! grep -q " failed" $log ;;
  analytical)
    # Analytical Phase-1 library (phase1.algorithm2.shard_runner --engine analytical, then merge):
    # TASKS lines "model df layer"; TMAPS the T_map root -> $OUT/<map>/<tag>.parquet. SHARDS=K runs the
    # layer as K shards one after the other (one K-th of the rows in memory at a time), then merges.
    env_up
    read -r m df l < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    info $m
    map=${m}_${df}_PE${PE:-8}x${PE:-8}
    tm=$(ls $TMD/$map/L$(printf %02d $l)_*.json.gz); tag=$(basename $tm .json.gz)
    provenance "task='$m $df $l' tmap=$tm"
    cd $REPO/phase1_fault_library
    work=$OUT/work/$map/$tag; mkdir -p $work $OUT/$map
    for s in $(seq 0 $((${SHARDS:-1} - 1))); do
      [ -f $work/${tag}__shard$(printf %04d $s).parquet ] && continue
      srun python -m phase1.algorithm2.shard_runner --model $m --dataflow $df --pe-rows ${PE:-8} --pe-cols ${PE:-8} \
        --layer-idx $l --tmap $tm --out-dir $work --shard-id $s --total-shards ${SHARDS:-1} --workers 1 \
        --engine analytical --no-cross-check --log-every 500000 || exit 1
    done
    srun python -m phase1.algorithm2.merge --shard-dir $work --out $OUT/$map/$tag.parquet || exit 1
    rm -rf $work ;;
  lib4)
    # Library schema 4 (phase1.algorithm2.k_index --schema 4): TASKS lines "model df layer"; P1LIB the
    # analytical root; TMAPS -> $OUT/library_v4/<map>/<tag>.parquet.
    env_up
    read -r m df l < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    info $m
    map=${m}_${df}_PE${PE:-8}x${PE:-8}
    tm=$(ls $TMD/$map/L$(printf %02d $l)_*.json.gz); tag=$(basename $tm .json.gz)
    provenance "task='$m $df $l' p1lib=${P1LIB:?set P1LIB} tmap=$tm"
    mkdir -p $OUT/library_v4/$map
    srun python -m phase1.algorithm2.k_index --schema 4 --library $P1LIB/$map/$tag.parquet --tmap $tm \
      --model $m --dataflow $df --layer-idx $l --pe-rows ${PE:-8} --pe-cols ${PE:-8} --out $OUT/library_v4/$map/$tag.parquet ;;
  acepop)
    # Single-bit and any-value upsets on the ACE register-cycles (phase2.seuline.acepop): AP_MODE run (TASKS
    # lines "model df layer block blocks"; N_RC per layer; ANY_VALUE=1; TMAPS; PE) or summary (TASKS lines
    # "model df", OUT the run's root).
    env_up
    if [ "${AP_MODE:-run}" = summary ]; then
      read -r m df < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS}); l=0; blk=0; nb=1
    else
      read -r m df l blk nb < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    fi
    info $m
    provenance "acepop ${AP_MODE:-run} task='$m $df $l $blk $nb' n=${N_RC:-16500} seed=${SEED:-20261022} any=${ANY_VALUE:-0} tmaps=$TMD pe=${PE:-8}"
    srun python -m phase2.seuline.acepop ${AP_MODE:-run} --model-name $m --dataflow $df --model-module $MODULE \
      --checkpoint $CKD/$CKPT --dataset $DAT --dataset-name $DSN --calib $CALD/$m.calib.json --tmap-root $TMD \
      --target-layer $l --block $blk --blocks $nb --n ${N_RC:-16500} --seed ${SEED:-20261022} --pe-rows ${PE:-8} --pe-cols ${PE:-8} \
      --rails ${RAILS:-a} ${POOL_RAILS:+--pool-rails $POOL_RAILS} ${ANY_VALUE:+--any-value} \
      --avgpool-rail ${AVGPOOL_RAIL:-consumer} ${AVGPOOL_RANGE:+--avgpool-range $AVGPOOL_RANGE} \
      --points-chunk ${CHUNK:-512} --output $OUT/${m}_${df} ;;
  board)
    # Board package of a network (tools_local/seuline/board_export.py): TASKS lines "model passmaps", passmaps
    # "8:<T_maps>[,16:<T_maps>,32:<T_maps>]" (8 defaults to the model's T_map root when the field is "-").
    env_up
    read -r m pmaps < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    info $m
    [ "${pmaps:--}" = - ] && pmaps="8:$TMD"
    provenance "board model=$m passmaps=$pmaps avgpool=${AVGPOOL_RAIL:-consumer}"
    srun python tools_local/seuline/board_export.py --model-name $m --model-module $MODULE --checkpoint $CKD/$CKPT \
      --dataset $DAT --dataset-name $DSN --calib $CALD/$m.calib.json --pass-maps $pmaps \
      --avgpool-rail ${AVGPOOL_RAIL:-consumer} ${AVGPOOL_RANGE:+--avgpool-range $AVGPOOL_RANGE} --out $OUT/$m ;;
  papercounts)
    # Bit profile of the INT8 ACE samples and the X4 pair totals (tools_local/seuline/paper_counts.py): TASKS file
    # line 1 = run8 roots, line 2 = rtlsfi pair roots (comma lists).
    env_up
    ar=$(sed -n 1p ${TASKS:?set TASKS}); pr=$(sed -n 2p $TASKS)
    provenance "papercounts acepop_roots=$ar pair_roots=$pr"
    srun python tools_local/seuline/paper_counts.py --acepop-roots $ar --pair-roots $pr --out $OUT ;;
  time8)
    # Stage 2 timing on one core (submit with --constraint=speed1): TASKS lines "model df layer"; the exact
    # evaluation as reported (acepop run8 then gate8, INT8 judge only), N_T samples each -> $OUT/<map>/{acepop8,acegate8}.
    env_up
    read -r m df l < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    info $m
    provenance "time8 map=$m $df layer=$l n=${N_T:-400} node=$SLURMD_NODENAME tmaps=$TMD pe=${PE:-8}"
    COMMON="--model-name $m --dataflow $df --model-module $MODULE --checkpoint $CKD/$CKPT --dataset $DAT \
      --dataset-name $DSN --calib $CALD/$m.calib.json --tmap-root $TMD --pe-rows ${PE:-8} --pe-cols ${PE:-8} \
      --rails ${RAILS:-a} ${POOL_RAILS:+--pool-rails $POOL_RAILS} --avgpool-rail ${AVGPOOL_RAIL:-consumer} \
      ${AVGPOOL_RANGE:+--avgpool-range $AVGPOOL_RANGE} --no-f2 --target-layer $l --n ${N_T:-400} --output $OUT/${m}_${df}"
    srun python -m phase2.seuline.acepop run8 $COMMON || exit 1
    srun python -m phase2.seuline.acepop gate8 $COMMON ;;
  poolcount)
    # The judge's image pool of a network (tools_local/seuline/pool_count.py): TASKS lines "model".
    env_up
    read -r m < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    info $m
    provenance "poolcount model=$m"
    srun python tools_local/seuline/pool_count.py --model-name $m --model-module $MODULE --checkpoint $CKD/$CKPT \
      --dataset $DAT --dataset-name $DSN --calib $CALD/$m.calib.json --avgpool-rail ${AVGPOOL_RAIL:-consumer} \
      ${AVGPOOL_RANGE:+--avgpool-range $AVGPOOL_RANGE} --out $OUT/pool_$m.json ;;
  papertiming)
    # The framework timing table (tools_local/seuline/paper_timing.py): TASKS file line 1 = stage_timing JSONs,
    # line 2 = time8 roots (comma lists).
    env_up
    s1=$(sed -n 1p ${TASKS:?set TASKS}); s2=$(sed -n 2p $TASKS)
    provenance "papertiming stage1=$s1 stage2=$s2"
    srun python tools_local/seuline/paper_timing.py --stage1 $s1 --stage2-roots $s2 --out $OUT ;;
  stagetiming)
    # CPU seconds of a library build per stage and dataflow (tools_local/seuline/stage_timing.py): TASKS lines
    # "model label=job:tasks ...", one model per array task.
    env_up
    read -r m specs < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    provenance "stagetiming model=$m $specs"
    args=""; for s in $specs; do args="$args --stage $s"; done
    srun python tools_local/seuline/stage_timing.py --model $m $args --out $OUT/stage1_$m.json ;;
  acefit)
    # Per-layer FIT from ACE samples (tools_local/seuline/acefit.py), then the layer redundancy schedule on it
    # (aceschedule.py): TASKS lines "model pe roots [tmaps]", roots a comma list of acepop roots pooled per map;
    # tmaps defaults to the model's T_map root.
    env_up
    read -r m pe roots tm < <(sed -n "$((TID + 1))p" ${TASKS:?set TASKS})
    info $m
    provenance "acefit model=$m pe=$pe roots=$roots tmaps=${tm:-$TMD} fit_bit=${FIT_BIT:-9.09e-5}"
    srun python tools_local/seuline/acefit.py --model $m --pe $pe --roots $roots --tmap-root ${tm:-$TMD} \
      --fit-bit ${FIT_BIT:-9.09e-5} --boot ${BOOT:-2000} ${ROWSAMPLE:+--rowsample $ROWSAMPLE} \
      --pop-dir ${POP_DIR:-acepop} --gate-dir ${GATE_DIR:-acegate} --out $OUT || exit 1
    for df in IS OS WS; do
      j=$OUT/acefit_${m}_${df}_PE$pe.json
      [ -f $j ] && { srun python tools_local/seuline/aceschedule.py --acefit $j --out $OUT/schedule || exit 1; }
    done ;;
  poolrail)
    # Input range of every average pooling of model M over its calibration images; POOL_RAILS=<the json>
    # then gives rails (a) of a requantizer whose path to its consumers crosses that pooling.
    env_up
    info ${M:?set M}
    provenance "model=$M calib=$CALD/$M.calib.json"
    srun python -m phase2.seuline.poolrail --model-module $MODULE --checkpoint $CKD/$CKPT \
      --calib $CALD/$M.calib.json --dataset $DAT --dataset-name $DSN \
      --output $OUT/poolrail_$M.json ;;
  test)
    env_up
    provenance "tests=${TESTS:-phase2_upset_evaluation/tests/seuline}"
    srun python -m pytest -q -rs ${TESTS:-phase2_upset_evaluation/tests/seuline} 2>&1 \
      | tee $OUT/pytest.out ;;
  *) echo "unknown MODE=$MODE"; exit 2 ;;
esac
