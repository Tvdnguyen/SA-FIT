# Paths of one network, as in SEULine sl.sbatch info(); nothing here writes to those trees.
SL=/speed-scratch/n_trinh2/SEULine
MAIN=/speed-scratch/n_trinh2/Framework_thesis
REPO=$SL/repo_dev30
net_info() {
  CKD=$MAIN/ckpts; CALD=$MAIN/runs/calib; TMD=$MAIN/phase1_fault_library/runs/tmaps; DAT=$MAIN/data; RAILARGS=""
  case $1 in
    lenet5) MODULE=phase2.models.lenet5_float:LeNet5Float; CKPT=LeNet5Float_mnist.pt; DSN=mnist; PKG=$SL/runs/2026-10-23/board_1515306/lenet5/board_lenet5.npz ;;
    traffic_sign_net) MODULE=phase2.models.traffic_sign_net_float:TrafficSignNetFloat; CKPT=TrafficSignNetFloat_gtsrb.pt; DSN=gtsrb; PKG=$SL/runs/2026-10-23/board_1515306/traffic_sign_net/board_traffic_sign_net.npz ;;
    cifar_colt) MODULE=phase2.models.cifar_colt_float:CifarColtFloat; CKPT=CifarColtFloat_cifar2020.pt; DSN=cifar10_colt; PKG=$SL/runs/2026-10-23/board_1515306/cifar_colt/board_cifar_colt.npz ;;
    resnet8) MODULE=phase2.models.resnet8_float:ResNet8Float; CKPT=ResNet8Float_cifar10.pt; DSN=cifar10; PKG=$MAIN/runs/2026-10-30/mc_pkg_1553197/resnet8/board_resnet8.npz; RAILARGS="--avgpool-rail input --avgpool-range 24.77621841430664 --pool-rails $SL/runs/2026-10-17/poolrail_1474308/poolrail_resnet8.json" ;;
    alexnet) MODULE=phase2.models.alexnet_float:AlexNetFloat; CKPT=AlexNetFloat_cifar10.pt; DSN=cifar10; CKD=$SL/ckpts; CALD=$SL/calib; TMD=$SL/runs/2026-10-18/gate8_1476670/tmaps; PKG=$MAIN/runs/2026-10-30/mc_pkg_1552111/alexnet/board_alexnet.npz ;;
    kws_cnn) MODULE=phase2.models.kws_cnn_float:KWSCNNFloat; CKPT=KWSCNNFloat_speech_commands.pt; DSN=speech_commands; CKD=$SL/ckpts; CALD=$SL/calib; TMD=$SL/runs/2026-10-18/gate8_1476697/tmaps; DAT=$SL/data; PKG=$SL/runs/2026-10-23/board_1515306/kws_cnn/board_kws_cnn.npz ;;
    vgg16) MODULE=phase2.models.vgg16_float:VGG16Float; CKPT=VGG16Float_cifar10.pt; DSN=cifar10_colt; CKD=$SL/ckpts; CALD=$SL/calib; TMD=$SL/runs/2026-10-18/gate8_1476856/tmaps; PKG=$MAIN/runs/2026-10-30/mc_pkg_1552111/vgg16/board_vgg16.npz ;;
    *) echo "unknown model $1"; exit 2 ;;
  esac
}
