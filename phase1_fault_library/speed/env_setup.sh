#!/bin/bash
# One-time Speed setup: create the Phase 1 conda env and install deps.
# Run this INSIDE an interactive salloc on Speed:
#
#   salloc --partition=ps --cpus-per-task=4 --mem=10G --time=01:00:00
#   bash speed/env_setup.sh
#   exit          # leave the interactive allocation
#
# Subsequent batch jobs only need to `conda activate` the env.

set -euo pipefail

if [ -z "${USER:-}" ]; then
    echo "USER is unset; aborting." >&2
    exit 1
fi

REPO_DIR=${REPO_DIR:-/speed-scratch/$USER/Framework_thesis}
ENV_PREFIX=${ENV_PREFIX:-$REPO_DIR/envs/framework}

echo "REPO_DIR=$REPO_DIR"
echo "ENV_PREFIX=$ENV_PREFIX"

# Module init (Speed default shell may be tcsh; force bash style).
if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
else
    source /usr/share/Modules/init/bash
fi
module load anaconda3/2023.03/default
eval "$(/encs/pkg/anaconda3-2023.03/root/bin/conda shell.bash hook)"

if [ ! -d "$ENV_PREFIX" ]; then
    echo "Creating conda env at $ENV_PREFIX"
    conda create --yes --prefix "$ENV_PREFIX" python=3.11
fi

conda activate "$ENV_PREFIX"

# Phase 1 deps.
# $REPO_DIR IS the Phase 1 git-repo root (the GitHub repo's top level
# corresponds to phase1_fault_library on the dev machine; there is no
# nested phase1_fault_library/ folder inside it).
python -m pip install --upgrade pip
python -m pip install -r "$REPO_DIR/requirements.txt"

# Phase 1 needs Icarus Verilog (iverilog + vvp) to compile/run RTL.
# Speed doesn't ship it as a module by default, but conda-forge has a
# precompiled package — install it INTO the conda env so every sbatch
# job that activates the env gets iverilog on PATH for free.
if ! command -v iverilog >/dev/null; then
    echo "Installing iverilog from conda-forge into the env..."
    conda install --yes --prefix "$ENV_PREFIX" -c conda-forge iverilog
fi

if ! command -v iverilog >/dev/null || ! command -v vvp >/dev/null; then
    echo "ERROR: iverilog / vvp still not on PATH after conda install." >&2
    echo "       Check 'conda list -p $ENV_PREFIX iverilog' and PATH." >&2
    exit 1
fi
echo "iverilog: $(iverilog -V 2>&1 | head -1)"
echo "vvp:      $(vvp -V 2>&1 | head -1)"

python - <<'PY'
import sys, numpy, pyarrow, torch
print("python:", sys.version.split()[0])
print("numpy:", numpy.__version__)
print("pyarrow:", pyarrow.__version__)
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
PY

echo "env_setup OK. Activate with: conda activate $ENV_PREFIX"
