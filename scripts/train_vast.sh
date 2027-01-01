#!/usr/bin/env bash
# =============================================================================
# train_vast.sh — set up a Vast.ai GPU machine and start (or resume) training.
#
# Installs what is missing, builds the C++ engine, Stockfish 16 and BayesElo,
# downloads the models on a new machine, then runs chessai.pipeline.main with
# the settings in configs/base.env and configs/vast.env. Stops at the first error.
#
# Usage:  scripts/train_vast.sh                 in the foreground
#         scripts/train_vast.sh --background    detached; stop with: kill -TERM $(cat logs/training.pid)
#         scripts/train_vast.sh --setup         everything except starting the training
#         TORCH_CUDA=cu128 scripts/train_vast.sh   another PyTorch build; an RTX 50 card needs cu128 or later
#         SYNC_MODELS=1 scripts/train_vast.sh   first replace all models with the ones from Google Drive
#         START_ITERATION=119 scripts/train_vast.sh   start with the self-play of iteration 119
#         CHAMPION_PATH=models/other.pth scripts/train_vast.sh   use this champion; promotions overwrite it
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
die() { echo "ERROR: $*" >&2; exit 1; }
step() { printf '\n── %s\n' "$*"; }

BACKGROUND=false SETUP_ONLY=false
case "${1:-}" in
  "") ;;
  --background) BACKGROUND=true ;;
  --setup) SETUP_ONLY=true ;;
  *) die "unknown option: $1" ;;
esac

# ── GPU ───────────────────────────────────────────────────────────────────────
step "GPU"
command -v nvidia-smi > /dev/null || die "nvidia-smi not found: this machine has no NVIDIA driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# ── System packages. Vast containers run as root and have no sudo. ────────────
step "System packages"
MISSING=()
for pkg in build-essential cmake curl git htop nvtop python3-dev python3-venv tmux; do
  dpkg -s "$pkg" > /dev/null 2>&1 || MISSING+=("$pkg")
done
if (( ${#MISSING[@]} )); then
  echo "Installing: ${MISSING[*]}"
  SUDO=""; [[ $EUID -eq 0 ]] || SUDO=sudo
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq "${MISSING[@]}"
fi

# ── Python: the active virtual environment, or .venv ──────────────────────────
step "Python packages"
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  [[ -x .venv/bin/python3 ]] || python3 -m venv .venv
  source .venv/bin/activate
fi
# PyTorch first, from its CUDA 12.6 builds: the version on PyPI may need a newer driver. No change if it is there.
python3 -m pip install -q --index-url "https://download.pytorch.org/whl/${TORCH_CUDA:-cu126}" torch
python3 -m pip install -q -e .
# A real computation: a build that is too old for the card still reports it as available.
python3 -c "import torch; torch.ones(1).cuda() + 1" || die "PyTorch cannot use the GPU (see TORCH_CUDA above)"

# ── C++ engine ────────────────────────────────────────────────────────────────
step "C++ engine"
rm -rf cpp/build
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(command -v python3)" > /dev/null
cmake --build cpp/build -j "$(nproc)"    # copies the engine into chessai/
python3 -c "from chessai import mcts_engine_cpp; print('Built', mcts_engine_cpp.__file__)"

step "Stockfish 16"
STOCKFISH_PATH="$(scripts/build_stockfish.sh)"
export STOCKFISH_PATH
echo "$STOCKFISH_PATH"

step "BayesElo"
( cd third_party/BayesElo && g++ -o bayeselo -O3 -w bayeselo.cpp )
echo "third_party/BayesElo/bayeselo"

# ── Models. Only on a new machine: a deleted candidate.pth must not come back. ─
step "Models"
if [[ "${SYNC_MODELS:-0}" == 1 ]]; then
  python3 scripts/download_models.py --force
elif [[ ! -f models/best_model.pth ]]; then
  python3 scripts/download_models.py
else
  echo "models/best_model.pth is there"
fi

if $SETUP_ONLY; then
  step "Setup done. For the tools: source .venv/bin/activate; export STOCKFISH_PATH=$STOCKFISH_PATH"
  exit
fi

# ── Settings. The files win over the shell. ───────────────────────────────────
set -a
source configs/base.env
source configs/vast.env
set +a
# Over 100 worker processes run out of file descriptors at the usual limit of 1024.
ulimit -n 1048576 2>/dev/null || ulimit -n "$(ulimit -Hn)"

# ── The machine. Stops here if Stockfish is the wrong version or a slow build. ─
step "Machine report"
python3 scripts/machine_report.py

step "Training: $NUM_WORKERS workers, $SIMULATIONS simulations, up to iteration $ITERATIONS"
mkdir -p logs
if $BACKGROUND; then
  # The pipeline writes its own log; this adds stderr, such as crashes in C++, to the same file.
  nohup python3 -m chessai.pipeline.main > /dev/null 2>> logs/training_log.txt &
  echo $! > logs/training.pid
  echo "Running in the background, process $(cat logs/training.pid). Follow: tail -f logs/training_log.txt"
else
  exec python3 -m chessai.pipeline.main
fi
