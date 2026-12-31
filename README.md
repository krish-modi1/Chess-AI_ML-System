# Chess AI — PocketZero

AlphaZero-style chess engine trained entirely from self-play. PyTorch ResNet + C++ MCTS.

**Current ELO**: ~1200 (50 self-play iterations). Active training in progress. Target: 1800.

---

## Setup

Linux with an NVIDIA GPU, Python 3.10 or newer, CMake and a C++17 compiler. On Ubuntu:

```bash
sudo apt install python3-venv python3-dev cmake build-essential
```

Then, from the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"     # the package, its dependencies and pytest

cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(which python3)"
cmake --build cpp/build -j  # the C++ engine; the build copies it into chessai/
```

The install is editable, so changed Python files take effect at once. After changing anything in `cpp/src`, run the
last command again. If your NVIDIA driver is too old for the newest PyTorch, add
`--extra-index-url https://download.pytorch.org/whl/cu126 "torch==2.9.0+cu126"` to the `pip` command.

---

## Model Download

```bash
# From the repo root
gdown 1FHQQI9hNmIxAZd6zmX6QO8oow5ekjgGs -O models/best_model.pth
```

Or manually: https://drive.google.com/file/d/1FHQQI9hNmIxAZd6zmX6QO8oow5ekjgGs/view?usp=drive_link

> 120-channel AlphaZero-style ResNet (256ch, 20 blocks). 416 MB.

---

## Training on GCP

```bash
git clone <repo>
cd <repo>
bash scripts/run_gcp.sh   # foreground, logs to stdout
bash scripts/run_gcp.sh --background  # nohup, logs to logs/training_log.txt
```

`run_gcp.sh` handles everything: GPU detection, system deps, Python env, C++ MCTS build, model download, hyperparameter tuning by VRAM tier, and launch.

---

## Architecture

| Component | Detail |
|-----------|--------|
| Input | 120 × 8 × 8 float32 (8 history frames × 14 planes + 8 aux) |
| Network | 256-channel ResNet, 20 blocks, SE from block 10, Mish activation |
| Policy head | 8192 logits (→ 4672 AlphaZero encoding, upcoming) |
| Value head | Scalar tanh (→ WDL softmax, upcoming) |
| MCTS | C++ pybind11 extension, 800 sims/move, tree reuse |
| Training | Adam + CosineAnnealingLR + AMP + horizontal-flip augmentation |

---

## Web Interface

Being rebuilt as a hosted app. Planned after hitting ELO milestones.

---

## Project Structure

```
cpp/                C++ engine: board, move generation, MCTS (built by CMake into chessai/)
chessai/            Python package (pip install -e .)
├── game/           # Board representation, tensor and move encoding
├── model/          # Neural network
├── inference/      # GPU inference server
├── search/         # Python driver for the C++ MCTS
├── selfplay/       # Self-play workers and stage
├── training/       # Trainer, auxiliary labels, training stage
├── evaluation/     # Stockfish and arena matches, probes, promotion gate
├── pipeline/       # main.py: the training loop; resume state; metrics
├── config.py       # Settings read from the environment
└── utils/          # Paths, process helpers
configs/            Hyperparameters
scripts/            Launchers (run_gcp.sh, run_aws.sh) and smoke tests
tools/              Elo, data checks, diagnostics, openings, play scripts
tests/              pytest suite and recorded baselines
notebooks/          Pretraining notebook (historical)
assets/             Opening suite, Elo anchors
results/            metrics.json, evaluation games, plots
third_party/        BayesElo source
data/self_play/     Generated training data (.npz)
models/, logs/      Checkpoints and training logs (not in git)
```
