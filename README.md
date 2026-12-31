# Chess AI — PocketZero

AlphaZero-style chess engine trained entirely from self-play. PyTorch ResNet + C++ MCTS.

**Current ELO**: ~1200 (50 self-play iterations). Active training in progress. Target: 1800.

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
├── training/       # Training loop, auxiliary labels
├── evaluation/     # BayesElo, per-iteration probes
├── pipeline/       # main.py: training orchestration; metrics logging
└── utils/          # Paths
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
