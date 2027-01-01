# Chess AI — PocketZero

AlphaZero-style chess engine: pretrained on human games from Lichess, then trained by self-play. PyTorch ResNet + C++ MCTS.

**Current Elo**: the calibrated Elo of the champion (118 self-play iterations) is being measured.

<!-- Fill in from the Vast run (tools/elo/eval_elo.py), then delete this comment and the sentence above:
**Current Elo**: TODO ± TODO (95%), 1,500 games at 60 s + 0.6 s against Stockfish 16 at UCI_Elo TODO, TODO and TODO. -->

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
pip install --index-url https://download.pytorch.org/whl/cu126 torch
pip install -e ".[dev]"     # the package, its other dependencies and pytest

cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(which python3)"
cmake --build cpp/build -j  # the C++ engine; the build copies it into chessai/
```

The install is editable, so changed Python files take effect at once. After changing anything in `cpp/src`, run the
last command again. PyTorch is installed first because PyPI's own version may need a newer NVIDIA driver than you have.
An RTX 50 card needs `cu128` or later in that address.

---

## Models

```bash
python3 scripts/download_models.py    # the files that are missing in models/, about 2 GB in total
```

They come from one Google Drive folder. The script stops with an error, and leaves `models/` as it was, unless every
file arrives. If `configs/model_checksums.txt` exists (the output of `sha256sum`), the files must match it.

---

## Training

On a Vast.ai machine with an NVIDIA GPU:

```bash
git clone <repo>
cd <repo>
scripts/train_vast.sh                 # in the foreground
scripts/train_vast.sh --background    # detached, logs to logs/training_log.txt
kill -TERM $(cat logs/training.pid)   # stop after the current phase
```

`train_vast.sh` installs everything, builds the engine, Stockfish 16 and BayesElo, downloads the models on a new
machine, and starts training. Run it again to resume.

The first log lines say where the run starts and why. `data/self_play/run_state.json` records the last finished phase of
this machine. Without it, for example on a new clone, training starts at the iteration after the newest folder in
`data/self_play/`. If the two disagree, it stops: set `START_ITERATION=N` for one start, or move the file away. The
champion is `models/best_model.pth`, or the file in `CHAMPION_PATH`. Promotions overwrite it.

One iteration is: self-play with the champion, train a candidate on the last iterations of self-play, measure both
against Stockfish, and promote the candidate if it is clearly stronger. The loop is `chessai/pipeline/main.py`.

### Settings

`configs/base.env` is the recipe. `configs/vast.env` and `configs/smoke.env` change it for the training machine and for
the smoke test. `chessai/config.py` reads them all, and lists the settings that have only a default. Without a
launcher, the pipeline uses `base.env`, and an environment variable wins over it.

The output folders are settings too: `DATA_DIR`, `MODEL_DIR`, `LOG_DIR`, `METRICS_FILE`, `PGN_DIR` and `PLOT_DIR`
(`chessai/utils/paths.py`).

---

## Tests

```bash
pytest -m "not slow"        # fast tests, about a minute
pytest                      # everything; the slow tests run the two scripts below
bash scripts/smoke_test.sh  # checks every layer, including the files and models on this machine
scripts/build_stockfish.sh  # once: Stockfish 16 in ~/.local/bin. Every match needs exactly this version
scripts/smoke_local.sh      # two tiny iterations of the real pipeline; needs Stockfish and BayesElo
```

Tests that need a GPU, Stockfish or the champion are skipped where those are missing. The markers `slow`, `gpu`,
`stockfish` and `checkpoint` select them.

BayesElo is built with `g++ -o bayeselo -O3 -w bayeselo.cpp` in `third_party/BayesElo`.

---

## Architecture

| Component | Detail |
|-----------|--------|
| Input | 120 × 8 × 8 float32: 8 frames × 14 planes, plus 8 planes for castling, en passant, side to move and clocks. Frame 0 is the position, frame 1 repeats it, frames 2–7 are the previous 6 positions |
| Network | ResNet with 320 channels and 20 blocks, squeeze-and-excitation in every block, Mish activation |
| Policy head | 4672 logits (AlphaZero move encoding) |
| Value head | Win, draw and loss logits, from global average and max pooling |
| Training-only heads | Final material, plies left, the opponent's reply |
| MCTS | C++ pybind11 extension, tree reuse, 1200 simulations per recorded move |
| Training | AdamW + CosineAnnealingLR + AMP + horizontal-flip augmentation |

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
├── config.py       # Settings: configs/base.env and the environment
└── utils/          # Paths, process helpers
configs/            Settings: base.env, vast.env, smoke.env
scripts/            Training launcher, model download, smoke tests
tools/              Elo, data checks, diagnostics, openings, play scripts
tests/              pytest suite and recorded baselines
notebooks/          Pretraining notebook (historical)
assets/             Opening suite, Elo anchors
results/            metrics.json, evaluation games, plots
third_party/        BayesElo source
data/self_play/     Generated training data (.npz)
models/, logs/      Checkpoints and training logs (not in git)
```
