#!/usr/bin/env bash
# =============================================================================
# smoke_local.sh — the real main.py pipeline, end to end, at toy size.
#
# Two iterations of self-play → training → evaluation in a few minutes. Needs a
# CUDA GPU: InferenceServer creates torch.cuda streams unconditionally.
#
# main.py writes to folders next to the chessai package (chessai/utils/paths.py),
# so this copies the code to a directory outside the repo and runs
# it there. Nothing in the repo is written.
#
# Usage:  scripts/smoke_local.sh [output_dir]     (default: a new directory in /tmp)
#         STOCKFISH_GATE=1 scripts/smoke_local.sh   use the live run's promotion gate
#         PYTHON=/path/to/python scripts/smoke_local.sh
# The output is kept for tools/autopsy.py, about 2 GB. Delete it when done.
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$REPO/chess_ai/game_engine"
PYTHON="${PYTHON:-python3}"
die() { echo "ERROR: $*" >&2; exit 1; }

# ── Preconditions ─────────────────────────────────────────────────────────────
"$PYTHON" -c "import torch, sys; sys.exit(not torch.cuda.is_available())" \
  || die "no CUDA GPU: the inference server (inference_server.py) cannot run on CPU"
export STOCKFISH_PATH="${STOCKFISH_PATH:-$(command -v stockfish || echo /usr/games/stockfish)}"
[[ -x "$STOCKFISH_PATH" ]] || die "Stockfish not found (set STOCKFISH_PATH)"
[[ -x "$REPO/third_party/BayesElo/bayeselo" ]] || die "third_party/BayesElo/bayeselo is not built"
TAG=$("$PYTHON" -c "import sys; print(f'cpython-{sys.version_info.major}{sys.version_info.minor}')")
SO=$(ls "$REPO"/chessai/mcts_engine_cpp."$TAG"*.so 2>/dev/null | head -1) || true
[[ -n "$SO" ]] || die "no C++ engine built for $TAG in $REPO/chessai"
STALE=$(find "$REPO/cpp/src" -type f -newer "$SO")
[[ -z "$STALE" ]] || die "the C++ engine is older than its source; rebuild it: $STALE"

OUT="${1:-$(mktemp -d /tmp/chessai_smoke.XXXXXX)}"
OUT="$(realpath -m "$OUT")"
[[ "$OUT/" != "$(realpath "$REPO")/"* ]] || die "output directory must be outside the repo: $OUT"
mkdir -p "$OUT"
[[ -z "$(ls -A "$OUT")" ]] || die "output directory is not empty: $OUT"

# ── A runnable copy of the code, plus a seeded random network ─────────────────
RUN="$OUT"
mkdir -p "$RUN/chess_ai/game_engine/model" "$RUN/third_party/BayesElo"
cp -r "$REPO/chessai" "$RUN/"
cp "$SRC/openings_suite.txt" "$RUN/chess_ai/game_engine/"
cp "$REPO/third_party/BayesElo/bayeselo" "$RUN/third_party/BayesElo/"
cd "$RUN"
"$PYTHON" - <<'PY'
import torch
from chessai.model.cnn import ChessCNN
torch.manual_seed(0)
torch.save({"model_state_dict": ChessCNN().state_dict()}, "chess_ai/game_engine/model/best_model.pth")
PY
cp chess_ai/game_engine/model/best_model.pth "$OUT/initial.pth"

# ── The shipped settings, then toy sizes ──────────────────────────────────────
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
source "$SRC/hyperparams.env.sh" > /dev/null
export SEED_BASE=0 ITERATIONS=2 MIN_TRAIN_ITERS=1 TRAIN_MIN_ITER=0
export NUM_WORKERS=2 GAMES_PER_WORKER=2 RESERVED_CORES=0 WORKER_BATCH_SIZE=8
export CUDA_BATCH_SIZE=16 CUDA_STREAMS=2
export SIMULATIONS=32 FAST_SIMULATIONS=16 REDUCED_SIMULATIONS=16 MAX_MOVES_PER_GAME=40
export TRAIN_EPOCHS=3 TRAIN_BATCH_SIZE=8 TRAIN_DL_WORKERS=2 TRAIN_DL_PREFETCH=1 VRAM_DRAIN_TARGET_GB=2
export EVAL_WORKERS=2 GAMES_PER_EVAL_WORKER=1 EVAL_SIMULATIONS=16 EVAL_MAX_MOVES_PER_GAME=200
export STOCKFISH_WORKERS=2 STOCKFISH_GAMES=4 STOCKFISH_ELO=1320 STOCKFISH_EVERY_ITER=1
export ITERATION_TIMEOUT=900 SERVER_DEADLOCK_TIMEOUT=300

echo "Running 2 toy iterations in $OUT (log: chess_ai/training_log.txt)"
STATUS=0
timeout 1800 "$PYTHON" -m chessai.pipeline.main > "$OUT/stdout.txt" 2>&1 || STATUS=$?

# ── Summary. main.py survives several failures (probes, Stockfish), so check the outputs too. ──
"$PYTHON" - "$STATUS" "$OUT" <<'PY'
import glob, json, math, os, re, sys
import numpy as np

status, out = int(sys.argv[1]), sys.argv[2]
problems = [f"main.py exited with status {status}"] if status else []

def need(ok, message):
    if not ok:
        problems.append(message)

def load(path, default):
    return json.load(open(path)) if os.path.exists(path) else default

iterations = int(os.environ["ITERATIONS"])
games = int(os.environ["NUM_WORKERS"]) * int(os.environ["GAMES_PER_WORKER"])
gate = os.environ.get("STOCKFISH_GATE", "0") == "1"
log = open("chess_ai/training_log.txt", encoding="utf-8").read() if os.path.exists("chess_ai/training_log.txt") else ""
state = load("chess_ai/data/self_play/run_state.json", {})
metrics = {m["iteration"]: m for m in load("chess_ai/game_engine/model/metrics.json", [])}

need((state.get("iteration"), state.get("phase")) == (iterations, "eval"), f"stopped at {state or 'no completed phase'}")
print(f"\n{'=' * 60}\nSmoke loop summary\n{'=' * 60}")
print(f"Iterations completed: {len(re.findall(r'✅ ITERATION [0-9]+ COMPLETE', log))} of {iterations}")
for it in range(1, iterations + 1):
    files = glob.glob(f"chess_ai/data/self_play/iter_{it}/*.npz")
    positions = sum(len(np.load(f)["values"]) for f in files)
    need(len(files) == games, f"iteration {it}: {len(files)} of {games} self-play games saved")
    print(f"\nIteration {it}\n  self-play:  {len(files)} games, {positions} positions")
    m = metrics.get(it)
    if m is None:
        problems.append(f"iteration {it}: no metrics entry")
        continue
    losses = {k: m.get(k) for k in ("policy_loss", "value_loss", "val_policy_loss", "val_value_loss", "kl_anchor", "grad_norm")}
    need(all(v is not None and math.isfinite(v) for v in losses.values()), f"iteration {it}: missing or non-finite loss")
    print("  training:  ", ", ".join(f"{k} {v}" if v is None else f"{k} {v:.4f}" for k, v in losses.items()))
    need("search_kl" in m and "value_acc_cand" in m, f"iteration {it}: a probe produced no markers")
    pgns = glob.glob(f"chess_ai/game_engine/evaluation/pgn/iter_{it}_*.pgn")
    played = sum(open(p).read().count("[Result ") for p in pgns)
    if gate:
        need(m.get("sf_gate_cand_wr") is not None, f"iteration {it}: Stockfish gate has no candidate score")
        print(f"  evaluation: Stockfish gate, candidate {m.get('sf_gate_cand_wr')}, champion {m.get('sf_gate_champ_wr')}; {played} games")
    else:
        need(m.get("arena_win_rate") is not None, f"iteration {it}: no arena result")
        print(f"  evaluation: arena win rate {m.get('arena_win_rate')}; {played} Stockfish games")
    need(played > 0 and played % int(os.environ["STOCKFISH_GAMES"]) == 0, f"iteration {it}: {played} Stockfish games saved")
    section = log.split(f"ITERATION {it}: EVALUATION PHASE")[-1].split(f"ITERATION {it} COMPLETE")[0]
    decision = re.search(r"PROMOTED|rejected|NO promotion", section)
    need(decision, f"iteration {it}: the promotion decision never ran")
    print(f"  promotion:  {'ran, ' + decision.group(0).lower() if decision else 'did not run'}")

for line in dict.fromkeys(re.findall(r"^.*(?:❌|🚨|Traceback|\[probe\] \w+ failed|BayesElo failed).*$", log, re.M)):
    problems.append(f"log: {line.strip()[:160]}")

print(f"\nOutput: {out}")
print("Result: " + ("PASS" if not problems else "FAIL"))
for p in problems:
    print(f"  - {p}")
sys.exit(bool(problems))
PY
