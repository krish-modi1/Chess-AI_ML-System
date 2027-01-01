"""Settings of the training pipeline. Folders are in chessai/utils/paths.py.

configs/base.env holds the recipe and is loaded here, so a run without any launcher uses it too. An environment
variable of the same name wins. The launchers export configs/vast.env or configs/smoke.env that way. Settings
that are not in base.env have their default below.
"""
import os
import subprocess

from chessai.utils.paths import ROOT


def _load_base_env():
    """Put base.env in the environment, where the C++ engine and the worker processes find it too."""
    with open(os.path.join(ROOT, "configs", "base.env"), encoding="utf-8") as f:
        for line in f:
            key, sep, value = line.split("#", 1)[0].strip().partition("=")
            if sep:
                os.environ.setdefault(key, value)


def _set_gpu_defaults():
    """CUDA streams and pooled batch, from the GPU's memory. In the environment, so child processes skip this."""
    if "CUDA_STREAMS" in os.environ and "CUDA_BATCH_SIZE" in os.environ:
        return
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        vram_mib = int(out.split()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        vram_mib = 0    # no GPU: the smallest tier
    if   vram_mib >= 35000: streams, cap = 8, 24000
    elif vram_mib >= 20000: streams, cap = 6, 16000
    elif vram_mib >= 8000:  streams, cap = 4, 6000
    else:                   streams, cap = 2, 1536
    # One round of leaves from every worker, as far as the memory allows.
    pooled = int(os.environ["NUM_WORKERS"]) * int(os.environ["WORKER_BATCH_SIZE"])
    os.environ.setdefault("CUDA_STREAMS", str(streams))
    os.environ.setdefault("CUDA_BATCH_SIZE", str(min(pooled, cap)))


_load_base_env()
_set_gpu_defaults()
env = os.environ    # env["X"]: the default is in base.env. env.get("X", d): the default is d.


def _optional(name, kind):
    return kind(env[name]) if name in env else None


# --- Processes and GPU ---
ITERATIONS             = int(env["ITERATIONS"])
NUM_WORKERS            = int(env["NUM_WORKERS"])
GAMES_PER_WORKER       = int(env["GAMES_PER_WORKER"])
RESERVED_CORES         = int(env["RESERVED_CORES"])
WORKER_BATCH_SIZE      = int(env["WORKER_BATCH_SIZE"])
CUDA_STREAMS           = int(env["CUDA_STREAMS"])
CUDA_BATCH_SIZE        = int(env["CUDA_BATCH_SIZE"])
CUDA_TIMEOUT_INFERENCE = float(env["CUDA_TIMEOUT_INFERENCE"])
# A worker won't start game N+1 until the slowest worker has completed at least game (N+1 - MAX_WORKER_LEAD).
MAX_WORKER_LEAD        = int(env.get("MAX_WORKER_LEAD", 5))
# Start with the self-play of this iteration, whatever run_state.json and the data say. Meant for one start.
START_ITERATION        = _optional("START_ITERATION", int)
# Fixed random seed for self-play. Unset: the clock.
SEED_BASE              = _optional("SEED_BASE", int)

# --- Watchdogs ---
ITERATION_TIMEOUT       = int(env["ITERATION_TIMEOUT"])
INFERENCE_TIMEOUT_MS    = int(env["INFERENCE_TIMEOUT_MS"])
SERVER_DEADLOCK_TIMEOUT = int(env["SERVER_DEADLOCK_TIMEOUT"])
# Stop the run if self-play makes no progress for this long: no game finished and no batch processed.
# Keep it above SERVER_DEADLOCK_TIMEOUT, which can still save an iteration that hangs near its end.
SELFPLAY_STALL_MINUTES  = float(env["SELFPLAY_STALL_MINUTES"])
# If the server stops itself after SERVER_DEADLOCK_TIMEOUT with at least this share of the games done, train on them.
SELFPLAY_DEADLOCK_GRACE = float(env.get("SELFPLAY_DEADLOCK_GRACE", 0.5))

# --- Self-play search ---
SIMULATIONS             = int(env["SIMULATIONS"])
FAST_SIMULATIONS        = int(env["FAST_SIMULATIONS"])
FULL_SEARCH_PROB        = float(env["FULL_SEARCH_PROB"])
REDUCED_SIMULATIONS     = int(env["REDUCED_SIMULATIONS"])
DECIDED_VALUE_THRESHOLD = float(env["DECIDED_VALUE_THRESHOLD"])
DECIDED_PATIENCE        = int(env["DECIDED_PATIENCE"])
MAX_MOVES_PER_GAME      = int(env["MAX_MOVES_PER_GAME"])
# Dead draws: once a game passes NOPROGRESS_MIN_MOVES and its root value has stayed within
# ±NOPROGRESS_VALUE_BAND for NOPROGRESS_PATIENCE moves in a row, search with REDUCED_SIMULATIONS for the rest.
NOPROGRESS_MIN_MOVES    = int(env.get("NOPROGRESS_MIN_MOVES", 250))
NOPROGRESS_VALUE_BAND   = float(env.get("NOPROGRESS_VALUE_BAND", 0.2))
NOPROGRESS_PATIENCE     = int(env.get("NOPROGRESS_PATIENCE", 30))

# --- Self-play openings ---
# The first TEMP_MOVES plies are sampled in proportion to visits^(1/SELFPLAY_TEMPERATURE), later ones are greedy.
TEMP_MOVES          = int(env["TEMP_MOVES"])
SELFPLAY_TEMPERATURE = float(env.get("SELFPLAY_TEMPERATURE", 1.0))
# This share of the games starts from a line in assets/openings_suite.txt, picked by game number. Book plies are
# searched and recorded like any other. Without the book, about 98% of the games opened with Nf3.
USE_OPENING_BOOK    = env.get("USE_OPENING_BOOK", "1") == "1"
OPENING_BOOK_PROB   = float(env.get("OPENING_BOOK_PROB", 1.0))

# --- Training ---
MIN_TRAIN_ITERS        = int(env["MIN_TRAIN_ITERS"])
TRAIN_MIN_ITER         = int(env["TRAIN_MIN_ITER"])
TRAIN_WINDOW           = int(env.get("TRAIN_WINDOW", 50))    # train on the last N iterations of self-play
TRAIN_FROM_LINEAGE     = env["TRAIN_FROM_LINEAGE"] == "1"
TRAIN_EPOCHS           = int(env["TRAIN_EPOCHS"])
TRAIN_LR               = float(env["TRAIN_LR"])
TRAIN_BATCH_SIZE       = int(env.get("TRAIN_BATCH_SIZE", 2048))    # sized for 22 GB; 128 or less on a small GPU
TRAIN_DL_WORKERS       = int(env["TRAIN_DL_WORKERS"])
TRAIN_DL_PREFETCH      = int(env["TRAIN_DL_PREFETCH"])
TRAIN_CHUNK_POSITIONS  = int(env.get("TRAIN_CHUNK_POSITIONS", 3_000_000))    # most positions in RAM at once
MAX_TRAIN_POSITIONS    = int(env.get("MAX_TRAIN_POSITIONS", 4_500_000))
DRAW_MAX_POSITIONS     = int(env["DRAW_MAX_POSITIONS"])
MAX_POSITIONS_PER_GAME = int(env["MAX_POSITIONS_PER_GAME"])
# Free GPU memory to wait for before training. Unset: 8 GB, or 70% of a smaller GPU.
VRAM_DRAIN_TARGET_GB   = _optional("VRAM_DRAIN_TARGET_GB", float)

# --- Loss ---
VALUE_LOSS_WEIGHT     = float(env["VALUE_LOSS_WEIGHT"])
VALUE_TD_LAMBDA       = float(env["VALUE_TD_LAMBDA"])
VALUE_TD_DRAW         = float(env["VALUE_TD_DRAW"])
AUX_W_MAT             = float(env["AUX_W_MAT"])
AUX_W_PLIES           = float(env["AUX_W_PLIES"])
AUX_W_REPLY           = float(env["AUX_W_REPLY"])
KL_ANCHOR_BETA        = float(env["KL_ANCHOR_BETA"])
KL_ANCHOR_TO_CHAMPION = env["KL_ANCHOR_TO_CHAMPION"] == "1"
SWA_ENABLE            = env["SWA_ENABLE"] == "1"
SWA_DECAY             = float(env["SWA_DECAY"])

# --- Evaluation ---
SKIP_EVAL               = env.get("SKIP_EVAL", "0") == "1"     # self-play and training only
NO_PROMOTE              = env.get("NO_PROMOTE", "0") == "1"    # evaluate, but never replace the champion
PROBE_ON_ITER           = env["PROBE_ON_ITER"] == "1"
EVAL_SIMULATIONS        = int(env["EVAL_SIMULATIONS"])
EVAL_MAX_MOVES_PER_GAME = int(env["EVAL_MAX_MOVES_PER_GAME"])
EVAL_WORKERS            = int(env["EVAL_WORKERS"])
GAMES_PER_EVAL_WORKER   = int(env["GAMES_PER_EVAL_WORKER"])
ARENA_EARLY_STOP        = env["ARENA_EARLY_STOP"] == "1"
PROMOTION_WIN_RATE      = float(env["PROMOTION_WIN_RATE"])
# 1: promote the candidate if its Elo against Stockfish is at least the champion's. The arena is then only logged.
# 0: promote on the arena win rate.
STOCKFISH_GATE          = env.get("STOCKFISH_GATE", "0") == "1"
STOCKFISH_PATH          = env.get("STOCKFISH_PATH")    # must be Stockfish 16; scripts/build_stockfish.sh builds it
STOCKFISH_ELO           = int(env["STOCKFISH_ELO"])
STOCKFISH_GAMES         = int(env["STOCKFISH_GAMES"])
STOCKFISH_WORKERS       = int(env["STOCKFISH_WORKERS"])
STOCKFISH_EVERY_ITER    = env["STOCKFISH_EVERY_ITER"] == "1"
# Stockfish thinks for this many nodes per move, which is reproducible. 0: 0.1 seconds.
STOCKFISH_NODES         = int(env.get("STOCKFISH_NODES", 0))
# Time limit of a match, in seconds for each round of games (one per worker).
MATCH_DEADLINE_PER_GAME = int(env.get("MATCH_DEADLINE_PER_GAME", 1200))

# --- SIMS_DIAGNOSTIC=1: play the champion against itself at two search depths, then exit ---
SIMS_DIAGNOSTIC = env.get("SIMS_DIAGNOSTIC", "0") == "1"
SIMS_HIGH       = int(env.get("SIMS_HIGH", 2000))
SIMS_LOW        = int(env.get("SIMS_LOW", 800))
DIAG_GAMES      = int(env.get("DIAG_GAMES", 100))
