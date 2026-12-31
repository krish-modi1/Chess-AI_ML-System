"""Settings of the training pipeline. Every value can be overridden by an environment variable."""
import os

STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")

# Self-play "bank" farm: with SELFPLAY_FARM=1 every self-play game is written into one fixed dir
# iter_<FARM_BANK_ITER> (default 900) instead of the loop's iter_<iteration>. Lets a throwaway/AWS box
# mass-generate champion games straight into the bank dir the Vast trainer auto-consumes — no
# consolidate/relabel and no collision with the live run's iteration numbers. Push iter_900 as-is.
SELFPLAY_FARM = os.environ.get("SELFPLAY_FARM", "0") == "1"
FARM_BANK_ITER = int(os.environ.get("FARM_BANK_ITER", "900"))


# --- CUDA ---
CUDA_TIMEOUT_INFERENCE = float(os.environ.get("CUDA_TIMEOUT_INFERENCE", 0.02))
CUDA_STREAMS = int(os.environ.get("CUDA_STREAMS", 8))
CUDA_BATCH_SIZE = int(os.environ.get("CUDA_BATCH_SIZE", 4096))

# --- EXECUTION ---
ITERATIONS = int(os.environ.get("ITERATIONS", 1000))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 150))
WORKER_BATCH_SIZE = int(os.environ.get("WORKER_BATCH_SIZE", 320))
GAMES_PER_WORKER = int(os.environ.get("GAMES_PER_WORKER", 2))

# --- QUALITY ---
SIMULATIONS = int(os.environ.get("SIMULATIONS", 1600))
EVAL_SIMULATIONS = int(os.environ.get("EVAL_SIMULATIONS", 1600))

# --- KataGo-style decided-game playout (self-play only) ---
# When the root value has been lopsided (|P(win)-P(loss)| >= DECIDED_VALUE_THRESHOLD) for
# DECIDED_PATIENCE consecutive moves, cap simulations at REDUCED_SIMULATIONS for the rest of
# the game. The game is PLAYED TO COMPLETION (no resignation) so value labels stay honest —
# KataGo found resignation records positions incorrectly; reducing visits just finishes decided
# games cheaply. Set DECIDED_PATIENCE huge to disable.
DECIDED_VALUE_THRESHOLD = float(os.environ.get("DECIDED_VALUE_THRESHOLD", 0.9))
DECIDED_PATIENCE = int(os.environ.get("DECIDED_PATIENCE", 5))
REDUCED_SIMULATIONS = int(os.environ.get("REDUCED_SIMULATIONS", 100))

# --- Playout-cap randomization (KataGo §3.1; self-play only) ---
# When FULL_SEARCH_PROB > 0: each move does a FULL search (normal sims, Dirichlet on) with this
# probability and is RECORDED; otherwise a FAST search (FAST_SIMULATIONS, Dirichlet off) that is
# PLAYED but NOT recorded. Decouples value-data volume from policy-target quality. 0 = off (record
# every move = current behavior). See local/plans/upgrades-1-6.md.
FULL_SEARCH_PROB = float(os.environ.get("FULL_SEARCH_PROB", 0.0))
FAST_SIMULATIONS = int(os.environ.get("FAST_SIMULATIONS", 200))
# Opening exploration: sample the played move ∝ visits^(1/T) for the first TEMP_MOVES plies, then
# greedy. SELFPLAY_TEMPERATURE T<1 SHARPENS the sampling toward high-visit (good) moves — T=0.5 →
# visits^2, which cuts the τ=1 junk (tempo-wasting knight shuffles etc.) while keeping top-move
# diversity. TEMP_MOVES widens the window (AZ used ~30). Self-play only; arena/eval play greedy (T=0).
TEMP_MOVES = int(os.environ.get("TEMP_MOVES", 16))
SELFPLAY_TEMPERATURE = float(os.environ.get("SELFPLAY_TEMPERATURE", "1.0"))

# Forced opening book (self-play): games start from one of the sound, structurally-distinct openings
# in assets/openings_suite.txt, picked by global game id. Breaks
# the ~98%-g1f3 self-play collapse — temperature can't diversify a peaked policy, so we seed the
# opening externally and let the model play NATURALLY from each diverse start. Book plies are
# searched and recorded like any other position. All lines validated legal. USE_OPENING_BOOK=0 → off.
USE_OPENING_BOOK = os.environ.get("USE_OPENING_BOOK", "1") == "1"
# Fraction of games seeded from the forced book; the rest start from the standard position and play
# on-distribution (the net's own opening via τ=1 for TEMP_MOVES plies + root Dirichlet). 1.0 = the
# original always-book behavior. Lower it to mix in on-distribution games so the middle/endgame data
# matches what the net actually reaches in play — WATCH check_diversity.py for opening collapse.
OPENING_BOOK_PROB = float(os.environ.get("OPENING_BOOK_PROB", "1.0"))

# --- No-progress (dead-draw) cut (self-play only) ---
# The decided-game cut above only fires on WON positions (|value| high). Long DRAWN games have
# value ≈ 0 — no threshold catches them, so they grind full sims to MAX_MOVES. This cuts them:
# once a game passes NOPROGRESS_MIN_MOVES AND its root value has stayed within ±NOPROGRESS_VALUE_BAND
# for NOPROGRESS_PATIENCE consecutive moves (a shuffling stalemate), cap sims at REDUCED_SIMULATIONS
# for the rest. Game is still played to completion; MAX_MOVES_PER_GAME is unchanged.
NOPROGRESS_MIN_MOVES  = int(os.environ.get("NOPROGRESS_MIN_MOVES", 250))
NOPROGRESS_VALUE_BAND = float(os.environ.get("NOPROGRESS_VALUE_BAND", 0.2))
NOPROGRESS_PATIENCE   = int(os.environ.get("NOPROGRESS_PATIENCE", 30))

# --- EVALUATION CONFIG ---
EVAL_WORKERS = int(os.environ.get("EVAL_WORKERS", 10))
GAMES_PER_EVAL_WORKER = int(os.environ.get("GAMES_PER_EVAL_WORKER", 4))
STOCKFISH_GAMES = int(os.environ.get("STOCKFISH_GAMES", 20))
# Stockfish workers run a full Stockfish engine each (CPU-heavy), so decouple from arena's
# EVAL_WORKERS. Falls back to EVAL_WORKERS if unset.
STOCKFISH_WORKERS = int(os.environ.get("STOCKFISH_WORKERS", EVAL_WORKERS))
STOCKFISH_ELO = int(os.environ.get("STOCKFISH_ELO", 1320))
# Wall-clock budget PER GAME a worker has to play; the collection deadline is this × the busiest
# worker's game count. Replaces a flat 1800 s that was BOTH unscaled and too tight: at the live
# 150 workers × 2 games it truncated 300-game matches to ~263-272 and fed the partial PGN to
# BayesElo. 1200 s/game keeps the same shape but with headroom for the slow tail.
SF_EVAL_DEADLINE_PER_GAME = int(os.environ.get("SF_EVAL_DEADLINE_PER_GAME", 1200))
# Stockfish move budget: fixed NODES (reproducible across machines/versions) when >0, else the
# legacy wall-time (0.1s, CPU-dependent). Set to the A_low anchor (assets/anchors.json: 100000) so the
# loop's per-iter Elo lands on the SAME scale as the round-robin ladder. UCI_Elo limiting still
# applies on top (skill cap), so this just fixes the search budget reproducibly.
STOCKFISH_NODES = int(os.environ.get("STOCKFISH_NODES", "0"))
# Measure the CANDIDATE's Elo vs Stockfish EVERY iteration (not just on promotion) — an absolute-
# strength trend independent of the promotion gate, so we can see if the loop is climbing even when
# nothing promotes. Default on.
STOCKFISH_EVERY_ITER = os.environ.get("STOCKFISH_EVERY_ITER", "1") == "1"
# Skip Phase 3 (arena + Stockfish eval) entirely — for local self-play/train validation.
SKIP_EVAL = os.environ.get("SKIP_EVAL", "0") == "1"
# Run eval but NEVER overwrite best_model.pth (dry-run promotion) — for testing the eval phase
# without mutating the champion.
NO_PROMOTE = os.environ.get("NO_PROMOTE", "0") == "1"
# Arena promotion gate + early-stop. Once the full-arena outcome is mathematically decided —
# candidate can't reach the gate even winning every remaining game (reject), or has already
# clinched it even losing every remaining game (promote) — signal workers to stop so the saved L4
# time goes to self-play. Zero risk: both are hard bounds on the final win-rate. See
# local/plans/arena-early-stop.md.
PROMOTION_WIN_RATE = float(os.environ.get("PROMOTION_WIN_RATE", 0.55))
ARENA_EARLY_STOP = os.environ.get("ARENA_EARLY_STOP", "1") == "1"
# STOCKFISH-ANCHORED GATE: promote the candidate iff it scores >= the champion vs a NEUTRAL Stockfish
# opponent (paired A/B, same level/games), instead of the self-referential arena head-to-head. The
# SF-16 A/B (iter-91) proved the arena rejects candidates that are actually STRONGER vs Stockfish
# (cand 52% / champ 42% @ SF-2300) — the arena measures a style matchup, not strength, and had frozen
# the champion ~80 Elo too low for 30+ iters. With this ON, the arena still runs as a logged diagnostic
# but does NOT gate. Costs 2 Stockfish matches/iter (champ + cand). See tools/elo/sf_ab.sh.
STOCKFISH_GATE = os.environ.get("STOCKFISH_GATE", "0") == "1"
# Run the offline probes (probe_all + search_probe) automatically each iteration before the arena,
# logging the headline markers to metrics.json for a per-iteration trend. See
# local/plans/baked-in-probes.md.
PROBE_ON_ITER = os.environ.get("PROBE_ON_ITER", "1") == "1"

# --- RULES ---
MAX_MOVES_PER_GAME = int(os.environ.get("MAX_MOVES_PER_GAME", 800))
EVAL_MAX_MOVES_PER_GAME = int(os.environ.get("EVAL_MAX_MOVES_PER_GAME", 800))

# --- WORKER PACING ---
# Slow workers hold back fast ones: a worker won't start game N+1 until the
# slowest worker has completed at least game (N+1 - MAX_WORKER_LEAD).
MAX_WORKER_LEAD = int(os.environ.get("MAX_WORKER_LEAD", 5))

# Training
TRAIN_EPOCHS = int(os.environ.get("TRAIN_EPOCHS", 4))
TRAIN_WINDOW = int(os.environ.get("TRAIN_WINDOW", 50))   # train on the last 50 iterations' self-play data
# Train-from-lineage (AlphaZero continual): each iter builds on the latest candidate, not the frozen
# champion, so gains accumulate in the weights. Anchor stays pinned to a frozen pretrained snapshot.
TRAIN_FROM_LINEAGE = os.environ.get("TRAIN_FROM_LINEAGE", "0") == "1"
# TRAIN_BATCH_SIZE is sized for the 22 GB L4 (uses ~20 GB). Override low (e.g. 128) for
# small local GPUs — backprop activation memory across 20 blocks scales with batch size.
TRAIN_BATCH_SIZE = int(os.environ.get("TRAIN_BATCH_SIZE", 2048))
TRAIN_LR = float(os.environ.get("TRAIN_LR", 3e-4))   # gentler AdamW fine-tune from pretrained; fewer fp16 overflows
# Warmup: generate self-play only until this many iterations of data exist, then start training.
# Avoids overwriting the pretrained net on a tiny first-iteration window. 1 = train every iter.
MIN_TRAIN_ITERS = int(os.environ.get("MIN_TRAIN_ITERS", 1))
