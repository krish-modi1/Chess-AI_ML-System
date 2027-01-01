"""The training loop: self-play -> train -> evaluate -> promote -> next iteration.

    python3 -m chessai.pipeline.main

Settings come from the environment (chessai/config.py). A stopped run resumes at the phase after the last one it
finished.
"""
import contextlib
import multiprocessing as mp
import os
import time

import torch
import torch.multiprocessing
# 'file_descriptor' (PyTorch's Linux default) shares tensors via FILE DESCRIPTORS, not /dev/shm files.
# The previous 'file_system' override forced the WHOLE in-RAM training dataset into /dev/shm at
# DataLoader-worker spawn → it overran /dev/shm (iter-43 "No space left on device" crash) and leaks on
# worker churn. file_system was a redundant hedge for the iter-21 "too many open files" crash, which is
# already covered by the `ulimit -n 1048576` raise in train_vast.sh — so file_descriptor is safe here and
# ends the /dev/shm exhaustion entirely (RAM, not shm, is now the only data ceiling). [[selfplay-gpu-bottleneck]]
torch.multiprocessing.set_sharing_strategy('file_descriptor')

from chessai.config import (
    ITERATION_TIMEOUT, ITERATIONS, MIN_TRAIN_ITERS, NUM_WORKERS, SIMS_DIAGNOSTIC, SIMULATIONS, SKIP_EVAL,
    START_ITERATION, WORKER_BATCH_SIZE)
from chessai.evaluation.match import require_stockfish
from chessai.evaluation.phase import evaluate_candidate, record_evaluation
from chessai.evaluation.sims_diagnostic import run_sims_diagnostic
from chessai.model.checkpoints import _promote_best, require_champion
from chessai.pipeline.machine import machine_report
from chessai.pipeline.metrics_logger import MetricsLogger
from chessai.pipeline.run_state import PHASES, newest_iteration, resume_point, save_phase
from chessai.selfplay.phase import run_self_play_phase
from chessai.training.phase import run_training_phase
from chessai.utils.paths import BEST_MODEL, DATA_DIR, MODEL_DIR, RUN_STATE_FILE
from chessai.utils.process import GracefulKiller, TimeoutHandler, cleanup_memory, setup_child_logging


class StopRequested(Exception):
    """SIGTERM or SIGINT arrived; leave the loop. Finished phases are already saved."""


def stop_if_requested(killer, when):
    if killer.kill_now:
        print(f"\n[Main] ⚠️  Kill signal received {when}")
        print("[Main] Exiting. The next start resumes after the last completed phase.")
        raise StopRequested


@contextlib.contextmanager
def stage(it, number, name, killer):
    """Announce and time one phase. If it fails after a kill signal, stop quietly instead of crashing."""
    print(f"\n{'='*60}")
    print(f"ITERATION {it} - PHASE {number}: {name}")
    print(f"{'='*60}")
    start = time.time()
    try:
        yield
    except Exception as e:
        print(f"\n❌ ITERATION {it} - PHASE {number} FAILED: {e}")
        stop_if_requested(killer, f"during Phase {number}")
        raise
    print(f"✅ ITERATION {it} - PHASE {number} COMPLETE")
    print(f"⏱️  ITER {it} {name.lower()} took {duration(time.time() - start)}")


def duration(secs):
    h, rem = divmod(secs, 3600); m, s = divmod(rem, 60)
    return f"{int(h)}h {int(m)}m {s:.0f}s" if h >= 1 else f"{int(m)}m {s:.0f}s"


def run_iteration(it, start_phase, losses, killer):
    """One full iteration, from start_phase on (1 self-play, 2 training, 3 evaluation).
    losses: (policy, value, details) of a training phase that finished before a restart."""
    if start_phase <= 1:
        with stage(it, 1, "SELF-PLAY", killer):
            run_self_play_phase(it)
        save_phase(it, "self_play")
        stop_if_requested(killer, "AFTER Phase 1")

    if it < MIN_TRAIN_ITERS:
        # Warmup: champion unchanged; just keep generating self-play to fill the replay window.
        print(f"\n⏭  ITERATION {it} - WARMUP: {it}/{MIN_TRAIN_ITERS} data iters — self-play only, skipping training+eval")
        save_phase(it, "eval")
        return

    if start_phase <= 2:
        with stage(it, 2, "TRAINING", killer):
            losses = run_training_phase(it)
            print(f"Policy Loss: {losses[0]:.4f}, Value Loss: {losses[1]:.4f}")
        # Persist the losses with the phase checkpoint so a restart that resumes directly
        # into eval logs the REAL training losses (not the 0.0 defaults).
        save_phase(it, "training", extra=dict(zip(("p_loss", "v_loss", "train_metrics"), losses)))
        stop_if_requested(killer, "AFTER Phase 2")

    if SKIP_EVAL:
        print(f"\nITERATION {it} - PHASE 3: EVALUATION SKIPPED (SKIP_EVAL=1)")
    else:
        with stage(it, 3, "EVALUATION", killer):
            report_id = machine_report()    # first, while the CPU is idle
            evaluation = evaluate_candidate(it)
            evaluation["markers"] = {**(evaluation["markers"] or {}), "machine_report": report_id}
            if evaluation["promote"]:
                _promote_best()
            record_evaluation(it, evaluation, MetricsLogger(), *losses)
    save_phase(it, "eval")


def main():
    setup_child_logging()
    mp.set_start_method('spawn', force=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── Search-saturation diagnostic (SIMS_DIAGNOSTIC=1) ──────────────────────────────────────
    # Does deeper MCTS actually play STRONGER for the current champion? Play champion @ HIGH sims
    # vs the SAME champion @ LOW sims (color-balanced, greedy), then EXIT — touches no model file
    # and never enters the training loop. HIGH ≈ 50% → search SATURATED (the ceiling is the value
    # function, not depth; dropping self-play sims 2000→800 costs ~nothing). HIGH ≫ 55% → depth
    # buys real strength (dropping sims sacrifices it). On the box (foreground, NOT --background):
    #   SIMS_DIAGNOSTIC=1 SIMS_HIGH=2000 SIMS_LOW=800 DIAG_GAMES=100 scripts/train_vast.sh
    if SIMS_DIAGNOSTIC:
        require_champion(new_run=False)
        run_sims_diagnostic()
        return

    if not SKIP_EVAL:
        require_stockfish()    # now, not after hours of self-play

    start_iter, start_phase, saved, reason = resume_point(DATA_DIR, RUN_STATE_FILE, START_ITERATION)
    require_champion(new_run=(start_iter == 1 and newest_iteration(DATA_DIR) == 0))
    if start_phase == 1:
        # So that a stop during this self-play resumes the same iteration, not the one after it.
        save_phase(start_iter - 1, "eval")

    # Per-iteration deadlock guard (SIGALRM), reset after each iteration completes. The default,
    # 48h, gives margin over a worst-case long iteration while still catching a genuine hang.
    timeout_handler = TimeoutHandler(timeout_seconds=ITERATION_TIMEOUT)
    timeout_handler.start()
    print(f"⏱️ Deadlock timeout: {timeout_handler.timeout_seconds/3600:.0f}h per iteration")

    print("=" * 60)
    print("STARTING RUN")
    print(f"Starting at iteration {start_iter}, phase {start_phase} ({PHASES[start_phase - 1]}): {reason}. "
          f"Champion: {BEST_MODEL}")
    print(f"Data: {DATA_DIR} | Models: {MODEL_DIR}")
    print(f"Workers: {NUM_WORKERS} | Sims: {SIMULATIONS} | Batch: {WORKER_BATCH_SIZE}")
    print("=" * 60)
    machine_report()
    losses = (float(saved.get("p_loss") or 0.0), float(saved.get("v_loss") or 0.0), saved.get("train_metrics") or {})

    killer = GracefulKiller()
    try:
        for it in range(start_iter, ITERATIONS + 1):
            stop_if_requested(killer, "BEFORE iteration start")
            iter_start = time.time()
            # Only the first (resumed) iteration may start mid-way.
            run_iteration(it, start_phase if it == start_iter else 1, losses, killer)
            print(f"\n{'='*60}")
            print(f"✅ ITERATION {it} COMPLETE: {duration(time.time() - iter_start)}")
            print(f"{'='*60}\n")
            timeout_handler.reset()
    except StopRequested:
        pass
    except KeyboardInterrupt:
        print("\n\n[Main] ❌ USER INTERRUPTED - EXITING")
    except Exception as e:
        print(f"\n\n[Main] ❌ FATAL ERROR: {e}")
        raise
    finally:
        print("\n[Main] Cleanup: Closing threads and processes...")
        cleanup_memory()
        print("[Main] ✅ Shutdown complete")


if __name__ == "__main__":
    main()
