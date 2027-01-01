"""The self-play stage: one inference server and many workers, all playing the current champion."""
import multiprocessing as mp
import os
import signal
import time

from chessai.config import (
    CUDA_BATCH_SIZE, CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE, GAMES_PER_WORKER, NUM_WORKERS, SELFPLAY_DEADLOCK_GRACE,
    SELFPLAY_STALL_MINUTES, WORKER_BATCH_SIZE)
from chessai.inference.server_process import _start_inference_server, _stop_inference_server
from chessai.selfplay.worker import run_worker_batch
from chessai.utils.paths import BEST_MODEL
from chessai.utils.process import cleanup_memory


def log_what_everyone_does(server, server_process, workers, games_counter):
    """Write the state and the current Python stack of the server and of every worker to the log."""
    print(f"The server processed {server.batches_done.value} batches; {server.input_queue.qsize()} requests wait.")
    names = ["Server"] + [f"Worker {i} ({done}/{GAMES_PER_WORKER} games done)" for i, done in enumerate(games_counter)]
    for name, p in zip(names, [server_process] + workers):
        print(f"--- {name}: {'running' if p.is_alive() else f'exit code {p.exitcode}'}")
        if p.is_alive():
            os.kill(p.pid, signal.SIGUSR1)    # setup_child_logging() makes this print the stack
            time.sleep(0.05)                  # so that the stacks do not mix in the log


def run_self_play_phase(iteration):
    print(f"\n=== ITERATION {iteration}: SELF-PLAY PHASE (Batched MCTS) ===")
    cleanup_memory() # Clear RAM before starting
    
    print(f"SHM transport: buffers inp/pol/val for {NUM_WORKERS}×{WORKER_BATCH_SIZE} slots")
    server, server_process, worker_queues, (shm_inp, shm_pol, shm_val) = _start_inference_server(
        BEST_MODEL, NUM_WORKERS, WORKER_BATCH_SIZE, CUDA_BATCH_SIZE, CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE)

    games_counter = mp.Array('i', [0] * NUM_WORKERS)

    workers = []
    for i in range(NUM_WORKERS):
        p = mp.Process(target=run_worker_batch,
                       args=(i, server.input_queue, worker_queues[i], GAMES_PER_WORKER, iteration, games_counter,
                             shm_inp, shm_pol, shm_val))
        p.start()
        workers.append(p)
        
    # ACTIVE MONITORING LOOP
    progress, progress_time = None, time.time()
    try:
        while True:
            # 1. A failed server or worker: stop the run. The error itself is in the log, above.
            if server_process.exitcode:
                raise RuntimeError(f"The inference server failed (exit code {server_process.exitcode}).")
            failed = [i for i, p in enumerate(workers) if (p.exitcode or 0) > 0]
            if failed:
                log_what_everyone_does(server, server_process, workers, games_counter)
                raise RuntimeError(f"Self-play workers {failed} failed.")

            # 2. The server stops itself after SERVER_DEADLOCK_TIMEOUT without a batch. In practice that is
            # one worker hanging in its last games, so use the games already on disk, unless they are few.
            if not server_process.is_alive():
                log_what_everyone_does(server, server_process, workers, games_counter)
                done_games = sum(games_counter[:])
                expected = NUM_WORKERS * GAMES_PER_WORKER
                if done_games >= SELFPLAY_DEADLOCK_GRACE * expected:
                    print(f"⚠️ Inference server stopped (deadlock at winddown) with "
                          f"{done_games}/{expected} games done (≥{SELFPLAY_DEADLOCK_GRACE:.0%}). "
                          f"Salvaging completed games and advancing to training.")
                    break
                raise RuntimeError(f"The inference server got no work, with only {done_games}/{expected} games done.")

            # 3. Check if Workers are done
            if not any(p.is_alive() for p in workers):
                killed = [i for i, p in enumerate(workers) if p.exitcode]
                print(f"⚠️ Workers {killed} were killed by a signal; the others finished." if killed
                      else "✅ All workers finished successfully.")
                break

            # 4. The watchdog
            now = (sum(games_counter[:]), server.batches_done.value)
            if now != progress:
                progress, progress_time = now, time.time()
            elif time.time() - progress_time > SELFPLAY_STALL_MINUTES * 60:
                log_what_everyone_does(server, server_process, workers, games_counter)
                raise RuntimeError(f"No game finished and no batch was processed for {SELFPLAY_STALL_MINUTES:g} "
                                   f"minutes. The log shows what each process was doing.")

            # 5. Sleep to prevent CPU burn
            time.sleep(2)
            
    except Exception as e:
        print(f"❌ Exception in Phase 1 Loop: {e}")
        for p in workers:
            if p.is_alive():
                p.terminate()
        if server_process.is_alive():
            server_process.terminate()
        raise e
        
    finally:
        print("🧹 Cleaning up Phase 1 processes...")
        
        # Kill any straggler workers — escalate terminate → kill so a worker hung in a native
        # MCTS/SHM call (the usual deadlock culprit) can't survive into the training phase
        # holding cores/SHM.
        for p in workers:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join()
        
        _stop_inference_server(server, server_process)
