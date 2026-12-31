"""The self-play stage: one inference server and many workers, all playing the current champion."""
import multiprocessing as mp
import os
import threading
import time

import torch

from chessai.config import (
    CUDA_BATCH_SIZE, CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE, GAMES_PER_WORKER, NUM_WORKERS, WORKER_BATCH_SIZE)
from chessai.inference.inference_server import InferenceServer
from chessai.inference.server_process import run_server_wrapper
from chessai.selfplay.worker import run_worker_batch
from chessai.utils.paths import BEST_MODEL
from chessai.utils.process import cleanup_memory


def run_self_play_phase(iteration):
    print(f"\n=== ITERATION {iteration}: SELF-PLAY PHASE (Batched MCTS) ===")
    cleanup_memory() # Clear RAM before starting
    
    # Shared-memory transport buffers (allocated ONCE in the main process before spawn; torch's
    # reducer pickles only the shm handle when passed via Process args). Per-worker slots sized
    # to WORKER_BATCH_SIZE leaves. ~26 MB total at 64×8.
    shm_inp = torch.empty((NUM_WORKERS, WORKER_BATCH_SIZE, 120, 8, 8), dtype=torch.float32).share_memory_()
    shm_pol = torch.empty((NUM_WORKERS, WORKER_BATCH_SIZE, 4672), dtype=torch.float32).share_memory_()
    shm_val = torch.empty((NUM_WORKERS, WORKER_BATCH_SIZE, 3), dtype=torch.float32).share_memory_()
    print(f"SHM transport: buffers inp/pol/val for {NUM_WORKERS}×{WORKER_BATCH_SIZE} slots")

    server = InferenceServer(BEST_MODEL, batch_size=CUDA_BATCH_SIZE, timeout=CUDA_TIMEOUT_INFERENCE, streams=CUDA_STREAMS,
                             shm_inp=shm_inp, shm_pol=shm_pol, shm_val=shm_val)
    worker_queues = [server.register_worker(i) for i in range(NUM_WORKERS)]
    
    server_process = mp.Process(target=run_server_wrapper, args=(server,))
    server_process.start()
    time.sleep(5) 
    
    # Start queue monitor to detect stalls
    def monitor_queues(input_q, interval=30):
        """Monitor queue sizes and detect stuck situations"""
        last_size = 0
        stall_count = 0
        
        while server_process.is_alive():
            current_size = input_q.qsize()
            
            # If queue size hasn't changed in 3 checks (90 seconds), likely stuck
            if current_size == last_size and current_size > 0:
                stall_count += 1
                if stall_count >= 3:
                    print(f"⚠️ QUEUE STALL DETECTED: {current_size} requests stuck for ~90s")
            else:
                stall_count = 0
            
            last_size = current_size
            time.sleep(interval)
    
    monitor_thread = threading.Thread(
        target=monitor_queues,
        args=(server.input_queue,),
        daemon=True
    )
    monitor_thread.start()

    games_counter = mp.Array('i', [0] * NUM_WORKERS)

    workers = []
    for i in range(NUM_WORKERS):
        p = mp.Process(target=run_worker_batch,
                       args=(i, server.input_queue, worker_queues[i], GAMES_PER_WORKER, iteration, games_counter,
                             shm_inp, shm_pol, shm_val))
        p.start()
        workers.append(p)
        
    # ACTIVE MONITORING LOOP
    try:
        while True:
            # 1. Check if Server is alive
            if not server_process.is_alive():
                # The inference server self-kills after SERVER_DEADLOCK_TIMEOUT with no batches.
                # In practice this fires at iteration WINDDOWN: a straggler worker hangs (every
                # other worker is done and its games are already saved as npz), the server idles
                # and trips its own deadlock guard. Previously we re-raised here → the whole
                # process crashed and had to be restarted by hand, redoing the entire phase.
                # Instead: salvage the games already on disk and advance to training, UNLESS so
                # few games completed that this was a genuine early failure (then re-raise).
                done_games = sum(games_counter[:])
                expected = NUM_WORKERS * GAMES_PER_WORKER
                grace = float(os.environ.get("SELFPLAY_DEADLOCK_GRACE", 0.5))
                if done_games >= grace * expected:
                    print(f"⚠️ Inference server stopped (deadlock at winddown) with "
                          f"{done_games}/{expected} games done (≥{grace:.0%}). "
                          f"Salvaging completed games and advancing to training.")
                    break
                print(f"🚨 CRITICAL: Inference Server died with only {done_games}/{expected} "
                      f"games — treating as a real failure.")
                raise RuntimeError("Inference Server died during self-play.")
            
            # 2. Check if Workers are done
            alive_workers = [p for p in workers if p.is_alive()]
            if not alive_workers:
                print("✅ All workers finished successfully.")
                break
            
            # 3. Sleep to prevent CPU burn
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
        
        # Stop Server
        if server_process.is_alive():
            server.input_queue.put("STOP")
            server_process.join(timeout=10)
            if server_process.is_alive():
                print("⚠️ Server did not stop gracefully. Force killing...")
                server_process.terminate()
                server_process.join(timeout=5)
                if server_process.is_alive():
                    server_process.kill()
                    server_process.join()
