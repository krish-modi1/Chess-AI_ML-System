"""Runs an InferenceServer in its own process: start, stop, and the process body."""
import multiprocessing as mp
import os
import threading
import time

import torch

from chessai.inference.inference_server import InferenceServer
from chessai.utils.process import cleanup_memory, queue_monitor_thread, setup_child_logging


def _start_inference_server(model_path, n_workers, worker_batch, cuda_batch, streams, timeout):
    """Start an InferenceServer (own process) hosting `model_path`, with SHM buffers + per-worker
    queues — same batched-GPU path self-play uses. Returns (server, proc, worker_queues, shm tuple)."""
    shm_inp = torch.empty((n_workers, worker_batch, 120, 8, 8), dtype=torch.float32).share_memory_()
    shm_pol = torch.empty((n_workers, worker_batch, 4672), dtype=torch.float32).share_memory_()
    shm_val = torch.empty((n_workers, worker_batch, 3), dtype=torch.float32).share_memory_()
    server = InferenceServer(model_path, batch_size=cuda_batch, timeout=timeout, streams=streams,
                             shm_inp=shm_inp, shm_pol=shm_pol, shm_val=shm_val)
    wq = [server.register_worker(i) for i in range(n_workers)]
    sp = mp.Process(target=run_server_wrapper, args=(server,))
    sp.start()
    time.sleep(5)  # server CUDA init + model load
    return server, sp, wq, (shm_inp, shm_pol, shm_val)


def _stop_inference_server(server, sp):
    """STOP the server and free its VRAM before the next phase/server."""
    if sp.is_alive():
        try:
            server.input_queue.put("STOP")
            sp.join(timeout=10)
        except Exception:
            pass
    if sp.is_alive():
        print("⚠️ Server did not stop gracefully. Force killing...")
        sp.terminate(); sp.join(timeout=5)
        if sp.is_alive():
            sp.kill(); sp.join()
    cleanup_memory()


def run_server_wrapper(server):
    setup_child_logging()
    if hasattr(os, 'sched_setaffinity'):
        try:
            available = sorted(os.sched_getaffinity(0))
            # Pin the server to the RESERVED top cores — dedicated, since workers are confined to
            # [0 .. total-reserve-1] (see run_worker_batch). This keeps the GPU-feeding server off
            # the contended worker cores. Fall back to the last 4 when no cores are reserved.
            reserve = int(os.environ.get("RESERVED_CORES", 0))
            n = reserve if reserve > 0 else min(4, len(available))
            server_cpus = set(available[-n:]) if available else set()
            if server_cpus:
                os.sched_setaffinity(0, server_cpus)
        except Exception:
            pass  # CPU affinity is optional; ignore if not supported
        
    monitor = threading.Thread(target=queue_monitor_thread, args=(server.input_queue,))
    monitor.daemon = True 
    monitor.start()
    server.loop()
