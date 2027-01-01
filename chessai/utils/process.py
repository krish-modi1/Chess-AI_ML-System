"""Process plumbing shared by every phase: logging, shutdown signals, the iteration timeout, memory."""
import faulthandler
import gc
import os
import signal
import sys
import time

import torch

from chessai.utils.paths import LOG_FILE


class TimeoutHandler:
    """Handle process timeouts to prevent deadlocks"""
    def __init__(self, timeout_seconds=9000):
        self.timeout_seconds = timeout_seconds
        self.start_time = None
    
    def start(self):
        self.start_time = time.time()
        signal.signal(signal.SIGALRM, self._timeout_handler)
        signal.alarm(self.timeout_seconds)
    
    def _timeout_handler(self, signum, frame):
        elapsed = int(time.time() - self.start_time)
        print(f"⚠️ TIMEOUT: No progress in {self.timeout_seconds}s ({elapsed}s elapsed)")
        print("⚠️ Likely deadlock detected. Shutting down gracefully...")
        sys.exit(1)
    
    def reset(self):
        """Reset timeout (call when iteration completes)"""
        if self.start_time:
            signal.alarm(self.timeout_seconds)


class GracefulKiller:
    """Catches SIGTERM/SIGINT signals for graceful cloud shutdown"""
    def __init__(self):
        self.kill_now = False
        signal.signal(signal.SIGINT, self.exit_gracefully)
        signal.signal(signal.SIGTERM, self.exit_gracefully)

    def exit_gracefully(self, signum, frame):
        print("\n\n[Cloud Run] Received termination signal. Finishing current step...")
        self.kill_now = True


class Logger(object):
    def __init__(self):
        self.terminal = sys.stdout
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        self.log = open(LOG_FILE, "a", buffering=1, encoding='utf-8')
    def write(self, message):
        try:
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()
        except Exception:
            pass  # Ignore I/O errors to prevent logging from crashing the application 
    def flush(self):
        try:
            self.terminal.flush()
            self.log.flush()
        except Exception:
            pass  # Ignore I/O errors to prevent logging from crashing the application


def setup_child_logging():
    sys.stdout = Logger()
    # `kill -USR1 PID` writes to the log what every thread of the process is doing. The self-play watchdog uses it.
    faulthandler.register(signal.SIGUSR1, file=sys.stdout.log)
    # Pin this process to 1 CPU thread. We parallelise across worker PROCESSES; letting each also
    # spin up a torch/MKL intra-op thread pool (≈cores per process) thrashes the box (load ~570 on
    # 32 vCPUs). Belt-and-suspenders to the OMP_NUM_THREADS=1 env in base.env.
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def queue_monitor_thread(queue):
    while True:
        try:
            size = queue.qsize()
            if size > 500: 
                print(f"   [Server Monitor] High Load: {size} requests pending")
            time.sleep(2.0)
        except: break


def cleanup_memory():
    """Forces garbage collection and clears CUDA cache to prevent OOM"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
