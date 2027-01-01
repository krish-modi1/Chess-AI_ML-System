import torch
import torch.multiprocessing as mp
import time
import threading
import concurrent.futures
import queue

from chessai.config import SERVER_DEADLOCK_TIMEOUT
from chessai.model.cnn import ChessCNN


class InferenceServerError(RuntimeError):
    """The server failed, or did not answer in time. The search cannot go on."""


class InferenceServer:
    def __init__(self, model_path, shm_inp, shm_pol, shm_val, batch_size=512, timeout=0.1, streams=4):
        self.model_path = model_path
        self.batch_size = batch_size
        self.timeout = timeout
        self.num_streams = streams

        # Shared-memory transport: bulk leaf/result tensors live in these per-worker-slotted
        # buffers (NUM_WORKERS, WORKER_BATCH_SIZE, ...). The queues carry only tiny
        # (worker_id, N) control signals.
        self.shm_inp = shm_inp
        self.shm_pol = shm_pol
        self.shm_val = shm_val

        self.input_queue = mp.Queue()
        self.output_queues = {}
        self.batches_done = mp.Value('q', 0)    # read by the self-play watchdog

    def register_worker(self, worker_id):
        self.output_queues[worker_id] = mp.Queue()
        return self.output_queues[worker_id]

    def process_batch(self, batch_data, stream_idx, model, device):
        if not batch_data: return
        with self.stage_locks[stream_idx]:
            self._process_batch_locked(batch_data, stream_idx, model, device)

    def _process_batch_locked(self, batch_data, stream_idx, model, device):
        stream = self.streams[stream_idx]

        # batch_data is a list of (worker_id, N). Gather each worker's N leaves from its
        # shared input slot into this stream's pinned staging buffer (one contiguous H2D),
        # run the model, then scatter raw logits back into the shared output slots and
        # signal each worker with a tiny (N,) tuple. Each worker_id appears at most once
        # per in-flight batch (single-outstanding-request invariant), and the caller holds
        # this stream's lock, so no other batch can touch stages[stream_idx] concurrently.
        stage = self.stages[stream_idx]
        cursor = 0
        for wid, n in batch_data:
            stage[cursor:cursor + n] = self.shm_inp[wid, :n]
            cursor += n
        total = cursor

        with torch.cuda.stream(stream):
            mega_gpu = stage[:total].to(device, non_blocking=True)
            with torch.no_grad():
                pol_gpu, val_gpu = model(mega_gpu)
            del mega_gpu
        # `stream` is a NON-default stream; the model ran on it. `.cpu()` below syncs the
        # DEFAULT stream, NOT `stream`, so without this it can copy BEFORE the compute finishes
        # → ~5% non-deterministic / wrong leaf evals (verified: self-inconsistent reads). Wait
        # for the producing stream first.
        stream.synchronize()
        pol = pol_gpu.cpu()
        val = val_gpu.cpu()
        del pol_gpu, val_gpu

        cursor = 0
        for wid, n in batch_data:
            self.shm_pol[wid, :n] = pol[cursor:cursor + n]
            self.shm_val[wid, :n] = val[cursor:cursor + n]
            cursor += n
            self.output_queues[wid].put((n,))
        with self.batches_done.get_lock():
            self.batches_done.value += 1

    def loop(self):
        """Serve until "STOP". An error reaches every worker, which would otherwise wait for its reply, and ends
        this process with an error code."""
        try:
            self._serve()
        except Exception as e:
            print(f"[InferenceServer] ❌ failed: {e!r}", flush=True)
            for q in self.output_queues.values():
                q.put(InferenceServerError(f"the inference server failed: {e!r}"))
            raise

    def _serve(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ChessCNN().to(self.device)
        self.streams = [torch.cuda.Stream() for _ in range(self.num_streams)]
        self.current_stream_idx = 0

        # One pinned staging buffer per stream, plus a lock per stream. The buffer alone is NOT
        # enough: stream_idx is assigned round-robin at SUBMIT time but the ThreadPoolExecutor
        # completes out of order, so batch k+num_streams (same stream) could start writing stages[i]
        # while batch k's non_blocking H2D *out of that same pinned buffer* was still in flight —
        # silently corrupted leaf inputs, the same failure class as the 2026-06-19 stream-sync bug.
        # The lock is held across the whole of process_batch, which ends at stream.synchronize().
        # ponytail: one lock per stream; if two batches per stream ever need to overlap, use a
        # CUDA event recorded after the H2D instead.
        self.stage_locks = [threading.Lock() for _ in range(self.num_streams)]
        assert self.shm_inp.is_shared(), "shm_inp not in shared memory — check Process args"
        slot = self.shm_inp.shape[1]
        cap = self.batch_size + slot
        pin = (self.device.type == "cuda")   # pinning only helps (and only works) with CUDA
        self.stages = [torch.empty((cap, 120, 8, 8), dtype=torch.float32, pin_memory=pin)
                       for _ in range(self.num_streams)]
        
        print(f"Server: Loading model from {self.model_path}")
        # weights_only=False: these are the engine's OWN trusted checkpoints (self-generated), and
        # they carry non-tensor metadata (e.g. numpy scalars in optimizer/scheduler state). Matches
        # every other load site in the codebase; weights_only=True crashes on those globals.
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
        if any(k.startswith('_orig_mod.') for k in state):
            state = {k.removeprefix('_orig_mod.'): v for k, v in state.items()}
        # strict=False: a pre-aux champion checkpoint lacks the aux-head keys; inference only
        # reads policy+value, so random-init aux heads are harmless. (See auxiliary-targets plan.)
        model.load_state_dict(state, strict=False)
        model.eval()
        
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_streams)
        print(f"Server Ready: Batch={self.batch_size}, Timeout={self.timeout}s, Streams={self.num_streams}, Device={self.device}")

        last_successful_batch_time = time.time()
        # Self-kill if the server processes NO batch for this long (a real hang). With heavy
        # worker oversubscription the server is busier, not idle, so this won't fire in normal
        # operation; env-tunable in case startup/wind-down windows ever need more slack.
        pending_futures = []
        batches_since_cache_clear = 0

        while True:
            batch_data = []
            current_time = time.time()

            if current_time - last_successful_batch_time > SERVER_DEADLOCK_TIMEOUT:
                print(f"🚨 DEADLOCK DETECTED: No batch processed in {SERVER_DEADLOCK_TIMEOUT}s")
                return

            # Raise the error of a failed batch (GPU out of memory, for example). On every pass, also without
            # a new batch: if all workers wait for the failed one, no new batch ever comes.
            for f in [f for f in pending_futures if f.done()]:
                f.result()
                pending_futures.remove(f)

            current_batch_count = 0
            start_time = time.time()

            while current_batch_count < self.batch_size:
                try:
                    item = self.input_queue.get(timeout=0.01)
                    if item == "STOP":
                        if batch_data:
                            executor.submit(self.process_batch, batch_data, self.current_stream_idx, model, self.device)
                        executor.shutdown(wait=True)
                        return

                    # item is (worker_id, N) — N leaves already written to shm_inp[wid].
                    batch_data.append(item)
                    current_batch_count += item[1]

                except queue.Empty:
                    pass

                if time.time() - start_time > self.timeout:
                    break

            if batch_data:
                stream_idx = self.current_stream_idx
                self.current_stream_idx = (self.current_stream_idx + 1) % self.num_streams
                fut = executor.submit(self.process_batch, batch_data, stream_idx, model, self.device)
                pending_futures.append(fut)

                last_successful_batch_time = time.time()
                batches_since_cache_clear += 1

                # Periodically free CUDA allocator cache
                if batches_since_cache_clear >= 200:
                    torch.cuda.empty_cache()
                    batches_since_cache_clear = 0