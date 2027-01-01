"""
Python side of the C++ MCTS engine. C++ runs selection, expansion and backup; for each batch of
leaves it calls back into Python, which evaluates them on the network: through the shared
InferenceServer (search) or directly on a model (search_direct).
"""

import numpy as np
import torch
import queue

# Max wait for ONE inference round-trip (not per-move). Individual calls stay fast even with
# heavy worker oversubscription — the server clears all pending workers in ~1 batch — so 300s
# only ever fires on a genuinely dead/hung server. Env-tunable for safety under unusual load.
from chessai.config import INFERENCE_TIMEOUT_MS

from chessai import mcts_engine_cpp
from chessai.inference.inference_server import InferenceServerError
from chessai.model.cnn import wdl_to_scalar


def cpp_board(board):
    """The C++ ChessBoard of a chess.Board. Replays its moves from the position it started from, because history and
    repetitions are not in a FEN."""
    result = mcts_engine_cpp.ChessBoard(board.root().fen(en_passant="fen"))
    for move in board.move_stack:
        result.push(move.uci())
    return result


class MCTSWorker:
    """
    MCTS Worker using C++ backend with callback-based batched inference.

    Python → C++ search(root_state, root_policy, callback)
                  ├─► C++ selection (tree traversal)
                  ├─► callback(leaf_states) → Python batches to the GPU server → (policies, values)
                  └─► C++ expansion & backup
    """

    def __init__(self, worker_id, input_queue, output_queue, simulations=800, batch_size=8, seed=0,
                 shm_inp=None, shm_pol=None, shm_val=None):
        """
        Initialize MCTSWorker with C++ backend.

        Args:
            worker_id: Unique ID for this worker (for queue routing)
            input_queue: Queue to send inference requests to GPU server
            output_queue: Queue to receive inference results from GPU server
            simulations: Total number of MCTS simulations
            batch_size: Number of leaves to evaluate per iteration
            seed: Random seed for exploration diversity
            shm_inp/shm_pol/shm_val: shared-memory transport buffers
                (NUM_WORKERS, WORKER_BATCH_SIZE, …). Leaf/result tensors are exchanged via
                this worker's per-id slot; only (worker_id, N) signals go through the queues.
                Required by search(); search_direct() needs neither buffers nor queues.
        """
        self.worker_id = worker_id
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.simulations = simulations
        self.batch_size = batch_size
        self.seed = seed

        # Per-worker shared-memory views (this worker only ever touches row `worker_id`).
        if shm_inp is not None:
            assert shm_inp.is_shared(), "shm_inp not shared — check Process args under spawn"
            self._inp_view = shm_inp[worker_id]   # (WORKER_BATCH_SIZE, 120, 8, 8)
            self._pol_view = shm_pol[worker_id]   # (WORKER_BATCH_SIZE, 4672)
            self._val_view = shm_val[worker_id]   # (WORKER_BATCH_SIZE, 3)

        # Root NN value (P(win)-P(loss), side-to-move POV, in [-1,1]) from the most recent
        # search(). Sim-independent (computed from the single root inference), so it stays a
        # reliable "is this position decided?" signal even when simulations are reduced.
        self.last_root_value = 0.0
        # Post-search backed-up root Q (STM-relative), refreshed each search() — the TD target.
        self.last_search_value = 0.0

        # Create C++ MCTS engine instance
        self.mcts_engine = mcts_engine_cpp.MCTSEngine(simulations, batch_size)

    # ═══════════════════════════════════════════════════════════════════════════
    # NON-BLOCKING QUEUE POLLING
    # ═══════════════════════════════════════════════════════════════════════════

    def _get_inference_result(self, timeout_ms=INFERENCE_TIMEOUT_MS):
        """Block for this worker's inference reply. Raises InferenceServerError if the server failed or is silent."""
        try:
            reply = self.output_queue.get(timeout=timeout_ms / 1000.0)
        except queue.Empty:
            raise InferenceServerError(f"[Worker {self.worker_id}] No inference response in {timeout_ms}ms")
        self._raise_if_failed(reply)

    def _raise_if_failed(self, reply):
        if isinstance(reply, InferenceServerError):
            self.output_queue.put(reply)    # the server is gone, so the next request must fail as well
            raise reply

    def _flush_output_queue(self):
        """Discard any stale result still in the queue (e.g. a late arrival from a previously
        timed-out request). Called before issuing a new request so the single-outstanding-request
        invariant can't desync the SHM slot ↔ response pairing after a timeout."""
        try:
            while True:
                self._raise_if_failed(self.output_queue.get_nowait())
        except queue.Empty:
            pass

    # ═══════════════════════════════════════════════════════════════════════════
    # INFERENCE CALLBACK - Called by C++ during MCTS search
    # ═══════════════════════════════════════════════════════════════════════════

    def _batch_inference_callback(self, leaf_states):
        """
        Called by C++ with a batch of leaf positions.
        leaf_states is List[mcts_engine_cpp.ChessBoard] (C++ objects exposed to Python). Each knows the
        positions before it, in the game and in the tree, so its planes look like those of training data.
        """
        batch_size = len(leaf_states)

        if batch_size == 0:
            return (
                np.zeros((0, 4672), dtype=np.float32),
                np.zeros((0,), dtype=np.float32)
            )

        tensors = [state.to_tensor() for state in leaf_states]
        arr = np.array(tensors)   # (N, 120, 8, 8) float32

        n = batch_size
        self._inp_view[:n] = torch.from_numpy(arr)          # write our slot
        self._flush_output_queue()                          # drop any stale late result
        self.input_queue.put((self.worker_id, n))           # tiny signal, no tensor
        # No zeros-fallback on timeout. Returning zeros here expanded the tree with all-zero
        # logits (= uniform priors) and backed up a FABRICATED 0.0 eval, silently poisoning the
        # visit distribution that becomes the recorded policy target — and, since a timeout can
        # mean "server slow", the worker would race ahead and overwrite its SHM input slot while
        # the still-running server wrote the old request's result into it. Raise instead: pybind11
        # propagates it out of the C++ search, and self-play stops. Loud beats silently wrong.
        self._get_inference_result()                        # block for (n,) sentinel; raises on timeout
        # .clone() is mandatory: the next request will overwrite this slot.
        policies_np = self._pol_view[:n].clone().numpy()
        v = self._val_view[:n].clone()                      # (n, 3) raw logits
        values_scalar = wdl_to_scalar(v).numpy().astype(np.float32)
        return (policies_np, values_scalar)

    # ═══════════════════════════════════════════════════════════════════════════
    # MAIN SEARCH METHOD
    # ═══════════════════════════════════════════════════════════════════════════

    def search(self, root_state, temperature=1.0, use_dirichlet=True):
        """
        Perform MCTS search (server-routed).

        Args:
            root_state: ChessGame object for root position, with its moves
            temperature: Temperature for move selection
            use_dirichlet: root exploration noise — True for self-play, False for eval (greedy).
        Returns:
            Tuple of (best_move: str, policy_vector: np.ndarray). The policy is each move's share of the
            visits, whatever the temperature: it is what the network trains on.
        """
        cpp_root = cpp_board(root_state.board)

        # Get root position evaluation from inference server (N=1, same slot mechanism).
        root_np = cpp_root.to_tensor()   # (120, 8, 8) float32

        self._inp_view[:1] = torch.from_numpy(root_np).unsqueeze(0)
        self._flush_output_queue()
        self.input_queue.put((self.worker_id, 1))
        self._get_inference_result()
        policy_np = self._pol_view[:1].clone().numpy()[0]   # (4672,)
        v = self._val_view[:1].clone()                      # (1, 3) raw logits
        value_f = float(wdl_to_scalar(v)[0])
        self.last_root_value = value_f   # exposed for KataGo-style decided-game detection

        best_move, policy_vector = self.mcts_engine.search(
            cpp_root,
            policy_np,
            temperature,
            self.seed,
            self._batch_inference_callback,
            use_dirichlet,
        )
        # Post-search backed-up root Q (STM-relative, [-1,1]) — the TD (z+Q) value target.
        self.last_search_value = float(self.mcts_engine.last_search_value)

        return best_move, policy_vector

    # ═══════════════════════════════════════════════════════════════════════════
    # DIRECT SEARCH (for evaluation without queue server)
    # ═══════════════════════════════════════════════════════════════════════════

    def search_direct(self, root_state, model, temperature=0.0, use_dirichlet=False):
        """
        Direct MCTS search with direct model access (no queue server).
        Used by the tools that play in one process (play_*.py, verify_heads.py).
        By default without noise, and playing the most visited move, as in every evaluation.
        """
        cpp_root = cpp_board(root_state.board)

        device = next(model.parameters()).device

        def direct_inference_callback(leaf_states):
            if len(leaf_states) == 0:
                return (
                    np.zeros((0, 4672), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32)
                )
            tensors = [s.to_tensor() for s in leaf_states]
            batch = torch.from_numpy(np.array(tensors)).to(device)
            with torch.no_grad():
                policies, values = model(batch)
            values_scalar = wdl_to_scalar(values).cpu().numpy()
            return (
                policies.cpu().numpy(),
                values_scalar
            )

        root_tensor = torch.from_numpy(cpp_root.to_tensor()).unsqueeze(0).to(device)
        with torch.no_grad():
            root_policy, root_value = model(root_tensor)

        policy_np = root_policy[0].cpu().numpy()
        value_f = float(wdl_to_scalar(root_value)[0])
        self.last_root_value = value_f   # exposed for KataGo-style decided-game detection

        best_move, policy_vector = self.mcts_engine.search(
            cpp_root,
            policy_np,
            temperature,
            self.seed,
            direct_inference_callback,
            use_dirichlet,
        )

        return best_move, policy_vector

    # ═══════════════════════════════════════════════════════════════════════════
    # TREE REUSE
    # ═══════════════════════════════════════════════════════════════════════════

    def advance_root(self, played_move: str) -> bool:
        """
        Advance the MCTS tree cache to the subtree rooted at played_move.

        Call this immediately after search() returns, before the next search.
        Returns True if the subtree was reused, False if the cache was cleared.
        """
        return self.mcts_engine.advance_root(played_move)

    def reset_cache(self):
        """Discard the cached tree. Call at game start or after a game ends."""
        self.mcts_engine.reset_cache()

