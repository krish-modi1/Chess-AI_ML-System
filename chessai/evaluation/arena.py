"""Matches between two networks."""
import collections
import multiprocessing as mp
import time

import numpy as np

from chessai.config import (
    ARENA_EARLY_STOP, CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE, EVAL_WORKERS, PROMOTION_WIN_RATE, WORKER_BATCH_SIZE)
from chessai.game.chess_env import ChessGame
from chessai.game.openings import ARENA_OPENINGS
from chessai.inference.server_process import _start_inference_server, _stop_inference_server
from chessai.search.mcts_worker_cpp import MCTSWorker
from chessai.utils.process import cleanup_memory, setup_child_logging


def run_arena_server_worker(worker_id, n_games, cand_in_q, cand_out_q, champ_in_q, champ_out_q,
                            sims, worker_batch, max_moves, result_q, cand_shm, champ_shm,
                            tally=None, total_games=0, stop_flag=None, sims_champ=None):
    """Play n_games of Candidate-vs-Champion. Each model's MCTS inference is routed to its OWN
    shared GPU InferenceServer (candidate server + champion server), so the GPU holds exactly 2
    model copies regardless of worker count — vs the old inline path that loaded 2 models ×
    EVAL_WORKERS processes (OOM risk). Only one model searches at a time (turn-based), so the two
    per-worker MCTSWorkers never have overlapping in-flight requests. Pushes one aggregate result
    dict to result_q."""
    setup_child_logging()
    import chess, random
    seed = worker_id + int(time.time()) % 10000
    np.random.seed(seed); random.seed(seed)
    cand = MCTSWorker(worker_id, cand_in_q, cand_out_q, simulations=sims, batch_size=worker_batch,
                      seed=seed, shm_inp=cand_shm[0], shm_pol=cand_shm[1], shm_val=cand_shm[2])
    champ = MCTSWorker(worker_id, champ_in_q, champ_out_q,
                       simulations=(sims_champ if sims_champ is not None else sims),
                       batch_size=worker_batch,
                       seed=seed, shm_inp=champ_shm[0], shm_pol=champ_shm[1], shm_val=champ_shm[2])
    w = d = l = fd = 0
    try:
        for gi in range(n_games):
            if stop_flag is not None and stop_flag.value != 0:
                break  # arena early-stop: the promotion gate is already mathematically decided
            game_id = worker_id * n_games + gi
            game = ChessGame()
            cand_is_white = (game_id % 2 == 0)
            cand_label = "Cand" if cand_is_white else "Champ"
            champ_label = "Champ" if cand_is_white else "Cand"
            history = collections.deque(maxlen=7)
            cand.reset_cache(); champ.reset_cache()
            # Opening: play a balanced suite opening as a COLOR-BALANCED PAIR — opening k (= game_id//2)
            # is played once with the candidate as White (even game_id) and once as Black (odd), so the
            # opening's imbalance cancels (AZ/Lc0 eval methodology). Both trees + history track every
            # book ply; deterministic argmax play resumes after. Replaces the old uniform-random move
            # (which handed an engine a junk opening and never color-paired → unfair, noisy gate).
            if ARENA_OPENINGS:
                opening = ARENA_OPENINGS[(game_id // 2) % len(ARENA_OPENINGS)]
                for u in opening.split():
                    if game.is_over:
                        break
                    if not game.push(u):
                        break
                    cand.advance_root(u); champ.advance_root(u)
                    # POST-push board, matching self-play/training (see the SF worker's note).
                    history.appendleft(game.board.copy())
            aborted = False
            try:
                while not game.is_over and len(game.moves) < max_moves:
                    # Abort THIS in-flight game the moment the gate is mathematically decided
                    # (checked per move, not just between games) — so a decided arena stops all
                    # running games, not only un-started ones. The partial game is not scored.
                    if stop_flag is not None and stop_flag.value != 0:
                        aborted = True
                        break
                    is_cand_turn = ((game.board.turn == chess.WHITE) == cand_is_white)
                    mover = cand if is_cand_turn else champ
                    mv, _ = mover.search(game, temperature=0.0, history=list(history), use_dirichlet=False)
                    if mv is None:
                        break
                    # Both trees track the same game line.
                    cand.advance_root(mv); champ.advance_root(mv)
                    if not game.push(mv):   # illegal move → spins forever; see the SF worker's note
                        print(f"[Arena Worker {worker_id}] game {game_id}: illegal move {mv} — aborting game")
                        break
                    # POST-push board, matching self-play/training (see the SF worker's note).
                    history.appendleft(game.board.copy())
            except Exception as e:
                print(f"[Arena Worker {worker_id}] game {game_id} error: {e}")
                continue
            if aborted:
                break  # gate locked mid-game; abandon the rest without scoring a partial result
            # Candidate-perspective outcome: 0=win 1=draw 2=loss 3=forced-draw
            if not game.is_over and len(game.moves) >= max_moves:
                fd += 1; cat = 3; disp = "*"; tag = " (FORCED DRAW)"
            else:
                disp = game.result; tag = ""
                if disp == "1-0":
                    cat = 0 if cand_is_white else 2
                elif disp == "0-1":
                    cat = 2 if cand_is_white else 0
                else:
                    cat = 1
                if   cat == 0: w += 1
                elif cat == 2: l += 1
                else:          d += 1
            # Running GLOBAL tally across all arena workers (shared mp.Array) + WR using the same
            # formula as the promotion gate: (W + 0.5D + 0.5FD) / total, ≥PROMOTION_WIN_RATE promotes.
            line = f"Arena Game {game_id}: {disp} ({cand_label} vs {champ_label}) | Moves: {len(game.moves)}{tag}"
            if tally is not None:
                with tally.get_lock():
                    tally[cat] += 1
                    tw, td, tl, tfd = tally[0], tally[1], tally[2], tally[3]
                tot = tw + td + tl + tfd
                wr = (tw + 0.5 * td + 0.5 * tfd) / tot if tot else 0.0
                line += (f"  ||  W-D-L-FD {tw}-{td}-{tl}-{tfd}  WR {100*wr:4.1f}%"
                         f"  ({tot}/{total_games})")
                # Early-stop once the FULL-total_games gate is mathematically decided. Hard bounds
                # (zero risk): score = W + 0.5(D+FD); a loss is the worst possible remaining game.
                if ARENA_EARLY_STOP and stop_flag is not None and total_games > 0:
                    score = tw + 0.5 * td + 0.5 * tfd
                    # Compare WRs with the SAME expression/operator as the upstream gate
                    # (win_rate >= PROMOTION_WIN_RATE) so the early-stop can never disagree with it
                    # — including the exact 55.0% boundary, where need = 0.55*N is not FP-exact.
                    if (score + (total_games - tot)) / total_games < PROMOTION_WIN_RATE:
                        stop_flag.value = 1   # best case (win out) still misses the gate → reject
                    elif score / total_games >= PROMOTION_WIN_RATE:
                        stop_flag.value = 2   # worst case (lose out) already clears the gate → promote
            print(line)
    except Exception as e:
        print(f"[Arena Worker {worker_id}] ❌ CRASHED: {e}")
        import traceback; traceback.print_exc()
    result_q.put({"wins": w, "draws": d, "losses": l, "forced_draws": fd})


def run_arena_eval_gpu(cand_model, champ_model, num_games, sims, max_moves, sims_champ=None, early_stop=True):
    """Server-routed arena: candidate on one GPU InferenceServer, champion on another (2 model
    copies total), CPU arena workers route each move to the right server. Returns aggregate
    {wins, draws, losses, forced_draws} from the candidate's perspective."""
    n_workers = max(1, min(num_games, EVAL_WORKERS))
    per = [num_games // n_workers + (1 if i < num_games % n_workers else 0) for i in range(n_workers)]

    print(f"  Arena: candidate + champion on 2 GPU servers, {n_workers} CPU workers ({num_games} games)")
    # Size each server to THIS phase's worker count (self-play's CUDA_BATCH_SIZE oversizes it).
    arena_cuda_batch = n_workers * WORKER_BATCH_SIZE
    cand_server, cand_sp, cand_wq, cand_shm = _start_inference_server(
        cand_model, n_workers, WORKER_BATCH_SIZE, arena_cuda_batch, CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE)
    champ_server, champ_sp, champ_wq, champ_shm = _start_inference_server(
        champ_model, n_workers, WORKER_BATCH_SIZE, arena_cuda_batch, CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE)

    result_q = mp.Queue()
    tally = mp.Array('i', 4)   # shared running [wins, draws, losses, forced_draws] across workers
    stop_flag = mp.Value('i', 0)   # arena early-stop: 0=run, 1=eliminated(reject), 2=clinched(promote)
    sf = stop_flag if early_stop else None   # diagnostic runs the FULL N games (no gate early-stop)
    workers = []
    for i in range(n_workers):
        p = mp.Process(target=run_arena_server_worker,
                       args=(i, per[i], cand_server.input_queue, cand_wq[i],
                             champ_server.input_queue, champ_wq[i], sims, WORKER_BATCH_SIZE,
                             max_moves, result_q, cand_shm, champ_shm, tally, num_games, sf, sims_champ))
        p.start(); workers.append(p)

    totals = {"wins": 0, "draws": 0, "losses": 0, "forced_draws": 0}
    collected = 0
    while collected < n_workers:
        # If a server died (e.g. its deadlock guard fired because a worker hung and it went idle),
        # stop waiting and decide the gate on the games already played — the shared `tally` below is
        # authoritative — instead of blocking up to n_workers×timeout (~25h at 50 workers).
        if not (cand_sp.is_alive() and champ_sp.is_alive()):
            print("  ⚠️ Arena: an inference server died mid-phase — ending collection early, "
                  "deciding the gate on the games played so far (shared tally).")
            break
        try:
            r = result_q.get(timeout=60)
            for k in totals:
                totals[k] += r[k]
            collected += 1
        except Exception:
            continue   # no result in 60s — re-check server liveness, keep waiting while alive
    # Strict teardown — the early-stop path can leave workers mid-search and the SHM/GPU buffers
    # live; reclaim everything before the next phase (training) so nothing leaks across iterations
    # (critical on a no-swap box). Escalate join → terminate → kill so no worker stuck in a native
    # MCTS search is left orphaned.
    for p in workers:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate(); p.join(timeout=5)
        if p.is_alive():
            p.kill(); p.join()
    _stop_inference_server(cand_server, cand_sp)
    _stop_inference_server(champ_server, champ_sp)
    # Drop the SHM transport buffers + per-worker queues explicitly (don't wait for lazy GC), then
    # force a GC + CUDA-cache flush. tally/stop_flag are read just below, so they are kept.
    del cand_shm, champ_shm, cand_wq, champ_wq, result_q, workers
    cleanup_memory()

    # The result_q aggregate silently drops a whole worker's games if that worker times out or is
    # terminated above — biasing the promotion gate. The shared mp.Array tally is incremented
    # per-game and survives worker death, so it is the authoritative count for the gate.
    tw, td, tl, tfd = int(tally[0]), int(tally[1]), int(tally[2]), int(tally[3])
    tally_games = tw + td + tl + tfd
    es = int(stop_flag.value)
    if es == 1:
        print(f"  ⏹ Arena early-stop: candidate ELIMINATED after {tally_games}/{num_games} games "
              f"(can't reach {100*PROMOTION_WIN_RATE:.0f}% even winning out) → reject "
              f"(~{num_games - tally_games} games of self-play time reclaimed).")
    elif es == 2:
        print(f"  ⏹ Arena early-stop: candidate CLINCHED ≥{100*PROMOTION_WIN_RATE:.0f}% after "
              f"{tally_games}/{num_games} games (champion can't catch up) → promote "
              f"(~{num_games - tally_games} games of self-play time reclaimed).")
    elif tally_games != sum(totals.values()) or tally_games < num_games:
        print(f"  ⚠️ Arena count: result_q aggregate={sum(totals.values())} vs shared tally="
              f"{tally_games}/{num_games} games — using the shared tally for the gate.")
    return {"wins": tw, "draws": td, "losses": tl, "forced_draws": tfd}
