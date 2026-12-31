"""Matches between a network and Stockfish, and the Elo they give."""
import collections
import multiprocessing as mp
import os
import time

from chessai.config import (
    CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE, SF_EVAL_DEADLINE_PER_GAME, STOCKFISH_NODES, STOCKFISH_WORKERS,
    WORKER_BATCH_SIZE)
from chessai.game.chess_env import ChessGame
from chessai.inference.server_process import _start_inference_server, _stop_inference_server
from chessai.search.mcts_worker_cpp import MCTSWorker
from chessai.utils.process import cleanup_memory, setup_child_logging


def run_stockfish_server_worker(worker_id, in_q, out_q, n_games, stockfish_path, sims, worker_batch,
                                sf_elo, max_moves, result_q, shm_inp, shm_pol, shm_val,
                                tally=None, total_games=0):
    """Play n_games of Model-vs-Stockfish. The model's MCTS inference is routed to the shared GPU
    InferenceServer (batched, like self-play); Stockfish runs on CPU as the opponent. Pushes one
    result dict (or None on failure) per game to result_q."""
    setup_child_logging()
    import chess, chess.engine, chess.pgn, io
    from datetime import datetime
    worker = MCTSWorker(worker_id, in_q, out_q, simulations=sims, batch_size=worker_batch,
                        seed=worker_id + int(time.time()) % 10000,
                        shm_inp=shm_inp, shm_pol=shm_pol, shm_val=shm_val)
    try:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        try:
            if "UCI_Elo" not in engine.options:
                raise RuntimeError("engine exposes no UCI_Elo option")
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo})
        except Exception as e:
            # Could NOT apply the strength limit (e.g. SF 14.x floor is 1350 ≠ SF 16's 1320, or no
            # UCI_Elo). Running unlimited gives a garbage 0/N anchor — SKIP Stockfish this iteration
            # instead (surface the error, return None for every game so the eval reports "skipped").
            if worker_id == 0:
                print(f"[SF] ❌ UCI_Elo={sf_elo} could not be applied ({e}) — SKIPPING Stockfish this "
                      f"iteration (refusing to measure against an UNLIMITED engine).")
            try:
                engine.quit()
            except Exception:
                pass
            for _ in range(n_games):
                result_q.put(None)
            return
    except Exception as e:
        print(f"[SF Worker {worker_id}] engine launch failed: {e}")
        for _ in range(n_games):
            result_q.put(None)
        return

    for gi in range(n_games):
        game_id = worker_id * n_games + gi
        game = ChessGame()
        agent_is_white = (game_id % 2 == 0)
        history = collections.deque(maxlen=7)
        worker.reset_cache()
        try:
            while not game.is_over and len(game.moves) < max_moves:
                is_agent = ((game.board.turn == chess.WHITE) == agent_is_white)
                if is_agent:
                    mv, _ = worker.search(game, temperature=0.0, history=list(history), use_dirichlet=False)
                else:
                    _sf_limit = chess.engine.Limit(nodes=STOCKFISH_NODES) if STOCKFISH_NODES > 0 \
                        else chess.engine.Limit(time=0.1)
                    mv = engine.play(game.board, _sf_limit).move.uci()
                if mv is None:
                    break
                worker.advance_root(mv)
                # An illegal move leaves the board unchanged, so len(game.moves) never grows and this
                # loop spins on the same position forever (the tree has already advanced into the
                # wrong subtree) until the server deadlock guard kills the phase. Self-play already
                # guards this; the eval workers did not.
                if not game.push(mv):
                    print(f"[SF Worker {worker_id}] game {game_id}: illegal move {mv} — aborting game")
                    break
                # Append AFTER the push, matching self-play (run_worker_batch). The net is
                # trained exclusively on self-play tensors, where history[0] is the position the NEXT
                # search runs from. Appending the PRE-push board here (the old code) shifted every one
                # of the 7 history frames by a ply, so every Elo/gate number was measured on input
                # planes the net had never seen in training.
                history.appendleft(game.board.copy())
        except Exception as e:
            print(f"[SF Worker {worker_id}] game {game_id} error: {e}")
            result_q.put(None)
            continue

        result = game.result
        white = "Model" if agent_is_white else "Stockfish"
        black = "Stockfish" if agent_is_white else "Model"
        pgn = chess.pgn.Game()
        pgn.headers["Event"] = "Model vs Stockfish"
        pgn.headers["Date"]  = datetime.now().strftime("%Y.%m.%d")
        pgn.headers["Round"] = str(game_id + 1)
        pgn.headers["White"] = white
        pgn.headers["Black"] = black
        pgn.headers["Result"] = result
        node = pgn
        for m in game.moves:
            try:
                node = node.add_variation(chess.Move.from_uci(m))
            except Exception:
                pass
        buf = io.StringIO(); print(pgn, file=buf, end="\n\n")
        result_q.put({"result": result, "pgn_str": buf.getvalue(),
                      "agent_is_white": agent_is_white, "game_id": game_id, "num_moves": len(game.moves)})
        # Running GLOBAL tally across all SF workers (shared mp.Array) + model WR — same format and
        # formula as the arena: W is from the MODEL's POV, WR = (W + 0.5D + 0.5FD) / total.
        if   result == "1-0": cat = 0 if agent_is_white else 2   # model win / loss
        elif result == "0-1": cat = 2 if agent_is_white else 0   # model loss / win
        elif result == "*":   cat = 3                            # reached move cap = forced draw
        else:                 cat = 1                            # draw
        line = f"[SF Worker {worker_id}] Game {game_id+1}: {result} ({white} vs {black}) | Moves: {len(game.moves)}"
        if tally is not None:
            with tally.get_lock():
                tally[cat] += 1
                tw, td, tl, tfd = tally[0], tally[1], tally[2], tally[3]
            tot = tw + td + tl + tfd
            wr = (tw + 0.5 * td + 0.5 * tfd) / tot if tot else 0.0
            line += f"  ||  W-D-L-FD {tw}-{td}-{tl}-{tfd}  WR {100*wr:4.1f}%  ({tot}/{total_games})"
        print(line)
    try:
        engine.quit()
    except Exception:
        pass


def run_stockfish_eval_gpu(model_path, num_games, stockfish_path, sims, sf_elo, max_moves, pgn_path):
    """Server-routed Stockfish eval: the evaluated model runs on ONE GPU InferenceServer (batched),
    Stockfish on CPU. Returns the Elo result dict (or None if no games completed)."""
    from chessai.evaluation.bayeselo_runner import BayesEloRunner
    if not os.path.exists(stockfish_path):
        print(f"❌ Stockfish not found at {stockfish_path}")
        return None

    n_workers = max(1, min(num_games, STOCKFISH_WORKERS))
    per = [num_games // n_workers + (1 if i < num_games % n_workers else 0) for i in range(n_workers)]

    print(f"  Stockfish eval: model on GPU server + {n_workers} CPU-Stockfish workers ({num_games} games)")
    # Size the server batch to THIS phase's worker count — self-play's CUDA_BATCH_SIZE oversizes it
    # (the server then never fills a batch and only timeout-flushes). Matches self-play's invariant.
    eval_cuda_batch = n_workers * WORKER_BATCH_SIZE
    server, sp, wq, (shm_inp, shm_pol, shm_val) = _start_inference_server(
        model_path, n_workers, WORKER_BATCH_SIZE, eval_cuda_batch, CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE)

    result_q = mp.Queue()
    sf_tally = mp.Array('i', 4)   # shared running [model_wins, draws, losses, forced_draws] for the live line
    workers = []
    for i in range(n_workers):
        p = mp.Process(target=run_stockfish_server_worker,
                       args=(i, server.input_queue, wq[i], per[i], stockfish_path, sims,
                             WORKER_BATCH_SIZE, sf_elo, max_moves, result_q, shm_inp, shm_pol, shm_val,
                             sf_tally, num_games))
        p.start(); workers.append(p)

    results = []
    # Global cap so one slow game can't abort the whole collection — but it MUST scale with the
    # work each worker was given. A flat 1800 s silently truncated 300-game gate matches (observed
    # "[263 games]", "[272 games]") and fed the partial PGN to BayesElo, so the gate quietly decided
    # on a smaller, wider-CI sample than the math assumed.
    deadline = time.time() + SF_EVAL_DEADLINE_PER_GAME * max(per)
    for _ in range(num_games):
        remaining = deadline - time.time()
        if remaining <= 0:
            print(f"  ⚠️ Stockfish eval: deadline hit — collected {len(results)}/{num_games} games; "
                  f"the gate will be decided on the partial sample (raise SF_EVAL_DEADLINE_PER_GAME).")
            break
        # Bail fast if the server died mid-eval (deadlock guard) rather than burning the full
        # deadline waiting on games that can never arrive; score what completed.
        if not sp.is_alive():
            print("  ⚠️ Stockfish eval: inference server died mid-phase — ending collection early "
                  "with the games completed so far.")
            break
        try:
            r = result_q.get(timeout=min(60, remaining))   # short get → re-check liveness often
            if r is not None:
                results.append(r)
        except Exception:
            continue   # a single slow/missing game shouldn't drop all subsequent finished games
    # Strict teardown (same as the arena) — escalate join → terminate → kill so a worker stuck on a
    # slow Stockfish subprocess isn't orphaned, then drop SHM/queues and flush GPU+RAM before the
    # next phase. No early-stop here: a BayesElo measurement needs the full game sample.
    for p in workers:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate(); p.join(timeout=5)
        if p.is_alive():
            p.kill(); p.join()
    _stop_inference_server(server, sp)
    del shm_inp, shm_pol, shm_val, wq, result_q, workers
    cleanup_memory()

    if not results:
        print("❌ All Stockfish eval games failed")
        return None

    w = l = d = fd = 0
    parts = []
    for r in sorted(results, key=lambda x: x["game_id"]):
        parts.append(r["pgn_str"]); res = r["result"]; aw = r["agent_is_white"]
        if res == "1-0":
            if aw: w += 1
            else:  l += 1
        elif res == "0-1":
            if aw: l += 1
            else:  w += 1
        elif res == "*":
            fd += 1            # reached the move cap w/o a decisive result = forced draw (matches arena)
        else:
            d += 1

    os.makedirs(os.path.dirname(pgn_path), exist_ok=True)
    with open(pgn_path, "w") as f:
        f.write("".join(parts))
    print(f"  Saved {len(results)} games to {pgn_path}  (W{w}/D{d}/FD{fd}/L{l})")

    n = len(results)
    # Sweep guard (NOT a formula — a degenerate-case detector): BayesElo returns a prior-capped number
    # on a 0%/100% result, which is pure noise. Null it and flag the anchor instead of recording a fake.
    if n and (w == n or l == n):
        kind = "raise" if w == n else "lower"
        note = f"{'100%' if w == n else '0%'} sweep over {n} games — Elo unbounded, {kind} the anchor"
        print(f"  [Elo] not measurable — {note}")
        elo = elo_lo = elo_hi = None
    else:
        # Third-party BayesElo is the sole Elo source. Needs a NATIVE binary (run_gcp.sh builds it).
        r = BayesEloRunner(stockfish_elo=sf_elo).run(pgn_path)
        if r and r.get('model_elo') is not None:
            elo = r['model_elo']; elo_lo = r.get('model_ci_lower'); elo_hi = r.get('model_ci_upper')
            note = f"BayesElo {elo:.0f} vs SF {sf_elo} over {n} games"
            print(f"  [Elo] {elo:.0f}  vs SF {sf_elo}  ({note})")
        else:
            elo = elo_lo = elo_hi = None
            note = "BayesElo failed (is the native binary built on this box? run_gcp.sh step 3b)"
            print(f"  [Elo] BayesElo failed — {note}")
    return {
        'model_elo': elo, 'elo_lower': elo_lo, 'elo_upper': elo_hi, 'elo_note': note,
        'win_count': w, 'loss_count': l, 'draw_count': d, 'forced_draw_count': fd,
        'total_games': n,
        'win_rate': (w + 0.5 * d + 0.5 * fd) / n if n else 0.0,
    }
