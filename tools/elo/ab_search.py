"""Plays the match of ab_search.sh, which prepares AB_DIR/new and AB_DIR/old: two copies of the code.

One process can only load one copy of the chessai package. So each copy runs in a process of its own (`player`), with
its own inference server and one seat per game in progress. The match sends a seat the moves played so far and gets
the next move back.
"""
import argparse
import collections
import inspect
import math
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Listener

import chess
import chess.pgn


# ── One side: runs with PYTHONPATH set to its copy of the code ────────────────
def seat(i, folder, sims, batch, server_queue, reply_queue, shm):
    from chessai.game.chess_env import ChessGame
    from chessai.search.mcts_worker_cpp import MCTSWorker
    worker = MCTSWorker(i, server_queue, reply_queue, simulations=sims, batch_size=batch, seed=i,
                        shm_inp=shm[0], shm_pol=shm[1], shm_val=shm[2])
    needs_history = "history" in inspect.signature(worker.search).parameters    # code from before this script
    with Listener(os.path.join(folder, str(i))) as listener, listener.accept() as match:
        game = None
        while True:
            try:
                moves = match.recv()
            except EOFError:
                return
            if game is None or moves[:len(game.moves)] != game.moves:
                game, history = ChessGame(), collections.deque(maxlen=7)
                worker.reset_cache()
            for move in moves[len(game.moves):]:
                game.push(move)
                worker.advance_root(move)
                history.appendleft(game.board.copy())
            extra = {"history": list(history)} if needs_history else {}
            match.send(worker.search(game, temperature=0.0, use_dirichlet=False, **extra)[0])


def player(folder, model, sims, seats):
    from chessai.config import CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE, WORKER_BATCH_SIZE
    from chessai.inference.server_process import _start_inference_server, _stop_inference_server
    mp.set_start_method("spawn")
    server, process, replies, shm = _start_inference_server(
        model, seats, WORKER_BATCH_SIZE, seats * WORKER_BATCH_SIZE, CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE)
    workers = [mp.Process(target=seat, args=(i, folder, sims, WORKER_BATCH_SIZE, server.input_queue, replies[i], shm))
               for i in range(seats)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    _stop_inference_server(server, process)


# ── The match ─────────────────────────────────────────────────────────────────
def connect(path, process):
    while True:
        try:
            return Client(path)
        except (FileNotFoundError, ConnectionRefusedError):
            if process.poll() is not None:
                sys.exit(f"the player for {path} stopped; see its log")
            time.sleep(0.5)


def play(opening, white, black, max_moves):
    """One game from the opening. white and black are connections to seats."""
    board = chess.Board()
    for uci in opening.split():
        board.push_uci(uci)
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_moves:
        seat = white if board.turn == chess.WHITE else black
        seat.send([m.uci() for m in board.move_stack])
        board.push_uci(seat.recv())
    return board


def elo(score):
    return -400 * math.log10(1 / score - 1) if 0 < score < 1 else math.copysign(math.inf, score - 0.5)


def summary(pairs):
    """Score of NEW and its Elo with a 95% interval, from the scores (0 to 2) of the pairs. The two games of a pair
    share an opening, so the spread between pairs is the honest measure of the noise."""
    n = len(pairs)
    mean = sum(pairs) / n / 2
    error = 1.96 * math.sqrt(sum((p / 2 - mean) ** 2 for p in pairs) / max(1, n - 1) / n)
    low, high = elo(max(0, mean - error)), elo(min(1, mean + error))
    return f"new scores {100 * mean:.1f}% over {2 * n} games: {elo(mean):+.0f} Elo, 95% interval {low:+.0f} to {high:+.0f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--model", required=True)
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--sims", type=int, default=800)
    parser.add_argument("--workers", type=int, default=50, help="games at the same time")
    parser.add_argument("--player", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.player:
        return player(args.folder, args.model, args.sims, args.workers)

    max_moves = int(os.environ.get("EVAL_MAX_MOVES_PER_GAME", 800))
    openings = [line.strip() for line in open(os.path.join(args.folder, "new/assets/openings_suite.txt"))
                if line.strip() and not line.startswith("#")]
    pairs_wanted = max(1, args.games // 2)
    args.workers = min(args.workers, pairs_wanted)
    processes, seats = {}, {}
    for side in ("new", "old"):
        tree = os.path.join(args.folder, side)
        for name in os.listdir(tree):
            if name.isdigit():
                os.remove(os.path.join(tree, name))    # sockets of an earlier match
        processes[side] = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), tree, "--player", "--model", args.model,
             "--sims", str(args.sims), "--workers", str(args.workers)],
            cwd=tree, env={**os.environ, "PYTHONPATH": tree}, stderr=subprocess.STDOUT,
            stdout=open(os.path.join(tree, "player.log"), "w"))

    todo = queue.Queue()
    for i in range(pairs_wanted):
        todo.put(i)
    pairs, results, lock = [], collections.Counter(), threading.Lock()
    pgn = open(os.path.join(args.folder, "games.pgn"), "w")

    def thread(i):
        while True:
            try:
                pair = todo.get_nowait()
            except queue.Empty:
                return
            points, games = 0, []
            for new_is_white in (True, False):
                order = ("new", "old") if new_is_white else ("old", "new")
                board = play(openings[pair % len(openings)], *(seats[s][i] for s in order), max_moves)
                result = board.result(claim_draw=True)
                score = {"1-0": 1, "0-1": 0}.get(result, 0.5)    # '*', the move limit, is a draw
                points += score if new_is_white else 1 - score
                results["WDL"[int(2 - 2 * (score if new_is_white else 1 - score))]] += 1
                game = chess.pgn.Game.from_board(board)
                game.headers.update(White=order[0], Black=order[1], Round=str(pair + 1),
                                    Result=result if result != "*" else "1/2-1/2")
                games.append(game)
            with lock:
                pairs.append(points)
                for game in games:
                    print(game, end="\n\n", file=pgn, flush=True)
                if len(pairs) % 10 == 0 or len(pairs) == pairs_wanted:
                    print(f"W-D-L {results['W']}-{results['D']}-{results['L']}  {summary(pairs)}", flush=True)

    try:
        for side in processes:
            seats[side] = [connect(os.path.join(args.folder, side, str(i)), processes[side]) for i in range(args.workers)]
        threads = [threading.Thread(target=thread, args=(i,)) for i in range(args.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for connection in seats["new"] + seats["old"]:
            connection.close()
        for p in processes.values():
            p.wait(timeout=60)
    finally:
        for p in processes.values():
            p.terminate()
    if len(pairs) < pairs_wanted:
        sys.exit(f"only {len(pairs)} of {pairs_wanted} pairs finished; see new/player.log and old/player.log")


if __name__ == "__main__":
    main()
