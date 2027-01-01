"""Matches: the one place where the gate, the arena and the Elo tools play their games.

play_game() plays one game between two players. run_match() plays many at once, with every network on its own
inference server. Networks search as in training (same history, same FPU, both built into the engine), but without
noise and always play the most visited move. Stockfish is version 16 at a limited strength, or an error.
"""
import multiprocessing as mp
import os
import queue
import time
from dataclasses import dataclass, field

import chess
import chess.engine

from chessai.config import (
    CUDA_STREAMS, CUDA_TIMEOUT_INFERENCE, MATCH_DEADLINE_PER_GAME, STOCKFISH_NODES, STOCKFISH_PATH, WORKER_BATCH_SIZE)
from chessai.game.chess_env import ChessGame
from chessai.inference.server_process import _start_inference_server, _stop_inference_server
from chessai.search.mcts_worker_cpp import MCTSWorker
from chessai.utils.process import cleanup_memory, setup_child_logging

STOCKFISH_VERSION = "Stockfish 16"    # as the engine names itself. Other versions play differently at the same UCI_Elo


# ── Players: move(game) returns a UCI move, played(move) tells it what was played ─────────────────────────────────

class SearchPlayer:
    """A network with tree search. model: search with it directly. Without it, `worker` uses an inference server."""

    def __init__(self, worker, model=None, temperature=0.0):
        self.worker, self.model, self.temperature = worker, model, temperature

    def start_game(self):
        self.worker.reset_cache()
        self.seconds_used = self.turns = 0

    def move(self, game):
        started = time.perf_counter()
        search, model = (self.worker.search, ()) if self.model is None else (self.worker.search_direct, (self.model,))
        move = search(game, *model, temperature=self.temperature, use_dirichlet=False)[0]
        self.seconds_used += time.perf_counter() - started
        self.turns += 1
        return move

    def usage(self):
        return {"seconds": round(self.seconds_used, 2), "moves": self.turns}

    def played(self, uci):
        self.worker.advance_root(uci)

    def close(self):
        pass


class OutOfTime(Exception):
    """A player with a clock used more time than it had left, and loses the game."""


class StockfishPlayer:
    """Stockfish 16 limited to `elo` (UCI_Elo). Per move it gets `nodes`, or its share of `clock` = (seconds, increment)
    for the whole game, or `seconds`. elo=None plays at full strength and is only accepted with `nodes`. It runs on one
    thread with `hash_mb` of memory for its table."""

    def __init__(self, elo, nodes=0, seconds=0.1, clock=None, path=STOCKFISH_PATH, hash_mb=16):
        if elo is None and not nodes:
            raise ValueError("refusing to play against Stockfish without a limit: give an Elo or a number of nodes")
        self.nodes, self.seconds, self.clock = nodes, seconds, clock
        self.engine = open_stockfish(path)
        if elo is not None:
            try:
                self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo, "Threads": 1, "Hash": hash_mb})
            except chess.engine.EngineError:
                self.close()
                raise

    def start_game(self):
        self.left = self.clock[0] if self.clock else None
        self.game = object()    # python-chess sends ucinewgame when this changes
        self.seconds_used = self.turns = 0
        self.cpu_before = self._cpu_seconds()

    def move(self, game):
        if self.nodes:
            limit = chess.engine.Limit(nodes=self.nodes)
        elif self.clock:
            start, increment = self.clock
            limit = chess.engine.Limit(white_clock=self.left, black_clock=self.left,
                                       white_inc=increment, black_inc=increment)
        else:
            limit = chess.engine.Limit(time=self.seconds)
        started = time.perf_counter()
        move = self.engine.play(game.board, limit, game=self.game).move
        used = time.perf_counter() - started
        self.seconds_used += used
        self.turns += 1
        if self.clock:
            if used > self.left:
                raise OutOfTime
            self.left += increment - used
        return move.uci()

    def _cpu_seconds(self):
        """Processor time of the engine so far."""
        with open(f"/proc/{self.engine.transport.get_pid()}/stat") as f:
            user, system = f.read().rsplit(")", 1)[1].split()[11:13]
        return (int(user) + int(system)) / os.sysconf("SC_CLK_TCK")

    def usage(self):
        """cpu_seconds clearly below seconds: the machine was too busy to give Stockfish the time on its clock."""
        return {"seconds": round(self.seconds_used, 2), "moves": self.turns,
                "cpu_seconds": round(self._cpu_seconds() - self.cpu_before, 2)}

    def played(self, uci):
        pass

    def close(self):
        self.engine.close()


def open_stockfish(path):
    if not path:
        raise RuntimeError(f"STOCKFISH_PATH is not set. It must be the path of {STOCKFISH_VERSION}; "
                           f"scripts/build_stockfish.sh builds it.")
    try:
        engine = chess.engine.SimpleEngine.popen_uci(path)
    except (OSError, chess.engine.EngineError) as e:
        raise RuntimeError(f"cannot run STOCKFISH_PATH={path}: {e}") from e
    name = engine.id.get("name")
    if name != STOCKFISH_VERSION:
        engine.close()
        raise RuntimeError(f"STOCKFISH_PATH={path} is {name!r}, not {STOCKFISH_VERSION}. "
                           f"scripts/build_stockfish.sh builds it.")
    return engine


def require_stockfish(path=STOCKFISH_PATH):
    """Raise unless `path` is Stockfish 16. Called before anything expensive starts."""
    open_stockfish(path).close()


# ── One game ──────────────────────────────────────────────────────────────────

class Stopped(Exception):
    """The match was decided while this game was still running."""


def play_game(white, black, max_moves, opening="", on_move=None, stop=None):
    """Returns (game, result). A game that reaches max_moves plies is a draw, and a player out of time loses. An illegal
    move is an error, so the game counts nowhere. on_move(game, uci) is called before each move is played."""
    game = ChessGame()
    players = {chess.WHITE: white, chess.BLACK: black}
    for player in players.values():
        player.start_game()
    book = opening.split()
    while not game.is_over and len(game.moves) < max_moves:
        if stop is not None and stop.value:
            raise Stopped
        from_book = len(game.moves) < len(book)
        try:
            uci = book[len(game.moves)] if from_book else players[game.board.turn].move(game)
        except OutOfTime:
            return game, "0-1" if game.board.turn == chess.WHITE else "1-0"
        if on_move and not from_book:
            on_move(game, uci)
        if not game.push(uci):
            raise RuntimeError(f"illegal move {uci} in {game.board.fen()}")
        for player in players.values():
            player.played(uci)
    return game, game.result if game.is_over else "1/2-1/2"


# ── Many games at once ────────────────────────────────────────────────────────

@dataclass
class Network:
    """One side of a match: a checkpoint and its simulations per move."""
    path: str
    sims: int


@dataclass
class Stockfish:
    """One side of a match. The fields are those of StockfishPlayer."""
    elo: int
    nodes: int = STOCKFISH_NODES
    seconds: float = 0.1
    clock: tuple = None
    path: str = STOCKFISH_PATH
    hash_mb: int = 16


@dataclass
class Result:
    """One finished game, seen from the first side of the match."""
    game_id: int
    first_is_white: bool
    result: str
    capped: bool    # a draw because of the move limit
    moves: list = field(repr=False)
    usage: tuple = field(default=(), repr=False)    # usage() of the first and of the second side

    @property
    def score(self):
        return {"1-0": 1.0, "0-1": 0.0}.get(self.result, 0.5) if self.first_is_white \
            else {"1-0": 0.0, "0-1": 1.0}.get(self.result, 0.5)


def tally(results):
    """Counts for the first side. Every draw, capped or not, is worth half a point."""
    w = sum(r.score == 1 for r in results)
    l = sum(r.score == 0 for r in results)
    fd = sum(r.capped for r in results)
    n = len(results)
    return {"wins": w, "draws": n - w - l - fd, "losses": l, "forced_draws": fd, "games": n,
            "win_rate": sum(r.score for r in results) / n if n else 0.0}


def _match_worker(worker_id, game_ids, next_game, sides, max_moves, openings, stop, out):
    """Plays the next game that no worker has taken, until none is left. The first side is White in the even games,
    and games 2k and 2k+1 share an opening."""
    setup_child_logging()
    try:
        players = []
        for side, server in sides:
            if server is None:
                players.append(StockfishPlayer(side.elo, side.nodes, side.seconds, side.clock, side.path,
                                               side.hash_mb))
            else:
                input_queue, output_queue, (inp, pol, val) = server
                players.append(SearchPlayer(MCTSWorker(
                    worker_id, input_queue, output_queue, simulations=side.sims, batch_size=WORKER_BATCH_SIZE,
                    seed=worker_id, shm_inp=inp, shm_pol=pol, shm_val=val)))
        first, second = players
        while True:
            with next_game.get_lock():
                position = next_game.value
                next_game.value += 1
            if position >= len(game_ids):
                break
            game_id = game_ids[position]
            first_is_white = game_id % 2 == 0
            opening = openings[game_id // 2 % len(openings)] if openings else ""
            try:
                game, result = play_game(first if first_is_white else second, second if first_is_white else first,
                                         max_moves, opening, stop=stop)
            except Stopped:
                break
            except Exception as e:
                out.put(f"game {game_id} failed: {e!r}")
                continue
            capped = not game.is_over and len(game.moves) >= max_moves
            out.put(Result(game_id, first_is_white, result, capped, game.moves, (first.usage(), second.usage())))
        for player in players:
            player.close()
    except Exception as e:
        print(f"❌ match worker {worker_id} failed: {e!r}")


def run_match(first, second, games, workers, max_moves, label, openings=None, decided=None, on_result=None):
    """Play `games` games between two sides (Network or Stockfish) and return the finished ones as Results.

    games is their number, or a list of game ids: the id decides the colours and the opening. on_result(result) is
    called after each game. decided(tally) may end the match early; games still running then are dropped. Games that fail are reported and
    missing from the results. Raises if an inference server fails."""
    for side in (first, second):
        if isinstance(side, Stockfish):
            require_stockfish(side.path)
    game_ids = list(range(games)) if isinstance(games, int) else list(games)
    games = len(game_ids)
    workers = max(1, min(games, workers))
    servers, processes, results = [], [], []
    out, stop, next_game = mp.Queue(), mp.Value("i", 0), mp.Value("i", 0)
    try:
        for side in (first, second):
            # The server's batch is one round of leaves from every worker of this match.
            servers.append(_start_inference_server(
                side.path, workers, WORKER_BATCH_SIZE, workers * WORKER_BATCH_SIZE, CUDA_STREAMS,
                CUDA_TIMEOUT_INFERENCE) if isinstance(side, Network) else None)
        for i in range(workers):
            sides = [(side, s and (s[0].input_queue, s[2][i], s[3])) for side, s in zip((first, second), servers)]
            p = mp.Process(target=_match_worker, args=(i, game_ids, next_game, sides, max_moves, openings, stop, out))
            p.start()
            processes.append(p)

        deadline = time.time() + MATCH_DEADLINE_PER_GAME * -(-games // workers)
        finished = 0
        while finished < games and not stop.value:
            if any(s and s[1].exitcode for s in servers):
                raise RuntimeError(f"{label}: an inference server failed after {len(results)} of {games} games")
            alive = any(p.is_alive() for p in processes) and all(s is None or s[1].is_alive() for s in servers)
            try:
                item = out.get(timeout=5 if alive else 1)
            except queue.Empty:
                if not alive or time.time() > deadline:
                    why = "the time limit was reached" if alive else "the workers or a server stopped"
                    print(f"  ⚠️ {label}: {why}")
                    break
                continue
            finished += 1
            if isinstance(item, str):
                print(f"[{label}] ❌ {item}")
                continue
            results.append(item)
            if on_result:
                on_result(item)
            t = tally(results)
            print(f"[{label}] Game {item.game_id}: {item.result}{' (move limit)' if item.capped else ''} | "
                  f"{'White' if item.first_is_white else 'Black'} | Moves: {len(item.moves)}  ||  "
                  f"W-D-L-FD {t['wins']}-{t['draws']}-{t['losses']}-{t['forced_draws']}  "
                  f"WR {100 * t['win_rate']:4.1f}%  ({len(results)}/{games})")
            if decided and decided(t):
                stop.value = 1
    finally:
        # Nothing may leak into the next phase: join, then terminate, then kill.
        for p in processes:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join()
        for s in servers:
            if s:
                _stop_inference_server(s[0], s[1])
        cleanup_memory()
    if len(results) < games and not stop.value:
        print(f"  ⚠️ {label}: only {len(results)} of {games} games finished")
    return sorted(results, key=lambda r: r.game_id)
