"""
eval_elo.py — the Elo of a network against Stockfish 16, with 95% intervals.

Plays the same games as the promotion gate (chessai/evaluation/match.py) and rates them with BayesElo. With several
levels, one match is played against each and the results are combined.

    # like the gate: 0.1 s per Stockfish move
    python3 tools/elo/eval_elo.py --model models/best_model.pth --elo 2500 --games 300

    # calibrated: Stockfish has a clock, as when its UCI_Elo scale was made
    python3 tools/elo/eval_elo.py --model models/best_model.pth --elo 2300 2500 2700 --games 500 --clock 60+0.6
"""
import argparse
import math
import multiprocessing as mp
import os

from chessai.config import (
    EVAL_MAX_MOVES_PER_GAME, EVAL_SIMULATIONS, STOCKFISH_NODES, STOCKFISH_PATH, STOCKFISH_WORKERS)
from chessai.evaluation.match import Stockfish, require_stockfish
from chessai.evaluation.stockfish_match import run_stockfish_eval_gpu


def clock(text):
    seconds, increment = text.split("+")
    return float(seconds), float(increment)


def combined(results):
    """Average of the Elos, each weighted by 1/variance, and the half-width of its 95% interval."""
    weights = [(2 / (r["elo_upper"] - r["elo_lower"])) ** 2 for r in results]
    elo = sum(w * r["model_elo"] for w, r in zip(weights, results)) / sum(weights)
    return elo, 1 / math.sqrt(sum(weights))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--elo", type=int, nargs="+", default=[1320], help="Stockfish levels (UCI_Elo)")
    p.add_argument("--games", type=int, default=100, help="games per level, half with each colour")
    p.add_argument("--sims", type=int, default=EVAL_SIMULATIONS, help="simulations per move of the network")
    limit = p.add_mutually_exclusive_group()
    limit.add_argument("--move-time", type=float, default=0.1, help="Stockfish's seconds per move")
    limit.add_argument("--nodes", type=int, default=STOCKFISH_NODES, help="Stockfish's nodes per move")
    limit.add_argument("--clock", type=clock, metavar="SECONDS+INCREMENT", help="Stockfish's time for the whole game")
    p.add_argument("--workers", type=int, default=STOCKFISH_WORKERS, help="games at the same time")
    p.add_argument("--max-moves", type=int, default=EVAL_MAX_MOVES_PER_GAME, help="plies; then the game is a draw")
    p.add_argument("--stockfish", default=STOCKFISH_PATH, help="Stockfish 16 (default: $STOCKFISH_PATH)")
    p.add_argument("--out", default="local/eval_elo", help="folder for the games")
    args = p.parse_args()

    require_stockfish(args.stockfish)
    mp.set_start_method("spawn")
    results = {}
    for elo in args.elo:
        print(f"\n── {args.model} ({args.sims} simulations) against Stockfish 16 at {elo}, {args.games} games")
        results[elo] = run_stockfish_eval_gpu(
            args.model, args.games, Stockfish(elo, args.nodes, args.move_time, args.clock, args.stockfish), args.sims,
            args.max_moves, os.path.join(args.out, f"sf{elo}.pgn"), args.workers)

    print(f"\n── Result: {args.model}")
    for elo, r in results.items():
        if r is None:
            print(f"  Stockfish {elo}: no games")
            continue
        rating = "no Elo" if r["model_elo"] is None else \
            f"Elo {r['model_elo']:.0f} (95%: {r['elo_lower']:.0f} to {r['elo_upper']:.0f})"
        print(f"  Stockfish {elo}: W-D-L {r['win_count']}-{r['draw_count'] + r['forced_draw_count']}-{r['loss_count']}, "
              f"score {100 * r['win_rate']:.1f}%, {rating}")
    rated = [r for r in results.values() if r and r["model_elo"] is not None]
    if len(rated) > 1:
        elo, error = combined(rated)
        print(f"  Combined: Elo {elo:.0f} ± {error:.0f}")


if __name__ == "__main__":
    main()
