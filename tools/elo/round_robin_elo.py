#!/usr/bin/env python3
"""Round-robin Elo of several networks on one scale.

Plays every network against every other and against A_low (Stockfish, assets/anchors.json), then rates all games
together with BayesElo, with A_low fixed at its Elo. The games are played by chessai/evaluation/match.py.

NEEDS RECALIBRATION: A_low was measured with Stockfish 16.1, not with the Stockfish 16 AVX2 build used here. Compare the
networks with each other, not with Elos from other tools. For the Elo of one network use calibrated_elo.py.

    python3 tools/elo/round_robin_elo.py --players champ:models/best_model.pth,cand:models/candidate.pth
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import time

from chessai.config import EVAL_SIMULATIONS, EVAL_WORKERS, STOCKFISH_PATH
from chessai.evaluation.bayeselo_runner import BayesEloRunner
from chessai.evaluation.match import Network, Stockfish, require_stockfish, run_match, tally
from chessai.evaluation.pgn import make_pgn
from chessai.game.openings import ARENA_OPENINGS
from chessai.utils.paths import ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--players", required=True, help="comma-separated name:path of networks")
    ap.add_argument("--anchors-json", default=os.path.join(ROOT, "assets", "anchors.json"))
    ap.add_argument("--stockfish", default=STOCKFISH_PATH)
    ap.add_argument("--games", type=int, default=184, help="per pairing")
    ap.add_argument("--workers", type=int, default=EVAL_WORKERS)
    ap.add_argument("--sims", type=int, default=EVAL_SIMULATIONS)
    ap.add_argument("--max-moves", type=int, default=300, help="plies; then the game is a draw")
    ap.add_argument("--out-dir", default=f"local/rr_{int(time.time())}")
    args = ap.parse_args()

    require_stockfish(args.stockfish)
    mp.set_start_method("spawn")
    os.makedirs(args.out_dir, exist_ok=True)
    config = json.load(open(args.anchors_json))
    anchor = config["anchors"]["A_low"]
    if "needs_recalibration" in config:
        print(f"⚠️ {args.anchors_json}: {config['needs_recalibration']}")

    networks = [(name, Network(path, args.sims)) for name, path in (p.split(":", 1) for p in args.players.split(","))]
    pairings = list(itertools.combinations(networks, 2)) + [
        (n, ("A_low", Stockfish(anchor["uci_elo"], nodes=anchor["nodes"], path=args.stockfish))) for n in networks]
    print(f"{len(networks)} networks + A_low, {len(pairings)} pairings of {args.games} games, {args.sims} simulations")

    combined = os.path.join(args.out_dir, "all_games.pgn")
    with open(combined, "w") as f:
        for (name_a, a), (name_b, b) in pairings:
            results = run_match(a, b, args.games, args.workers, args.max_moves, f"{name_a} v {name_b}",
                                openings=ARENA_OPENINGS)
            for r in results:
                white, black = (name_a, name_b) if r.first_is_white else (name_b, name_a)
                print(make_pgn(white, black, r.result, r.moves), file=f, end="\n\n", flush=True)
            print(f"{name_a} v {name_b}: {tally(results)}")

    ratings = BayesEloRunner().ratings(combined)
    if not ratings or "A_low" not in ratings:
        raise SystemExit("BayesElo gave no rating for A_low")
    offset = anchor["elo"] - ratings["A_low"]["elo"]
    for r in ratings.values():
        r["elo"] += offset
    print(f"\n=== Elo (BayesElo, A_low fixed at {anchor['elo']}, 95% intervals) ===")
    for name, r in sorted(ratings.items(), key=lambda item: -item[1]["elo"]):
        print(f"  {name:<20} {r['elo']:>5}  +{r['plus']} -{r['minus']}  ({r['games']} games)")
    ladder = os.path.join(args.out_dir, "ladder.json")
    json.dump(ratings, open(ladder, "w"), indent=2)
    print(f"\nGames: {combined}\nRatings: {ladder}")


if __name__ == "__main__":
    main()
