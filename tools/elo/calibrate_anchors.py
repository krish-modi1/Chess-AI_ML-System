#!/usr/bin/env python3
"""Calibrate fixed-NODES Stockfish anchors against the UCI-1320 reference point, then
write a frozen anchors.json the Elo harness uses. Fast (SF-vs-SF, no model inference).

The node-limited SF (`go nodes N`) is reproducible across machines/versions — unlike UCI_Elo
(CCRL-scaled, 120s+1s, floored at 1320). We tie the scale ONCE to UCI-1320 (the one human-
meaningful point where we measured the model), then anchors are node-defined and frozen forever.

NEEDS RECALIBRATION: assets/anchors.json is from Stockfish 16.1. Run this again with the Stockfish 16 AVX2 build
(scripts/build_stockfish.sh) before relying on it.

Usage (from repo root):
    python3 tools/elo/calibrate_anchors.py \
        --games 30 \
        --nodes 2,8,24,64,128,256,512,1024 --targets 1200,1450,1750
"""
import argparse, json, math

from chessai.config import STOCKFISH_PATH
from chessai.evaluation.match import STOCKFISH_VERSION, StockfishPlayer, play_game

ap = argparse.ArgumentParser()
ap.add_argument("--stockfish", default=STOCKFISH_PATH, help="Stockfish 16 (default: $STOCKFISH_PATH)")
ap.add_argument("--ref-elo", type=int, default=1320, help="UCI_Elo reference (our one human-meaningful tie)")
ap.add_argument("--ref-movetime", type=float, default=0.05, help="seconds/move for the UCI reference SF")
ap.add_argument("--games", type=int, default=30, help="games per node level (vs the ref)")
ap.add_argument("--nodes", default="2,8,24,64,128,256,512,1024", help="node levels to sweep")
ap.add_argument("--targets", default="1200,1450,1750", help="target Elos to pick anchors for")
ap.add_argument("--max-moves", type=int, default=240, help="plies; then the game is a draw")
# NOT anchors.json. This script emits a sweep schema ({"anchors": [{"name": "A1", ...}]}) that
# round_robin_elo.py cannot read (it wants {"anchors": {"A_low": {"uci_elo": ..., "nodes": ...}}}),
# and anchors.json is the FROZEN scale pin — every Elo ever rated is relative to it. Defaulting
# --out there meant one re-run silently destroyed the pin AND broke the ladder. Write the sweep
# somewhere harmless; transcribe by hand into anchors.json only on a deliberate re-anchor.
ap.add_argument("--out", default="assets/anchors.sweep.json")
args = ap.parse_args()

SF = args.stockfish
node_levels = [int(x) for x in args.nodes.split(",")]
targets = [int(x) for x in args.targets.split(",")]

def score_to_elo(p, ref):
    """Logistic Elo of a player scoring p vs a `ref`-Elo opponent."""
    p = min(max(p, 0.5 / args.games), 1 - 0.5 / args.games)   # clamp off the 0/1 rails
    return ref + 400.0 * math.log10(p / (1 - p))

print(f"Stockfish: {SF}  |  ref = UCI_Elo {args.ref_elo} @ {args.ref_movetime}s/mv  |  {args.games} games/level")
print(f"{'nodes':>7} {'score':>7} {'est_Elo':>8}")
print("-" * 26)
curve = []   # (nodes, elo)
for N in node_levels:
    node_eng = StockfishPlayer(None, nodes=N, path=SF)    # full-strength search, limited to N nodes
    ref_eng = StockfishPlayer(args.ref_elo, seconds=args.ref_movetime, path=SF)
    pts = 0.0
    for g in range(args.games):
        node_is_white = g % 2 == 0
        _, result = play_game(*((node_eng, ref_eng) if node_is_white else (ref_eng, node_eng)), args.max_moves)
        pts += 0.5 if result == "1/2-1/2" else float((result == "1-0") == node_is_white)
    node_eng.close(); ref_eng.close()
    p = pts / args.games
    elo = score_to_elo(p, args.ref_elo)
    curve.append((N, elo))
    print(f"{N:>7} {p:>7.3f} {elo:>8.0f}")

# Pick the node level whose estimated Elo is closest to each target.
anchors = []
for t in targets:
    N, elo = min(curve, key=lambda ne: abs(ne[1] - t))
    anchors.append({"name": f"A{len(anchors)+1}", "nodes": N, "elo": round(elo)})

cfg = {"sf_version": STOCKFISH_VERSION, "ref_elo": args.ref_elo, "calibrated_with_games": args.games,
       "sweep": [{"nodes": N, "elo": round(e)} for N, e in curve], "anchors": anchors}
with open(args.out, "w") as f:
    json.dump(cfg, f, indent=2)
print(f"\nPicked anchors (closest to {targets}):")
for a in anchors:
    print(f"  {a['name']}: nodes={a['nodes']}  Elo≈{a['elo']}")
print(f"Wrote {args.out}")
