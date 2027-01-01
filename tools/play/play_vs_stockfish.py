#!/usr/bin/env python3
"""
Plays our AI (using the W2 C++ chess board) against Stockfish.

Usage:
  python tools/play/play_vs_stockfish.py [options]

Options:
  --sims N        MCTS simulations per AI move (default 200)
  --elo N         Stockfish ELO limit (default 1320, the lowest)
  --ai-color W|B  Which color our AI plays (default W)
  --moves N       Max half-moves before declaring draw (default 80)
  --stockfish P   Path of Stockfish 16 (default: $STOCKFISH_PATH)
"""
import sys, os, queue, argparse

import torch
import chess

from chessai.config import STOCKFISH_PATH
from chessai.evaluation.match import SearchPlayer, StockfishPlayer, play_game
from chessai.search.mcts_worker_cpp import MCTSWorker
from chessai.model.cnn import ChessCNN
from chessai.utils.paths import MODEL_DIR

from board_display import board_to_string, uci_to_san


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--elo", type=int, default=1320)
    parser.add_argument("--ai-color", choices=["W", "B"], default="W")
    parser.add_argument("--moves", type=int, default=80)
    parser.add_argument("--stockfish", default=STOCKFISH_PATH)
    args = parser.parse_args()

    # ── Load our model ───────────────────────────────────────────────────
    model_path = os.path.join(MODEL_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print(f"ERROR: model not found at {model_path}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model ... (device: {device})")
    model = ChessCNN()
    state = torch.load(model_path, map_location=device)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # ── MCTS worker (search_direct doesn't use the queues) ───────────────
    worker = MCTSWorker(
        worker_id=0,
        input_queue=queue.Queue(),
        output_queue=queue.Queue(),
        simulations=args.sims,
        batch_size=8,
        seed=42,
    )

    sf = StockfishPlayer(args.elo, seconds=0.5, path=args.stockfish)

    ai_is_white = (args.ai_color == "W")
    ai_label = f"Our AI ({args.sims} sims)"
    sf_label = f"Stockfish ELO {args.elo}"

    print(f"\n{'=' * 60}")
    print(f"  {'White':30s}  vs  {'Black':20s}")
    print(f"  {(ai_label if ai_is_white else sf_label):30s}  vs  {(sf_label if ai_is_white else ai_label):20s}")
    print(f"{'=' * 60}")

    def show(game, uci):
        board = game.board
        ai_turn = (board.turn == chess.WHITE) == ai_is_white
        print(f"\n{'─' * 60}")
        print(f"  Move {board.fullmove_number} — {'White' if board.turn else 'Black'}  ({'AI' if ai_turn else 'Stockfish'})")
        print(board_to_string(board))
        print(f"\n  {'AI' if ai_turn else 'Stockfish'} plays: {uci_to_san(board, uci)} ({uci})")

    ai = SearchPlayer(worker, model)
    try:
        game, result = play_game(*((ai, sf) if ai_is_white else (sf, ai)), args.moves, on_move=show)
    finally:
        sf.close()

    print(f"\n{'=' * 60}")
    print(board_to_string(game.board))
    if not game.is_over:
        verdict = f"Move limit reached ({args.moves} half-moves) — draw."
    elif result == "1/2-1/2":
        verdict = f"Draw.  ({result})"
    else:
        verdict = f"{'Our AI wins!' if (result == '1-0') == ai_is_white else 'Stockfish wins.'}  ({result})"
    print(f"\n  {verdict}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
