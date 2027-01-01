#!/usr/bin/env python3
"""
Self-play: our AI plays both sides using the W2 C++ chess board.
Two independent MCTS workers (one per side) each build their own tree.

Usage:  python tools/play/play_self.py [options]

Options:
  --sims N     MCTS simulations per move (default 200)
  --moves N    Max half-moves before draw (default 80)
  --temp F     Move temperature — higher = more exploration (default 0.5)
  --seed-w N   RNG seed for White (default 0)
  --seed-b N   RNG seed for Black (default 1)
"""
import sys, os, queue, argparse

import torch
import chess

from chessai.evaluation.match import SearchPlayer, play_game
from chessai.search.mcts_worker_cpp import MCTSWorker
from chessai.model.cnn import ChessCNN
from chessai.utils.paths import MODEL_DIR

from board_display import board_to_string, uci_to_san


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--moves", type=int, default=80)
    parser.add_argument("--temp", type=float, default=0.5)
    parser.add_argument("--seed-w", type=int, default=0)
    parser.add_argument("--seed-b", type=int, default=1)
    args = parser.parse_args()

    # ── Load model (shared by both sides) ────────────────────────────────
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

    # ── Two independent MCTS workers, one per side ───────────────────────
    def make_player(seed):
        worker = MCTSWorker(
            worker_id=seed,
            input_queue=queue.Queue(),
            output_queue=queue.Queue(),
            simulations=args.sims,
            batch_size=8,
            seed=seed,
        )
        return SearchPlayer(worker, model, temperature=args.temp)

    print(f"\n{'=' * 60}")
    print(f"  AI (White, seed={args.seed_w})  vs  AI (Black, seed={args.seed_b})")
    print(f"  {args.sims} sims/move  |  temperature {args.temp}  |  max {args.moves} half-moves")
    print(f"{'=' * 60}")

    pgn_moves = []

    def show(game, uci):
        board = game.board
        side = "White" if board.turn == chess.WHITE else "Black"
        pgn_moves.append(uci_to_san(board, uci))
        print(f"\n{'─' * 60}")
        print(f"  Move {board.fullmove_number} — {side}")
        print(board_to_string(board))
        print(f"\n  {side} plays: {pgn_moves[-1]} ({uci})")

    game, result = play_game(make_player(args.seed_w), make_player(args.seed_b), args.moves, on_move=show)

    # ── Final board + result ──────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(board_to_string(game.board))
    verdict = result if game.is_over else f"Move limit reached ({args.moves} half-moves) — draw"

    # Print PGN-style move list
    pgn = ""
    for i, move in enumerate(pgn_moves):
        if i % 2 == 0:
            pgn += f"{i // 2 + 1}. {move} "
        else:
            pgn += f"{move}  "
    print(f"\n  Result: {verdict}")
    print(f"\n  PGN:\n  {pgn.strip()}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
