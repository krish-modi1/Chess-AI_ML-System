"""Board and move display shared by the play_* scripts."""
import chess


def board_to_string(board: chess.Board) -> str:
    """Return a compact 8-line ASCII board with rank/file labels."""
    rows = []
    for rank in range(7, -1, -1):
        row = f"  {rank + 1} "
        for file in range(8):
            sq = chess.square(file, rank)
            piece = board.piece_at(sq)
            row += (piece.symbol() if piece else ".") + " "
        rows.append(row)
    rows.append("    a b c d e f g h")
    return "\n".join(rows)


def uci_to_san(board: chess.Board, uci: str) -> str:
    """Convert a UCI string to SAN notation for display."""
    try:
        return board.san(chess.Move.from_uci(uci))
    except Exception:
        return uci
