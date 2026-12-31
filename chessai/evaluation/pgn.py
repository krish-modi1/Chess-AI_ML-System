"""Turns a finished game into PGN."""
from datetime import datetime

import chess
import chess.pgn


def make_pgn(white, black, result, moves, **headers):
    """moves: UCI strings from the starting position. A move that does not parse is left out."""
    pgn = chess.pgn.Game()
    pgn.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
    pgn.headers["White"] = white
    pgn.headers["Black"] = black
    pgn.headers["Result"] = result
    for name, value in headers.items():
        pgn.headers[name] = value
    node = pgn
    for m in moves:
        try:
            node = node.add_variation(chess.Move.from_uci(m))
        except Exception:
            pass
    return pgn
