"""
Targets of the auxiliary heads (see local/plans/auxiliary-targets.md), one row per stored position, seen from the
side to move:
  material : final material margin / 10, clipped to [-1, 1]   (who ends up ahead)
  plies    : plies played after this position's own move / 100, clipped to [0, 1]   (how close the end is)
  reply    : policy index of the opponent's answer to the move played here, -1 if there was none (masked in the loss)
"""
import chess
import numpy as np

PIECE_VALUES = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0, chess.ROOK: 5.0, chess.QUEEN: 9.0}
MATERIAL_SCALE = 10.0   # about a queen and a pawn saturates the signal
PLIES_SCALE = 100.0


def _labels(final_margin_white, black, plies_after):
    material = np.where(black, -final_margin_white, final_margin_white) / MATERIAL_SCALE
    return (np.clip(material, -1.0, 1.0).astype(np.float32),
            np.clip(plies_after / PLIES_SCALE, 0.0, 1.0).astype(np.float32))


def labels_from_game(final_board, move_indices, ply, black):
    """For self-play, which knows the whole game. Under playout cap only some positions are stored, so `ply` and
    `black` describe those, while move_indices holds the policy index of every move played.
    Returns (material, plies, reply)."""
    ply, moves = np.asarray(ply), np.append(move_indices, -1).astype(np.int64)
    margin = sum(value * (len(final_board.pieces(piece, chess.WHITE)) - len(final_board.pieces(piece, chess.BLACK)))
                 for piece, value in PIECE_VALUES.items())
    material, plies = _labels(margin, np.asarray(black), len(move_indices) - 1 - ply)
    return material, plies, moves[ply + 1]


def labels_from_rows(states, policies):
    """For games saved before self-play stored `played`. Their file does not say which moves were played between two
    rows, so: the end of the game is the last row, and there is a reply only where the next row is the next ply (then
    it is that row's most visited move). Returns (material, plies, reply)."""
    black = states[:, 117, 0, 0] == 1
    ply = 2 * np.rint(states[:, 119, 0, 0] * 400).astype(np.int64) + black
    counts = states[-1, :12].sum(axis=(1, 2))
    margin = sum(value * (counts[piece - 1] - counts[piece + 5]) for piece, value in PIECE_VALUES.items())
    material, plies = _labels(margin, black, ply[-1] - ply)
    reply = np.full(len(states), -1, dtype=np.int64)
    reply[:-1] = np.where(np.diff(ply) == 1, policies[1:].argmax(axis=1), -1)
    return material, plies, reply
