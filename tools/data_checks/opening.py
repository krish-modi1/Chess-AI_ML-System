"""Which opening a self-play game played, for the data checks."""
import hashlib

import numpy as np

OPENING_PLY = 8    # the length of the book lines in assets/openings_suite.txt


def opening_signature(states):
    """A hash of the pieces after OPENING_PLY plies, or None if the game does not show that position.

    Under playout cap a game does not store every ply, but each row also holds the 6 positions before it: at ply t,
    frame k is ply t - k + 1. The first row is no use: book games store their opening, so it is the starting position."""
    plies = 2 * (np.rint(states[:, 119, 0, 0] * 400).astype(int) - 1) + (states[:, 117, 0, 0] == 1)
    for row in np.flatnonzero((plies >= OPENING_PLY) & (plies <= OPENING_PLY + 6)):
        k = plies[row] - OPENING_PLY + 1
        return hashlib.md5(states[row, 14 * k:14 * k + 12].astype(bool).tobytes()).digest()[:10]
    return None
