"""C++ move generation against known node counts from the starting position."""
from chessai import mcts_engine_cpp
import pytest


def perft(board, depth):
    if depth == 0:
        return 1
    count = 0
    for uci in board.legal_moves():
        child = board.copy()
        child.push(uci)
        count += perft(child, depth - 1)
    return count


@pytest.mark.parametrize("depth, nodes", [
    (1, 20), (2, 400), (3, 8_902), (4, 197_281), (5, 4_865_609),
])
def test_perft(depth, nodes):
    assert perft(mcts_engine_cpp.ChessBoard(), depth) == nodes
