"""The C++ encoder (search) must agree with the Python encoder (saved training data)."""
import chess
import common
from chessai import mcts_engine_cpp
import numpy as np
import pytest
from chessai.game.chess_env import ChessGame


def boards(moves):
    cpp, py = mcts_engine_cpp.ChessBoard(), ChessGame()
    for uci in moves.split():
        assert cpp.push(uci) and py.push(uci)
    return cpp, py


def assert_same(cpp, py):
    bad = sorted({int(plane) for plane in np.argwhere(np.abs(cpp - py) > 1e-5)[:, 0]})
    assert not bad, f"planes differ: {bad}"


@pytest.mark.parametrize("moves", ["", "e2e4 e7e5 d2d4", "e2e4 d7d5"], ids=["start", "three-moves", "en-passant"])
def test_no_history(moves):
    cpp, py = boards(moves)
    assert_same(cpp.to_tensor(), py.to_tensor())


def test_one_history_frame():
    cpp, py = boards("e2e4 e7e5 d2d4")
    assert_same(cpp.to_tensor([mcts_engine_cpp.ChessBoard()]), py.to_tensor([chess.Board()]))


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Known bug, audit 4.1: Python zeroes the repetition planes of history frames, C++ fills them")
def test_repeated_position_in_history():
    case = next(c for c in common.CASES if c["name"] == "hist_repeat_2_then_move")
    py, py_hist, cpp, cpp_hist = common.replay(case)
    assert_same(cpp.to_tensor(cpp_hist), py.to_tensor(py_hist))
