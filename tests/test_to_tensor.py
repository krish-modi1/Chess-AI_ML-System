"""The C++ encoder (search) must agree with the Python encoder (saved training data)."""
import collections

import common
from chessai import mcts_engine_cpp
import numpy as np
import pytest
from chessai.game.chess_env import ChessGame
from chessai.game.move_encoding import move_to_index
from chessai.search.mcts_worker_cpp import cpp_board


def boards(moves):
    cpp, py = mcts_engine_cpp.ChessBoard(), ChessGame()
    for uci in moves.split():
        assert cpp.push(uci) and py.push(uci)
    return cpp, py


def assert_same(cpp, py, where=""):
    bad = sorted({int(plane) for plane in np.argwhere(np.abs(cpp - py) > 1e-5)[:, 0]})
    assert not bad, f"{where}planes differ: {bad}"


@pytest.mark.parametrize("moves", ["", "e2e4 e7e5 d2d4", "e2e4 d7d5"], ids=["start", "three-moves", "en-passant"])
def test_current_position(moves):
    cpp, py = boards(moves)
    history = slice(14, 112)
    assert_same(np.delete(cpp.to_tensor(), history, 0), np.delete(py.to_tensor(), history, 0))


@pytest.mark.parametrize("start, line", [
    ("", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"),
    ("e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1", "f8e7 f1e1 b7b5 a4b3 d7d6 c2c3"),
], ids=["from-the-start", "mid-game"])
def test_leaves_look_like_training_data(start, line):
    """In search, every position must reach the network with the planes that self-play saves for it."""
    board, game = boards(start)
    history = collections.deque(maxlen=7)
    replayed = ChessGame()
    for uci in start.split():
        replayed.push(uci)
        history.appendleft(replayed.board.copy())
    expected = []
    for uci in line.split():
        game.push(uci)
        history.appendleft(game.board.copy())
        expected.append(game.to_tensor(list(history)))
    moves, seen = line.split(), []

    def follow_the_line(leaves):    # one leaf per call; its policy makes the search go one move deeper
        seen.append(leaves[0].to_tensor())
        return spike(len(seen)), np.zeros(1, np.float32)

    def spike(ply):
        policy = np.zeros((1, 4672), np.float32)
        if ply < len(moves):
            policy[0, move_to_index(moves[ply])] = 30
        return policy

    engine = mcts_engine_cpp.MCTSEngine(len(moves), 1)
    engine.search(board, spike(0)[0], 0.0, 0, follow_the_line, False)
    for ply, (cpp, py) in enumerate(zip(seen, expected, strict=True), 1):
        assert_same(cpp, py, f"leaf {ply} plies below the root: ")


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Known bug, audit 4.1: Python zeroes the repetition planes of history frames, C++ fills them")
def test_repeated_position_in_history():
    case = next(c for c in common.CASES if c["name"] == "hist_repeat_2_then_move")
    py, py_hist, cpp = common.replay(case)
    assert_same(cpp.to_tensor(), py.to_tensor(py_hist))


@pytest.mark.parametrize("fen, moves", [
    ("r3k2r/8/8/8/8/8/6p1/R3K2R w Kq - 12 40", ""),
    ("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1", ""),    # an en passant square that no pawn can use
    ("4k3/P7/8/8/8/8/8/4K3 w - - 3 60", "a7a8q e8d7"),
], ids=["castling-and-clocks", "en-passant", "with-moves"])
def test_search_starts_from_the_games_position(fen, moves):
    game, history = ChessGame(fen), collections.deque(maxlen=7)
    for uci in moves.split():
        assert game.push(uci)
        history.appendleft(game.board.copy())
    board = cpp_board(game.board)
    assert_same(board.to_tensor(), game.to_tensor(list(history)))
    assert sorted(board.legal_moves()) == sorted(game.legal_moves())
