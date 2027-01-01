"""The network's input: the C++ encoder must describe the game that python-chess sees, also inside the search."""
import common
from chessai import mcts_engine_cpp
import numpy as np
import pytest
from chessai.game.chess_env import ChessGame
from chessai.game.move_encoding import move_to_index
from chessai.search.mcts_worker_cpp import cpp_board

import autopsy


def boards_after_each_move(fen, moves):
    game, boards = ChessGame(fen), []
    for uci in moves.split():
        assert game.push(uci)
        boards.append(game.board.copy())
    return game, boards


def placement(frame):
    return autopsy.decode_board(np.concatenate([frame, np.zeros((106, 8, 8))])).board_fen()


def check_planes(planes, game, boards):
    """boards: the positions after each move, oldest first."""
    board = autopsy.decode_board(planes)
    for part in ("turn", "castling_rights", "ep_square"):
        assert getattr(board, part) == getattr(game.board, part), part
    assert np.allclose(planes[118], min(game.board.halfmove_clock, 100) / 100)
    assert np.allclose(planes[119], min(game.board.fullmove_number, 400) / 400)
    # frame 0: the position. Frame 1: again. Frames 2-7: the ones before it, without the starting position.
    shown = ([game.board] + boards[::-1] + [None] * 8)[:8]
    for k, want in enumerate(shown):
        frame = planes[14 * k:14 * k + 14]
        assert placement(frame) == (want.board_fen() if want else "8/8/8/8/8/8/8/8"), f"frame {k}"
        for plane, times in ((12, 2), (13, 3)):
            marked = bool(want and want.is_repetition(times))
            assert (frame[plane] == marked).all(), f"frame {k}: 'seen {times} times' should be {marked}"


@pytest.mark.parametrize("fen, moves", [(c["fen"], c["moves"]) for c in common.CASES] + [
    ("r3k2r/8/8/8/8/8/6p1/R3K2R w Kq - 12 40", ""),
    ("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1", ""),    # an en passant square that no pawn can use
    ("4k3/P7/8/8/8/8/8/4K3 w - - 3 60", "a7a8q e8d7"),
], ids=[c["name"] for c in common.CASES] + ["fen-castling-and-clocks", "fen-en-passant", "fen-with-moves"])
def test_planes_match_python_chess(fen, moves):
    game, boards = boards_after_each_move(fen, moves)
    board = cpp_board(game.board)
    check_planes(board.to_tensor(), game, boards)
    assert sorted(board.legal_moves()) == sorted(game.legal_moves())


@pytest.mark.parametrize("start, line", [
    ("", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"),
    ("e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1", "f8e7 f1e1 b7b5 a4b3 d7d6 c2c3"),
    ("g1f3 g8f6 f3g1", "f6g8 g1f3 e7e5 f3e5"),    # a repeated position in the leaves' history
], ids=["from-the-start", "mid-game", "repetition"])
def test_leaves_look_like_training_data(start, line):
    """In search, every position must reach the network with the planes that self-play saves for it."""
    game, _ = boards_after_each_move(None, start)
    board, expected = cpp_board(game.board), []
    for uci in line.split():
        game.push(uci)
        expected.append(cpp_board(game.board).to_tensor())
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
    for ply, (got, want) in enumerate(zip(seen, expected, strict=True), 1):
        assert np.array_equal(got, want), f"leaf {ply} plies below the root"
