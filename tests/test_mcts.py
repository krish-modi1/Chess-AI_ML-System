"""How the C++ search explores the tree."""
import common  # noqa: F401  sets the search settings before the engine loads
import numpy as np
import pytest
from chessai import mcts_engine_cpp
from chessai.game.chess_env import ChessGame
from chessai.game.move_encoding import move_to_index


def one_move_policy(board):
    """All the probability on one legal move. Every other move gets about e^-60."""
    policy = np.full(4672, -30, np.float32)
    policy[move_to_index(min(board.legal_moves()))] = 30
    return policy


def test_noise_only_at_the_root():
    """Self-play's exploration is the root noise. Below the root the search must follow its formula: with all the
    probability on one move and equal values, it never tries another."""
    root, expected = ChessGame(), set()
    for first in root.legal_moves():
        game = ChessGame()
        game.push(first)
        for _ in range(40):
            expected.add(game.board.board_fen())
            game.push(min(game.legal_moves()))
    reached = []

    def evaluate(leaves):
        reached.extend(leaf.fen().split()[0] for leaf in leaves)
        return np.stack([one_move_policy(leaf) for leaf in leaves]), np.zeros(len(leaves), np.float32)

    engine = mcts_engine_cpp.MCTSEngine(400, 1)
    engine.search(mcts_engine_cpp.ChessBoard(), one_move_policy(root), 0.0, 0, evaluate, True)
    strays = {fen for fen in reached if fen not in expected}
    assert not strays, f"{len(strays)} of {len(reached)} positions came from random moves below the root"


def test_policy_is_the_visit_distribution_at_any_temperature():
    """The network trains on this policy. It used to be one-hot at temperature 0, so on most of each game."""
    def evaluate(leaves):
        return np.zeros((len(leaves), 4672), np.float32), np.zeros(len(leaves), np.float32)

    policies = {}
    for temperature in (0.0, 0.5, 1.0):
        engine = mcts_engine_cpp.MCTSEngine(100, 1)
        move, policies[temperature] = engine.search(
            mcts_engine_cpp.ChessBoard(), np.linspace(0, 3, 4672, dtype=np.float32), temperature, 0, evaluate, False)
        if temperature == 0:
            assert policies[0.0][move_to_index(move)] == policies[0.0].max()
    visits = policies[1.0] * 100
    assert np.allclose(visits, visits.round(), atol=1e-4) and (visits > 0.5).sum() > 1
    assert np.array_equal(policies[0.0], policies[1.0]) and np.array_equal(policies[0.5], policies[1.0])


@pytest.mark.parametrize("broken", [np.nan, np.inf, -np.inf])
def test_broken_network_outputs_count_as_an_unlikely_move(broken):
    """A network that overflows gives NaN or Inf. The engine replaces them by -10, unless the compiler was told that
    they never occur: -ffast-math alone removes the check."""
    def search(value):
        policy = np.linspace(0, 3, 4672, dtype=np.float32)
        policy[[move_to_index("e2e4"), move_to_index("a2a3")]] = value
        engine = mcts_engine_cpp.MCTSEngine(200, 1)
        move, visits = engine.search(mcts_engine_cpp.ChessBoard(), policy, 0.0, 0,
                                     lambda leaves: (np.stack([policy] * len(leaves)), np.zeros(len(leaves), np.float32)),
                                     False)
        return move, visits.tolist()

    assert search(broken) == search(-10)


@pytest.mark.parametrize("fen, stalemates", [
    ("1Rr5/8/4p1k1/2b1p3/4Pp2/5Pp1/6P1/7K b - - 1 55", "c8b8"),     # calibration of iteration 118, game 8
    ("7k/6p1/5pP1/4pP2/2B1P3/4P1K1/8/1rR5 w - - 1 55", "c1b1"),     # the same with the colours swapped
])
def test_stalemate_counts_as_a_draw(fen, stalemates):
    """A stalemate is worth 0 to both sides: less than a won position and more than a lost one."""
    mover = fen.split()[1]

    def search(value_for_mover):
        """The stalemating move's share of the visits and the value of the position, if every other one has this value."""
        def evaluate(leaves):
            values = [value_for_mover if leaf.fen().split()[1] == mover else -value_for_mover for leaf in leaves]
            return np.zeros((len(leaves), 4672), np.float32), np.array(values, np.float32)

        engine = mcts_engine_cpp.MCTSEngine(800, 8)
        move, policy = engine.search(mcts_engine_cpp.ChessBoard(fen), np.zeros(4672, np.float32), 0.0, 0, evaluate, False)
        return move, policy[move_to_index(stalemates)], engine.last_search_value

    move, share, value = search(0.9)
    assert move != stalemates and share < 0.05 and value > 0.8
    move, share, value = search(-0.9)
    assert move == stalemates and share > 0.8 and -0.2 < value <= 0
