"""tools/data_checks/opening.py: games with the same first 8 plies share a signature, whatever rows they store."""
import common
from chessai.game.chess_env import ChessGame
from chessai.search.mcts_worker_cpp import cpp_board

import opening

ITALIAN = "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6"
ENGLISH = "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5"


def signature(line, rest, stored=range(99)):
    game, states = ChessGame(), []
    for ply, uci in enumerate((line + " " + rest).split()):
        if ply in stored:
            states.append(cpp_board(game.board).to_tensor())
        assert game.push(uci)
    return opening.opening_signature(common.np.array(states))


def test_signature():
    italian = signature(ITALIAN, "d2d3 d7d6 e1g1 e8g8 f1e1 a7a6 a2a4 h7h6")
    assert italian == signature(ITALIAN, "d2d4 e5d4 c3d4")          # the games differ later
    assert italian == signature(ITALIAN, "d2d3 d7d6 e1g1 e8g8 f1e1 a7a6 a2a4 h7h6", stored=[0, 3, 14])
    assert italian != signature(ENGLISH, "c4d5 f6d5 f1g2")          # the first rows are the same: a book game
    assert signature("f2f3 e7e5 g2g4", "d8h4") is None
