"""tools/data_checks/autopsy.py must pass a clean game and notice each kind of damage."""
import sys

import common  # noqa: F401  first: hides the GPU and loads the recipe
import numpy as np
import pytest
from chessai.training.aux_labels import labels_from_game, labels_from_rows
from chessai.training import trainer
from chessai.game.chess_env import ChessGame
from chessai.game.move_encoding import move_to_index
from chessai.search.mcts_worker_cpp import cpp_board

import autopsy


@pytest.fixture
def game():
    """Fool's mate, saved the way self-play does it. Black mates on the last stored row."""
    board, states, policies = ChessGame(), [], []
    for uci in "f2f3 e7e5 g2g4 d8h4".split():
        states.append(cpp_board(board.board).to_tensor())
        policies.append(np.eye(1, 4672, move_to_index(uci), dtype=np.float32)[0])
        assert board.push(uci)
    states, policies, values = np.array(states), np.array(policies), np.array([2, 0, 2, 0], np.int8)
    played = policies.argmax(axis=1)
    material, plies_left, reply = labels_from_game(board.board, played, np.arange(4), [False, True, False, True])
    return dict(states=states, policies=policies, values=values, qvals=np.zeros(4, np.float32),
                played=played, material=material, plies_left=plies_left, reply=reply)


def failures(tmp_path, game):
    np.savez_compressed(tmp_path / "game.npz", **game)
    return " | ".join(autopsy.check_game(str(tmp_path / "game.npz"))["fails"])


def test_clean_game(tmp_path, game):
    assert failures(tmp_path, game) == ""


def _wrong_move(g):
    g["policies"][1] = np.roll(g["policies"][1], 73 * 8)    # e7e5 becomes a blocked move by the king on e8


DAMAGE = {
    "NaN": lambda g: g["policies"].__setitem__((0, 0), np.nan),
    "shape and dtype of values": lambda g: g.update(values=g["values"].astype(np.int64)),
    "sums to 1": lambda g: g["policies"].__imul__(0.5),
    "non-negative": lambda g: g["policies"].__setitem__((0, 0), -0.1),
    "only on legal moves": _wrong_move,
    "agree on one game result": lambda g: g["values"].__setitem__(1, 2),
    "side that mates is labelled as winning": lambda g: g.update(values=2 - g["values"]),
    "one piece per square": lambda g: g["states"].__setitem__((2, 1, 1, 0), 1),
    "one king each": lambda g: g["states"].__setitem__((2, 5), 0),
    "castling rights match": lambda g: g["states"].__setitem__((0, slice(0, 6), 0, 7), 0),
    "turn and clock planes are uniform": lambda g: g["states"].__setitem__((1, 117, 0, 0), 0),
    "ply increases": lambda g: g["states"].__setitem__((3, 117), 0),
    "en passant plane": lambda g: g["states"].__setitem__((2, 116, 0, 0), 1),
    "history frames match": lambda g: g["states"].__setitem__((3, slice(28, 42)), g["states"][0, :14]),
    "history has a frame": lambda g: g["states"].__setitem__((3, slice(14, 28)), 0),
    "history repetition planes": lambda g: g["states"].__setitem__((3, 26), 1),
    "reply is the move of the next row": lambda g: g["reply"].__setitem__(0, 5),
    "reply is legal": lambda g: g["reply"].__setitem__(0, 5),
    "plies_left counts plies": lambda g: g["plies_left"].__setitem__(0, 0.5),
    "material is that of the final position": lambda g: g["material"].__setitem__(0, 0.5),
    "played move is legal": lambda g: g["played"].__setitem__(1, 5),
    "missing values": lambda g: g.pop("values"),
}


@pytest.mark.parametrize("expected", DAMAGE)
def test_damage_is_reported(tmp_path, game, expected):
    DAMAGE[expected](game)
    assert expected in failures(tmp_path, game)


def test_labels_of_older_files(game):
    """Rows 0, 1 and 3: the reply is known only where the next row is the next ply."""
    rows = [0, 1, 3]
    material, plies_left, reply = labels_from_rows(game["states"][rows], game["policies"][rows])
    assert reply.tolist() == [game["played"][1], -1, -1]
    np.testing.assert_allclose(plies_left, [0.03, 0.02, 0])
    np.testing.assert_allclose(material, 0)


def test_flip(tmp_path, game, monkeypatch):
    np.savez_compressed(tmp_path / "game.npz", **game)
    monkeypatch.setattr(trainer, "MAX_POSITIONS_PER_GAME", 2)    # the check must not depend on training settings
    assert autopsy.check_flip(str(tmp_path / "game.npz")) is None
    monkeypatch.setattr(trainer, "_H_FLIP_PERM", trainer.torch.arange(4672))
    assert "policy" in autopsy.check_flip(str(tmp_path / "game.npz"))


def test_elo_estimate():
    assert autopsy.elo_estimate(5, 10, 5, 2000)[0] == 2000
    elo, low, high = autopsy.elo_estimate(150, 0, 50, 2000)
    assert elo == pytest.approx(2190.8, abs=0.1) and low < elo < high
    assert autopsy.elo_estimate(4, 0, 0, 2000)[0] is None


def test_exit_code(tmp_path, game, monkeypatch, capsys):
    run = tmp_path / "data/self_play/iter_1"
    run.mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["autopsy.py", str(run)])
    assert autopsy.main() == 2
    np.savez_compressed(run / "game.npz", **game)
    assert autopsy.main() == 0
    _wrong_move(game)
    np.savez_compressed(run / "game.npz", **game)
    assert autopsy.main() == 1
    assert "only on legal moves" in capsys.readouterr().out
