"""assets/openings_suite.txt, which both the self-play book and the arena use."""
import collections

import chess
import pytest

from chessai.game import openings
from chessai.game.chess_env import ChessGame

LINES = [line.strip() for line in open(openings.OPENING_SUITE) if line.strip() and not line.startswith("#")]


def wasted_move(line):
    """A move that a later move takes back, unless it was a capture (such as g1f3 ... f3g1)."""
    board, quiet = chess.Board(), set()
    for uci in line.split():
        move = chess.Move.from_uci(uci)
        if uci[2:4] + uci[:2] in quiet:
            return uci
        if not board.is_capture(move):
            quiet.add(uci[:4])
        board.push(move)
    return None


def test_pipeline_uses_the_suite():
    assert openings.OPENING_BOOK == LINES
    assert openings.ARENA_OPENINGS is openings.OPENING_BOOK


@pytest.mark.parametrize("content", [None, "", "# only a comment\n"])
def test_fallback_without_a_suite(content, tmp_path, monkeypatch):
    path = tmp_path / "suite.txt"
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr(openings, "OPENING_SUITE", str(path))
    assert openings._load_opening_suite() == openings._FALLBACK_OPENING_BOOK


def test_lines_are_playable():
    for line in LINES + openings._FALLBACK_OPENING_BOOK:
        game = ChessGame()
        for uci in line.split():
            assert game.push(uci), f"illegal move {uci} in {line}"
        assert not game.is_over, f"the opening ends the game: {line}"


def test_lines_are_varied():
    final = set()
    for line in LINES:
        board = chess.Board()
        for uci in line.split():
            board.push_uci(uci)
        final.add(board.fen())
    families = collections.Counter(tuple(line.split()[:3]) for line in LINES)
    assert len(LINES) >= 100
    assert len(final) == len(LINES), "two lines reach the same position"
    assert len(families) >= 30
    assert max(families.values()) <= 0.25 * len(LINES), "one family dominates"
    assert not [line for line in LINES if wasted_move(line)], "a line wastes a move"


def test_arena_plays_each_opening_with_both_colours():
    """The arena's numbering (chessai/evaluation/arena.py): game g plays opening g // 2, candidate White if g is even."""
    games = [(game_id // 2 % len(LINES), game_id % 2) for game_id in range(100 * 4)]    # configs/vast.env
    white = collections.Counter(opening for opening, black in games if not black)
    assert white == collections.Counter(opening for opening, black in games if black)
