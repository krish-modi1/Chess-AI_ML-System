"""The promotion gate's decision, for every kind of result."""
import common  # noqa: F401  loads the settings
import pytest
from chessai.evaluation.phase import gate_decision

CHAMPION = dict(champ_wr=0.6, champ_elo=2500, champ_hi=2530)
SWEPT_0, SWEPT_100 = (dict(champ_wr=wr, champ_elo=None, champ_hi=None) for wr in (0.0, 1.0))


@pytest.mark.parametrize("cand_wr, cand_elo, champion, promote", [
    (0.7, 2531, CHAMPION, True),
    (0.65, 2530, CHAMPION, False),      # a tie with the bar
    (0.65, 2529, CHAMPION, False),      # better, but not clearly
    (1.0, None, CHAMPION, True),        # the candidate won every game
    (0.0, None, CHAMPION, False),
    (0.0, None, SWEPT_0, False),        # this tie at 0% used to promote
    (0.1, 2200, SWEPT_0, True),
    (1.0, None, SWEPT_100, False),      # a tie at 100%: raise STOCKFISH_ELO
    (0.7, None, CHAMPION, False),       # BayesElo failed
    (None, None, CHAMPION, False),      # the match failed
    (0.7, 2600, dict(champ_wr=None, champ_elo=None, champ_hi=None), False),
])
def test_gate_decision(cand_wr, cand_elo, champion, promote):
    assert gate_decision(cand_wr, cand_elo, **champion)[0] is promote
