"""The promotion gate's decision, for every kind of result, and what it writes to metrics.json."""
import json

import common  # noqa: F401  loads the settings
import pytest
from chessai.evaluation import phase
from chessai.evaluation.phase import gate_decision
from chessai.pipeline import metrics_logger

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


@pytest.mark.parametrize("cand, elo, ci", [
    ((0.7, 2560, dict(elo_upper=2600)), 2560, 40),    # promoted: the candidate's Elo and interval
    ((0.5, 2480, dict(elo_upper=2510)), 2500, 30),    # rejected: the champion's
    ((1.0, None, dict(elo_upper=None)), None, None),
])
def test_metrics_get_the_elo_with_its_interval(cand, elo, ci, tmp_path, monkeypatch):
    for name, value in dict(run_probes=lambda i: None, cleanup_memory=lambda: None, STOCKFISH_GATE=True, NO_PROMOTE=False,
                            _champ_sf_score=lambda i: tuple(CHAMPION.values()), _sf_eval=lambda *a: cand).items():
        monkeypatch.setattr(phase, name, value)
    monkeypatch.setattr(metrics_logger, "METRICS_FILE", str(tmp_path / "metrics.json"))
    phase.record_evaluation(1, phase.evaluate_candidate(1), metrics_logger.MetricsLogger, 1.0, 0.5)
    [entry] = json.loads((tmp_path / "metrics.json").read_text())
    assert (entry["model_elo"], entry["elo_ci"], entry["elo_measured"]) == (elo, ci, elo is not None)
