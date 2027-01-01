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


def _stockfish_match(finished, wins):
    """A stand-in for run_stockfish_eval_gpu."""
    return lambda **_: dict(win_count=wins, draw_count=0, loss_count=finished - wins, model_elo=2600, elo_upper=2620)


@pytest.fixture
def gate(tmp_path, monkeypatch):
    for name, value in dict(run_probes=lambda i: None, cleanup_memory=lambda: None, NO_PROMOTE=False, STOCKFISH_GATE=True,
                            STOCKFISH_GAMES=300, CHAMP_SF_CACHE=str(tmp_path / "champ_sf.json")).items():
        monkeypatch.setattr(phase, name, value)
    return monkeypatch


@pytest.mark.parametrize("finished, counts", [(284, False), (285, True), (297, True)])
def test_a_short_champion_match_is_not_saved(gate, tmp_path, capsys, finished, counts):
    gate.setattr(phase, "run_stockfish_eval_gpu", _stockfish_match(finished, 200))
    assert (phase._champ_sf_score(1)[1] == 2600) is counts
    assert (tmp_path / "champ_sf.json").exists() is counts
    assert (f"only {finished} of 300 games finished" in capsys.readouterr().out) is not counts


@pytest.mark.parametrize("finished, promote", [(284, False), (285, True)])
def test_a_short_candidate_match_does_not_promote(gate, capsys, finished, promote):
    gate.setattr(phase, "_champ_sf_score", lambda i: tuple(CHAMPION.values()))
    gate.setattr(phase, "run_stockfish_eval_gpu", _stockfish_match(finished, 250))
    result = phase.evaluate_candidate(1)
    assert result["promote"] is promote and result["elo"] == (2600 if promote else 2500)
    assert ("no complete Stockfish match for the candidate" in capsys.readouterr().out) is not promote


@pytest.mark.parametrize("wins, losses, promote", [
    (380, 20, True),
    (220, 20, True),     # stopped early: 55% even if the other 160 games were lost
    (200, 20, False),    # 91%, but 180 games are missing
])
def test_arena_with_missing_games(gate, wins, losses, promote):
    for name, value in dict(STOCKFISH_GATE=False, EVAL_WORKERS=100, GAMES_PER_EVAL_WORKER=4, PROMOTION_WIN_RATE=0.55,
                            run_arena_eval_gpu=lambda *a: dict(wins=wins, draws=0, losses=losses, forced_draws=0)).items():
        gate.setattr(phase, name, value)
    assert phase.evaluate_candidate(1)["promote"] is promote
