"""tools/elo/calibrated_elo.py: ratings, the report, resuming, and the limits on the number of games at once."""
import importlib.util
import json
import os
import subprocess
import sys

import common
import numpy as np
import pytest

from chessai.evaluation.bayeselo_runner import BayesEloRunner
from chessai.evaluation.match import Result

SCRIPT = common.ROOT / "tools/elo/calibrated_elo.py"
spec = importlib.util.spec_from_file_location("calibrated_elo", SCRIPT)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

MATE = "f2f3 e7e5 g2g4 d8h4".split()              # Black wins
MATE_BY_WHITE = "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7".split()
needs_bayeselo = pytest.mark.skipif(not os.path.exists(BayesEloRunner().bayeselo_path), reason="BayesElo is not built")
SETTINGS = {"model_sha256": "ab" * 32, "levels": [2300, 2500, 2700], "games": 20, "sims": 800, "clock": [60.0, 0.6],
            "hash_mb": 64, "max_moves": 800, "quick": False}


def game(game_id, score, moves=None, capped=False, cpu=10.0):
    """A finished game with this score for the network."""
    first_is_white = game_id % 2 == 0
    result = "1/2-1/2" if score == 0.5 else "1-0" if (score == 1) == first_is_white else "0-1"
    moves = moves or {"1-0": MATE_BY_WHITE, "0-1": MATE}.get(result, ["e2e4"])
    return Result(game_id, first_is_white, result, capped, moves,
                  ({"seconds": 30.0, "moves": 10}, {"seconds": 10.0, "moves": 10, "cpu_seconds": cpu}))


def write(path, level, games):
    path.write_text("".join(tool.pgn_text(g, level, "test") for g in games))


def finished_run(folder, points={2300: 15, 2500: 10, 2700: 5}, settings=SETTINGS, **options):
    """Fake games: at each level the network wins `points` of 20."""
    for level, wins in points.items():
        write(folder / f"stockfish_{level}.pgn", level, [game(i, float(i < wins), **options) for i in range(20)])
    session = {"start": "a", "end": "b", "start_speed": 1_700_000, "end_speed": 1_650_000, "host": "h", "commit": "c"}
    return {"model": "m.pth", "settings": settings, "levels": list(points), "pilot": [], "sessions": [session], "notes": []}


def test_logistic_elo():
    elo, low, high = tool.logistic_elo(2500, [1.0] * 15 + [0.0] * 5)
    assert elo == pytest.approx(2500 + 190.8, abs=0.1) and low < elo < high
    assert tool.logistic_elo(2500, [1.0, 1.0])[0] is None


@needs_bayeselo
def test_every_level_is_an_anchor(tmp_path):
    """The Elo is on Stockfish's scale: 75%, 50% and 25% against 2300, 2500 and 2700 is 2500."""
    report = tool.build_report(str(tmp_path), finished_run(tmp_path))
    assert report["elo"] == pytest.approx(2500, abs=3) and report["elo_low"] < 2460 and report["elo_high"] > 2540
    assert report["label"] == "calibrated" and report["complete"] and report["warnings"] == []
    # The same scores against levels 200 higher: 200 more.
    higher = tmp_path / "higher"
    higher.mkdir()
    points = {2500: 15, 2700: 10, 2900: 5}
    assert tool.build_report(str(higher), finished_run(higher, points))["elo"] == pytest.approx(2700, abs=3)
    text = tool.markdown(report)
    assert "| 2300 | 20 | 15-0-5 | 75.0% |" in text and "rule is not decided" in text and "a, b" in text


@needs_bayeselo
@pytest.mark.parametrize("points", [{2500: (120, 50, 30)}, {2300: (150, 30, 20), 2500: (120, 50, 30), 2700: (70, 60, 70)}])
def test_elo_and_interval_against_our_own_calculation(tmp_path, points):
    """The likelihood of BayesElo's model (advantage of White 32.8, draw Elo 97.3), computed here with fixed levels."""
    def win(difference):
        return 1 / (1 + 10 ** ((97.3 - difference) / 400))

    elos, likelihood = np.arange(1000, 4000) / 0.9255, np.zeros(3000)    # in BayesElo's unit
    for level, (wins, draws, losses) in points.items():
        scores = [1.0] * wins + [0.5] * draws + [0.0] * losses
        write(tmp_path / f"{level}.pgn", level, [game(i, score) for i, score in enumerate(scores)])
        for i, score in enumerate(scores):
            difference = elos - level / 0.9255 + (32.8 if i % 2 == 0 else -32.8)
            w, l = win(difference), win(-difference)
            likelihood += np.log({1.0: w, 0.5: 1 - w - l, 0.0: l}[score])
    density = np.exp(likelihood - likelihood.max())
    low, high = np.interp([0.025, 0.975], np.cumsum(density) / density.sum(), elos * 0.9255)
    expected = (elos[likelihood.argmax()] * 0.9255, low, high)
    found = tool.anchored_elo({level: tmp_path / f"{level}.pgn" for level in points})
    assert found == pytest.approx(expected, abs=3)    # BayesElo adds two virtual draws


@needs_bayeselo
def test_half_points(tmp_path):
    write(tmp_path / "games.pgn", 2500, [game(0, 1.0), game(1, 0.5), game(2, 0.0), game(3, 1.0)])
    elo, low, high = tool.anchored_elo({2500: tmp_path / "games.pgn"})
    assert low < 2500 < elo < high


@needs_bayeselo
def test_warnings(tmp_path):
    run = finished_run(tmp_path, {3190: 18}, cpu=5.0)
    write(tmp_path / "stockfish_3190.pgn", 3190, [game(0, 1.0, ["e2e4"], cpu=5.0), game(1, 0.5, capped=True, cpu=5.0)]
          + [game(i, float(i < 18), cpu=5.0) for i in range(2, 18)])
    run["sessions"][0]["end_speed"] = 1_400_000
    report = tool.build_report(str(tmp_path), run)
    text = "\n".join(report["warnings"])
    assert (report["time_losses"], report["move_cap_draws"], report["complete"]) == (1, 1, False)
    for part in ("only 18 of 20 games", "1 games on time", "only 50% of the time", "too strong", "bench fell", "-18%"):
        assert part in text


def test_a_quick_run_is_never_calibrated(tmp_path):
    for settings in (SETTINGS | {"quick": True, "clock": [10.0, 0.1]}, SETTINGS | {"clock": [10.0, 0.1]}):
        report = tool.build_report(str(tmp_path), finished_run(tmp_path, {2500: 0}, settings))
        assert report["label"] == "NOT CALIBRATED" and report["elo"] is None    # 0%: no Elo either
        assert "NOT CALIBRATED" in tool.markdown(report).splitlines()[0]


def test_a_cut_game_is_played_again(tmp_path):
    path = tmp_path / "games.pgn"
    write(path, 2500, [game(i, float(i % 3 == 0)) for i in range(6)])
    whole = tool.read_games(str(path))
    assert {i: g["score"] for i, g in whole.items()} == {i: float(i % 3 == 0) for i in range(6)}
    text = path.read_text()
    last_game = len(text) - text.rindex("[Event")
    for cut in (8, 40, 150, last_game - 10):    # in the moves, and in the headers
        path.write_text(text[:-cut])
        assert list(tool.read_games(str(path))) == [0, 1, 2, 3, 4]
        assert list(tool.read_games(str(path))) == [0, 1, 2, 3, 4] and "incomplete" not in path.read_text()


def test_resume(tmp_path, monkeypatch):
    """Only the missing games are played, with their own ids, and the same command finds its folder again."""
    run = tool.Run(str(tmp_path), "m.pth", SETTINGS)
    asked = []

    def run_match(network, stockfish, games, *args, on_result, **kwargs):
        asked.append((stockfish.elo, stockfish.clock, games))
        for i in games[:3]:    # stopped after three games
            on_result(game(i, 1.0))
    monkeypatch.setattr(tool, "run_match", run_match)
    tool.play(run, 2500, 0, 8, "stockfish_2500.pgn", 2)
    again = tool.Run(str(tmp_path), "m.pth", SETTINGS)
    assert again.folder == run.folder and not again.finished
    tool.play(again, 2500, 0, 8, "stockfish_2500.pgn", 2)
    assert asked == [(2500, (60.0, 0.6), list(range(8))), (2500, (60.0, 0.6), [3, 4, 5, 6, 7])]

    assert tool.Run(str(tmp_path), "m.pth", SETTINGS | {"sims": 400}).folder != run.folder
    with open(os.path.join(run.folder, "report.json"), "w") as f:
        json.dump({"complete": True}, f)
    assert tool.Run(str(tmp_path), "m.pth", SETTINGS).finished


@needs_bayeselo
def test_pilot(tmp_path, monkeypatch):
    """A network of 2600: the pilot ends near it, and continues where it stopped."""
    played = []

    def run_match(network, stockfish, games, *args, on_result, **kwargs):
        expected = 1 / (1 + 10 ** ((stockfish.elo - 2600) / 400))
        for i in games:
            played.append((stockfish.elo, i))
            on_result(game(i, float(i % 10 < round(10 * expected))))
    monkeypatch.setattr(tool, "run_match", run_match)
    run = tool.Run(str(tmp_path), "m.pth", SETTINGS | {"levels": "auto"})
    levels = tool.pilot(run, 2)
    assert len(played) == len(set(played)) == 40 and abs(levels[1] - 2600) <= 100
    assert [b - a for a, b in zip(levels, levels[1:])] == [200, 200]
    assert tool.pilot(run, 2) == levels and len(played) == 40


def test_levels_stay_in_stockfishs_range():
    assert tool.three_levels(2512) == [2300, 2500, 2700]
    assert tool.three_levels(3500) == [2790, 2990, 3190]
    assert tool.three_levels(1000) == [1320, 1520, 1720]


def test_games_at_once():
    assert tool.default_concurrency(16) == 6 and tool.default_concurrency(4) == 1
    assert tool.check_machine(6, 16, 12.0, False) == []
    with pytest.raises(SystemExit, match="18 threads, and 16"):
        tool.check_machine(8, 16, 64.0, False)
    with pytest.raises(SystemExit, match="GB of RAM"):
        tool.check_machine(6, 16, 5.0, False)
    assert len(tool.check_machine(8, 16, 5.0, True)) == 2    # --force: only warnings


def test_bad_arguments():
    for options in (["--levels", "1200"], ["--levels", "3200"], ["--games", "5"]):
        done = subprocess.run([sys.executable, SCRIPT, "--model", SCRIPT, *options], capture_output=True, text=True)
        assert done.returncode != 0 and ("outside 1320 to 3190" in done.stderr or "must be even" in done.stderr)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.checkpoint
@pytest.mark.stockfish
def test_quick(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}    # common.py hides the GPU
    command = [sys.executable, SCRIPT, "--model", common.CHAMPION, "--quick", "--sims", "64", "--out",
               tmp_path / "results/calibration"]
    done = subprocess.run(command, env=env | {"STOCKFISH_PATH": common.STOCKFISH}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    folder, = (tmp_path / "results/calibration").glob("*_quick")
    report = json.loads((folder / "report.json").read_text())
    assert report["games"] == 4 and report["label"] == "NOT CALIBRATED" and report["time_losses"] == 0
    assert len(list((tmp_path / "results/machines").glob("2*.json"))) == 2
    for text in ((folder / "report.md").read_text(), (folder / "stockfish_2500.pgn").read_text(), done.stdout,
                 (tmp_path / "results/calibration/index.jsonl").read_text()):
        assert "NOT CALIBRATED" in text
