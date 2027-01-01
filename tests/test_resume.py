"""Where a run starts: chessai/pipeline/run_state.py, and its use in main()."""
import json
import os
import re
from unittest import mock

import common  # noqa: F401  First: hides the GPU and loads the recipe
import numpy as np
import pytest

from chessai.model import checkpoints
from chessai.pipeline import main, run_state
from chessai.training import trainer
from chessai.utils.paths import iteration_folders


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A run directory. run.data(n) adds the folders iter_1 to iter_n, run.state(...) writes run_state.json."""
    class Run:
        data_dir, state_file, champion = tmp_path / "data", tmp_path / "data/run_state.json", tmp_path / "champion.pth"

        def data(self, newest):
            for n in range(1, newest + 1):
                (self.data_dir / f"iter_{n}").mkdir(parents=True)

        def state(self, iteration, phase, **saved):
            self.state_file.write_text(json.dumps({"iteration": iteration, "phase": phase, **saved}))

        def start(self, start_iteration=None):
            return run_state.resume_point(str(self.data_dir), str(self.state_file), start_iteration)[:3]

        def main(self, start_iteration=None):
            """The real main() with the stages replaced. Returns the first (iteration, phase) it runs."""
            with mock.patch.multiple(main, DATA_DIR=str(self.data_dir), RUN_STATE_FILE=str(self.state_file),
                                     MODEL_DIR=str(tmp_path), BEST_MODEL=str(self.champion), SIMS_DIAGNOSTIC=False,
                                     START_ITERATION=start_iteration, ITERATIONS=1000, setup_child_logging=mock.DEFAULT,
                                     TimeoutHandler=mock.Mock(return_value=mock.Mock(timeout_seconds=1)),
                                     GracefulKiller=mock.DEFAULT, stop_if_requested=mock.DEFAULT,
                                     require_stockfish=mock.DEFAULT, machine_report=mock.DEFAULT,
                                     run_iteration=mock.Mock(side_effect=main.StopRequested)), \
                    mock.patch.object(main.mp, "set_start_method"):
                main.main()
                return main.run_iteration.call_args.args[:2]

    monkeypatch.delenv("CHAMPION_PATH", raising=False)
    monkeypatch.setattr(run_state, "DATA_DIR", str(Run.data_dir))
    monkeypatch.setattr(run_state, "RUN_STATE_FILE", str(Run.state_file))
    monkeypatch.setattr(checkpoints, "BEST_MODEL", str(Run.champion))
    Run.champion.write_bytes(b"champion")
    return Run()


def test_fresh_clone_continues_after_the_data(run, capsys):
    run.data(118)
    assert run.main() == (119, 1)
    line, = [x for x in capsys.readouterr().out.splitlines() if x.startswith("Starting at")]
    assert "iteration 119" in line and "no run_state.json" in line and str(run.champion) in line
    # A stop during the self-play of 119, which has already made its folder, must come back to 119.
    (run.data_dir / "iter_119").mkdir()
    assert run.start() == (119, 1, {})
    assert run.champion.read_bytes() == b"champion"


def test_new_run_starts_at_one(run):
    assert run.start() == (1, 1, {})


@pytest.mark.parametrize("newest, state, expected", [
    (118, (118, "eval"), (119, 1)),
    (119, (118, "eval"), (119, 1)),       # stopped during the self-play of 119
    (119, (119, "self_play"), (119, 2)),
    (119, (119, "training"), (119, 3)),
])
def test_restart_continues_with_the_next_phase(run, newest, state, expected):
    run.data(newest)
    run.state(*state)
    assert run.start()[:2] == expected


def test_losses_survive_a_restart_before_evaluation(run):
    run.data(5)
    run.state(5, "training", p_loss=1.5)
    assert run.start() == (5, 3, {"p_loss": 1.5})


@pytest.mark.parametrize("state", [(31, "eval"), (31, "training"), (117, "self_play"), (119, "self_play"), (130, "eval")])
def test_stale_run_state_stops_the_run(run, state):
    run.data(118)
    run.state(*state)
    before = run.state_file.read_text()
    with pytest.raises(SystemExit, match="newest self-play data .* iter_118.*START_ITERATION"):
        run.main()
    assert run.state_file.read_text() == before


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"iteration": 118, "phase": "lunch"}'])
def test_unreadable_run_state_stops_the_run(run, content):
    run.data(118)
    run.state_file.write_text(content)
    with pytest.raises(SystemExit, match="cannot read .*START_ITERATION"):
        run.start()


def test_start_iteration_overrides_a_stale_state(run):
    run.data(118)
    run.state(31, "eval")
    assert run.main(start_iteration=119) == (119, 1)
    assert run.start() == (119, 1, {})    # and the next start needs no override


def test_other_folders_are_ignored(run):
    run.data(3)
    for name in ("iter_4.bak", "iter_backup", "iter_"):
        (run.data_dir / name).mkdir()
    (run.data_dir / "iter_9").write_text("a file")
    assert run.start() == (4, 1, {})


def test_a_missing_champion_stops_a_run_with_data(run, monkeypatch):
    run.champion.unlink()
    run.data(118)
    with pytest.raises(SystemExit, match="no champion"):
        run.main()
    assert not run.state_file.exists()
    monkeypatch.setenv("CHAMPION_PATH", str(run.champion))    # named explicitly: an error even in a new run
    with pytest.raises(SystemExit, match="no champion"):
        checkpoints.require_champion(new_run=True)


def test_a_new_run_may_start_from_a_random_network(run):
    run.champion.unlink()
    assert run.main() == (1, 1)
    assert run.champion.exists()


def test_one_definition_of_an_iteration_folder(tmp_path):
    """A stray folder used to be skipped by some readers and to break others."""
    for name in ("iter_2", "iter_10", "iter_42.bak", "iter_x", "iter_", "old_iter_50", "iter_-3"):
        (tmp_path / name).mkdir()
    (tmp_path / "iter_99").write_text("a file")
    assert {n: os.path.basename(p) for n, p in iteration_folders(str(tmp_path)).items()} == {2: "iter_2", 10: "iter_10"}
    assert run_state.newest_iteration(str(tmp_path)) == 10
    np.savez(tmp_path / "iter_10/game.npz", states=np.zeros((1, 120, 8, 8)), policies=np.zeros((1, 4672)))
    assert len(trainer.scan_window_files(str(tmp_path))) == 1


def test_nothing_else_parses_iteration_folders():
    sources = [p for folder in ("chessai", "tools", "scripts") for p in (common.ROOT / folder).rglob("*.py")]
    parsers = [p.name for p in sources if re.search(r"""["']iter_\*["']|/iter_\*["']|startswith\(["']iter_""", p.read_text())]
    assert parsers == ["paths.py"]
