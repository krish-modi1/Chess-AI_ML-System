"""scripts/build_stockfish.sh and the machine report in the launcher and in the pipeline."""
import json
import os
import subprocess

import common
import pytest

from chessai.pipeline import machine, main


@pytest.mark.parametrize("build, name, keeps", [
    ("64bit AVX2 SSE41 SSSE3 SSE2 POPCNT", "Stockfish 16", True),
    ("64bit SSE41 SSSE3 SSE2 POPCNT", "Stockfish 16", False),      # what train_vast.sh built before
    ("64bit AVX2 SSE41 SSSE3 SSE2 POPCNT", "Stockfish 16.1", False),
])
def test_an_old_stockfish_is_rebuilt(build, name, keeps, tmp_path):
    target, tools = tmp_path / ".local/bin/stockfish", tmp_path / "tools"
    target.parent.mkdir(parents=True)
    tools.mkdir()
    target.write_text(f"#!/bin/sh\necho '{name} by the Stockfish developers'\necho 'Compilation settings include:  {build}'\n")
    (tools / "git").write_text("#!/bin/sh\necho 'would rebuild' >&2\nexit 1\n")
    for script in (target, tools / "git"):
        script.chmod(0o755)
    done = subprocess.run(["bash", common.ROOT / "scripts/build_stockfish.sh"], capture_output=True, text=True,
                          env={**os.environ, "HOME": str(tmp_path), "PATH": f"{tools}:{os.environ['PATH']}"})
    assert (done.returncode == 0) is keeps and ("would rebuild" in done.stderr) is not keeps
    if keeps:
        assert done.stdout.strip() == str(target)


def test_the_launcher_reports_the_machine_before_training():
    text = (common.ROOT / "scripts/train_vast.sh").read_text()
    settings, report, training = (text.index(part) for part in
                                  ("source configs/vast.env", "python3 scripts/machine_report.py", "nohup python3"))
    assert settings < report < training    # after the settings, because it checks NUM_WORKERS


def test_every_iteration_records_its_machine(tmp_path, monkeypatch):
    metrics = tmp_path / "results/metrics.json"
    evaluation = {"promote": False, "sf_gate": True, "win_rate": None, "elo": None, "elo_hi": None, "markers": None}
    for name, value in dict(SKIP_EVAL=False, MIN_TRAIN_ITERS=0, machine_report=lambda: "the id", save_phase=lambda *a, **k: None,
                            evaluate_candidate=lambda i: dict(evaluation)).items():
        monkeypatch.setattr(main, name, value)
    monkeypatch.setattr("chessai.pipeline.metrics_logger.METRICS_FILE", str(metrics))
    main.run_iteration(5, 3, (1.0, 0.5, {}), None)
    assert json.loads(metrics.read_text())[0]["machine_report"] == "the id"


@pytest.mark.parametrize("stockfish", ["", "/missing"])
def test_a_failed_report_does_not_stop_the_run(stockfish, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(machine, "METRICS_FILE", str(tmp_path / "metrics.json"))
    monkeypatch.setenv("STOCKFISH_PATH", stockfish)
    assert machine.machine_report() is None
    assert "the run continues" in capsys.readouterr().out
    monkeypatch.setattr(machine.subprocess, "run", lambda *a, **k: 1 / 0)
    assert machine.machine_report() is None
