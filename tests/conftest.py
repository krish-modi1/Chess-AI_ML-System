import os
import shutil
import subprocess
from pathlib import Path

import pytest

import common  # first: sets CPU, one thread and the hyperparameters before the project is imported


def _has_gpu():
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}   # common.py hides the GPU
    return bool(shutil.which("nvidia-smi")) and subprocess.run(["nvidia-smi", "-L"], env=env,
                                                               capture_output=True).returncode == 0


REQUIREMENTS = {
    "gpu": (_has_gpu, "no CUDA GPU on this machine"),
    "stockfish": (lambda: Path(os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")).exists(),
                  "Stockfish not found (set STOCKFISH_PATH)"),
    "checkpoint": (common.CHAMPION.exists, f"no champion checkpoint at {common.CHAMPION}"),
}


def pytest_runtest_setup(item):
    for marker, (available, reason) in REQUIREMENTS.items():
        if item.get_closest_marker(marker) and not available():
            pytest.skip(reason)


def pytest_report_header():
    built = Path(common.mcts_engine_cpp.__file__)
    stale = [p.name for p in (common.CHESS_AI / "game_engine/src").glob("*") if p.stat().st_mtime > built.stat().st_mtime]
    note = f"  WARNING: older than {', '.join(sorted(stale))}; rebuild it" if stale else ""
    return f"C++ engine: {built.relative_to(common.ROOT)}{note}"


@pytest.fixture(scope="session")
def network():
    return common.seeded_network()
