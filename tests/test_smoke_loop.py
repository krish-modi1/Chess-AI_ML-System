import os
import subprocess
import sys

import common
import pytest


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.stockfish
def test_smoke_loop(tmp_path):
    """scripts/smoke_local.sh: two toy iterations of the real pipeline, then the autopsy on the second."""
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}   # common.py hides the GPU
    out = tmp_path / "run"
    loop = subprocess.run([common.ROOT / "scripts/smoke_local.sh", out], env=env, capture_output=True, text=True)
    assert loop.returncode == 0, loop.stdout + loop.stderr
    report = subprocess.run([sys.executable, common.ROOT / "tools/data_checks/autopsy.py", out / "chess_ai/data/self_play/iter_2",
                             "--max-moves", "40"], env=env, capture_output=True, text=True)
    assert report.returncode == 0, report.stdout + report.stderr
