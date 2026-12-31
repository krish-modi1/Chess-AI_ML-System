"""The verification scripts, run the way a person runs them."""
import os
import subprocess
import sys

import common
import pytest


def run(*command, **settings):
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}   # common.py hides the GPU
    env.update(PYTHON=sys.executable, **settings)
    done = subprocess.run([str(part) for part in command], cwd=common.ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


@pytest.mark.slow
@pytest.mark.checkpoint
@pytest.mark.stockfish
def test_smoke_test():
    run("bash", "scripts/smoke_test.sh")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.checkpoint
@pytest.mark.parametrize("workers", [1, 12])
def test_inference_transport(workers):
    """Every worker gets the network's answer to its own positions back from the shared inference server."""
    output = run(sys.executable, "tools/diagnostics/certify_transport.py", CERT_N=str(workers))
    assert f"PASS (N={workers})" in output, output


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.stockfish
def test_smoke_loop(tmp_path):
    """Two toy iterations of the real pipeline, then the autopsy on the second."""
    out = tmp_path / "run"
    run("bash", "scripts/smoke_local.sh", out)
    run(sys.executable, "tools/data_checks/autopsy.py", out / "data/self_play/iter_2", "--max-moves", "40")
