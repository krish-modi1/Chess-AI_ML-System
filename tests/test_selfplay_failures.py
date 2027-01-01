"""Self-play must stop with an error when the inference server fails or goes quiet, never wait forever.

Run as a script, this file is one real self-play phase at toy size whose server breaks at the fourth batch.
"""
import contextlib
import os
import signal
import subprocess
import sys

import pytest

BREAK_AT_BATCH = 4


def run_phase_with_broken_server(how):
    import multiprocessing as mp

    import torch

    from chessai.inference import server_process
    from chessai.model.cnn import ChessCNN
    from chessai.selfplay.phase import run_self_play_phase
    from chessai.utils.paths import BEST_MODEL

    mp.set_start_method("spawn")
    os.makedirs(os.path.dirname(BEST_MODEL))
    torch.save({"model_state_dict": ChessCNN().state_dict()}, BEST_MODEL)
    server_process.InferenceServer = {"fails": FailingServer, "goes quiet": QuietServer}[how]
    run_self_play_phase(1)


if __name__ in ("__main__", "__mp_main__"):    # __mp_main__: the server process, which unpickles these classes
    from chessai.inference.inference_server import InferenceServer

    class FailingServer(InferenceServer):
        batches = 0

        def _process_batch_locked(self, *args):
            self.batches += 1
            if self.batches >= BREAK_AT_BATCH:
                raise RuntimeError("batch failed on purpose")
            super()._process_batch_locked(*args)

    class QuietServer(InferenceServer):
        batches = 0

        def _process_batch_locked(self, *args):
            self.batches += 1
            if self.batches < BREAK_AT_BATCH:
                super()._process_batch_locked(*args)

if __name__ == "__main__":
    run_phase_with_broken_server(sys.argv[1])


@pytest.mark.gpu
@pytest.mark.parametrize("how, expected", [
    ("fails", ["batch failed on purpose", "RuntimeError"]),
    ("goes quiet", ["No game finished and no batch was processed", "_get_inference_result", "in loop"]),
])
def test_self_play_stops_with_an_error(how, expected, tmp_path):
    import common
    settings = dict(line.split("#")[0].strip().split("=") for line in open(common.ROOT / "configs/smoke.env")
                    if line.strip() and not line.startswith("#"))
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}    # common.py hides the GPU
    env.update(settings, SELFPLAY_STALL_MINUTES="0.5", PYTHONPATH=str(common.ROOT), DATA_DIR=str(tmp_path / "data"),
               MODEL_DIR=str(tmp_path / "models"), LOG_DIR=str(tmp_path / "logs"))
    run = subprocess.Popen([sys.executable, __file__, how], cwd=tmp_path, env=env, start_new_session=True,
                           stdout=open(tmp_path / "out.txt", "w"), stderr=subprocess.STDOUT)
    try:
        status = run.wait(timeout=180)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(run.pid, signal.SIGKILL)    # a hung run leaves its workers behind
    log = (tmp_path / "out.txt").read_text() + (tmp_path / "logs/training_log.txt").read_text()
    assert status == 1, log
    for text in expected:
        assert text in log, log
