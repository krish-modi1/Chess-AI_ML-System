"""The current code must reproduce tests/baselines/golden/. If one of these fails, the code changed behaviour:
fix the code. See tests/baselines/README.md for the only time a golden file may be regenerated."""
import json

import common
import numpy as np
import pytest


def golden(name):
    path = common.GOLDEN / name
    assert path.exists(), f"golden file missing: {path}"
    return np.load(path) if path.suffix == ".npz" else json.loads(path.read_text())


def test_board_planes():
    want, got = golden("board_planes.npz"), common.board_planes()
    assert sorted(want.files) == sorted(got)
    for name in want.files:
        assert got[name].dtype == want[name].dtype
        assert np.array_equal(got[name], want[name]), f"{name}: planes changed"


def test_move_indices():
    assert common.move_indices() == golden("move_indices.json")


def test_network_outputs(network):
    want, got = golden("network.npz"), common.network_outputs(network)
    assert sorted(want.files) == sorted(got)
    for head in want.files:
        np.testing.assert_allclose(got[head], want[head], rtol=0, atol=1e-6, err_msg=head)


def test_mcts(network):
    assert common.mcts_result(network) == golden("mcts.json")


def test_mcts_deep():
    # Through JSON so tuples and lists compare alike; floats survive the round trip exactly.
    assert json.loads(json.dumps(common.mcts_deep_result())) == golden("mcts_deep.json")


def test_training_step():
    want, got = golden("training_step.json"), common.training_step()
    assert got["weights"] == want["weights"], "loss weights in hyperparams.env.sh changed"
    assert got["terms"] == pytest.approx(want["terms"], rel=0, abs=1e-5)


@pytest.mark.checkpoint
def test_checkpoint_manifest():
    path = common.GOLDEN / "checkpoint.json"
    if not path.exists():
        pytest.skip("no manifest recorded: run tests/baselines/generate.py checkpoint")
    want = json.loads(path.read_text())
    if common.file_hash(common.CHAMPION) != want["file_sha256"]:
        pytest.skip("best_model.pth is not the champion the manifest was recorded from")
    assert common.checkpoint_manifest()["tensors"] == want["tensors"]
