"""One checkpoint loader for everything. It must never leave a part of the network random without saying so."""
import re

import common
import numpy as np
import pytest
import torch
from chessai.model import checkpoints
from chessai.model.checkpoints import _params_finite, load_checkpoint, read_checkpoint


@pytest.fixture(scope="module")
def weights():
    return common.seeded_network().state_dict()


def test_loads_every_known_format(weights, tmp_path):
    formats = {
        "wrapped": {"model_state_dict": weights, "epoch": np.float64(3)},    # numpy values fail with weights_only=True
        "bare": weights,
        "compiled": {"model_state_dict": {f"_orig_mod.{k}": v for k, v in weights.items()}},
        "without training-only heads": {k: v for k, v in weights.items()
                                        if not k.startswith(("material_head", "plies_head", "reply_head"))},
    }
    for name, content in formats.items():
        torch.save(content, tmp_path / "model.pth")
        model, everything = load_checkpoint(tmp_path / "model.pth")
        loaded = model.state_dict()
        kept = [k for k in weights if k in content or name != "without training-only heads"]
        assert all(torch.equal(loaded[k], weights[k]) for k in kept), name
        assert not model.training
        assert name != "wrapped" or everything["epoch"] == 3


@pytest.mark.parametrize("change", ["missing", "unexpected", "other shape"])
def test_refuses_a_checkpoint_that_does_not_fit(weights, tmp_path, change):
    weights = dict(weights)
    key = "value_head_gp.fc.0.weight" if "value_head_gp.fc.0.weight" in weights else \
        next(k for k in weights if k.startswith("value_head_gp"))
    value = weights.pop(key)
    if change == "unexpected":
        weights |= {key: value, "value_head.0.weight": value}
    if change == "other shape":
        weights[key] = value[:1]
    torch.save(weights, tmp_path / "model.pth")
    with pytest.raises(RuntimeError, match="value_head"):
        load_checkpoint(tmp_path / "model.pth")


def test_a_broken_file_is_an_error_not_infinite_weights(weights, tmp_path):
    path = tmp_path / "model.pth"
    torch.save({"model_state_dict": weights, "epoch": np.float64(3)}, path)
    assert _params_finite(path)
    torch.save({"model_state_dict": weights | {"input_conv.0.weight": torch.tensor([float("nan")])}}, path)
    assert not _params_finite(path)
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):
        _params_finite(path)
    with pytest.raises(FileNotFoundError):
        read_checkpoint(tmp_path / "missing.pth")


def test_every_load_goes_through_the_loader():
    files = [p for folder in ("chessai", "tools", "scripts") for p in (common.ROOT / folder).rglob("*")
             if p.suffix in (".py", ".sh")]
    loads = {str(p.relative_to(common.ROOT)) for p in files if re.search(r"torch\.load\(|strict=False", p.read_text())}
    assert loads == {"chessai/model/checkpoints.py"}


def test_a_crash_during_promotion_keeps_the_champion(tmp_path, monkeypatch):
    champion, candidate = tmp_path / "best_model.pth", tmp_path / "candidate.pth"
    champion.write_bytes(b"old champion")
    candidate.write_bytes(b"new champion")
    monkeypatch.setattr(checkpoints, "BEST_MODEL", str(champion))
    monkeypatch.setattr(checkpoints, "CANDIDATE_MODEL", str(candidate))
    monkeypatch.setattr(checkpoints, "NO_PROMOTE", False)

    def crash(source, target):
        with open(target, "wb") as f:
            f.write(b"new ch")
        raise OSError("no space left")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints.shutil, "copyfile", crash)
        with pytest.raises(OSError):
            checkpoints._promote_best()
    assert champion.read_bytes() == b"old champion"
    checkpoints._promote_best()
    assert champion.read_bytes() == candidate.read_bytes() == b"new champion"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best_model.pth", "candidate.pth"]
