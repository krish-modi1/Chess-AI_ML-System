"""scripts/migrate_se_layers.py: the copy plays the same, and its SE layers learn."""
import importlib.util

import common
import pytest
import torch

spec = importlib.util.spec_from_file_location("migrate_se_layers", common.ROOT / "scripts/migrate_se_layers.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

DEAD = range(10)


@pytest.fixture
def source(tmp_path):
    """A network whose first 10 SE layers are as the widening script left them, with an optimizer state."""
    model = common.seeded_network()
    with torch.no_grad():
        for i in DEAD:
            model.res_blocks[i].bn2.bias.fill_(0.1)    # zero in a new network
            excitation = model.res_blocks[i].se.excitation
            excitation[0].weight.zero_()
            excitation[2].weight.zero_()
            excitation[2].bias.fill_(20.0)
    state = {i: {"step": torch.tensor(5.0)} for i, _ in enumerate(model.parameters())}
    path = tmp_path / "source.pth"
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": {"state": state}, "iteration": 7}, path)
    return path


def se_gradients(path, planes):
    model, _ = tool.load_checkpoint(path)
    policy, value = model(planes)
    (policy.square().mean() + value.square().mean()).backward()
    return [model.res_blocks[i].se.excitation[2].weight.grad.abs().max().item() for i in DEAD]


def test_same_outputs_and_live_layers(source, tmp_path):
    before, target = source.read_bytes(), tmp_path / "target.pth"
    assert tool.migrate(source, target) == [f"res_blocks.{i}.se" for i in DEAD]
    assert source.read_bytes() == before
    planes = torch.from_numpy(common.np.stack([common.board_planes()[n] for n in common.NETWORK_CASES[:4]]))
    result = tool.report(source, target, planes)
    assert result["policy_kl_max"] < 1e-6 and result["value_change_max"] < 1e-4 and result["same_top_move"] == 1
    assert max(se_gradients(source, planes)) == 0 < min(se_gradients(target, planes))

    old, new = torch.load(source), torch.load(target)
    changed = {k for k, v in old["model_state_dict"].items() if not torch.equal(v, new["model_state_dict"][k])}
    assert changed == {f"res_blocks.{i}.{name}" for i in DEAD for name in
                       ("bn2.weight", "bn2.bias", "se.excitation.0.weight", "se.excitation.2.bias")}
    assert new["iteration"] == 7
    names = [name for name, _ in common.ChessCNN().named_parameters()]
    reset = {names[i] for i in old["optimizer_state_dict"]["state"].keys() - new["optimizer_state_dict"]["state"].keys()}
    assert reset == {f"res_blocks.{i}.se.excitation.{t}" for i in DEAD for t in ("0.weight", "2.weight", "2.bias")}

    with pytest.raises(SystemExit, match="exists"):
        tool.migrate(source, target)
    with pytest.raises(SystemExit, match="no dead SE layer"):
        tool.migrate(target, tmp_path / "third.pth")
