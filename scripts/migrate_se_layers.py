#!/usr/bin/env python3
"""Write a copy of a checkpoint in which the dead squeeze-and-excitation (SE) layers can learn again.

    python3 scripts/migrate_se_layers.py models/best_model.pth models/best_model_se.pth

The widening to 320 filters left the SE layers of blocks 0-9 with two all-zero weight matrices, so neither ever gets a
gradient, and a bias of 20, where a sigmoid is flat. Each such layer multiplies its block's output by a constant close
to 1. In the copy:
  - the first matrix is random (PyTorch's default for a linear layer) and the second stays zero, so it can learn at once
  - the bias is 4, and the batch norm just before the layer is scaled up by as much as the layer now scales down
  - those tensors start with a fresh optimizer state
The network therefore computes the same outputs as before, up to rounding. The report at the end checks that on
positions from self-play. The source file is only read, and an existing file is never overwritten.
"""
import argparse
import glob
import os

import numpy as np
import torch

from chessai.model.checkpoints import load_checkpoint
from chessai.model.cnn import ChessCNN
from chessai.utils.paths import DATA_DIR

NEW_BIAS = 4.0    # sigmoid(4) = 0.98, with a slope of 0.018. At 20 the slope is 2e-9


def migrate(source, target, seed=0):
    """Returns the names of the revived layers."""
    if os.path.exists(target):
        raise SystemExit(f"{target} exists. Choose another name.")
    model, everything = load_checkpoint(source)
    everything = {**everything, "model_state_dict": model.state_dict()} if "model_state_dict" in everything else \
        {"model_state_dict": model.state_dict()}
    weights, optimizer = everything["model_state_dict"], everything.get("optimizer_state_dict", {"state": {}})
    order = [name for name, _ in ChessCNN().named_parameters()]    # the optimizer numbers the parameters
    torch.manual_seed(seed)
    revived = []
    for i, block in enumerate(model.res_blocks):
        first, last = block.se.excitation[0], block.se.excitation[2]
        if first.weight.any() or last.weight.any():
            continue
        name = f"res_blocks.{i}"
        with torch.no_grad():
            scale = torch.sigmoid(last.bias) / torch.sigmoid(torch.tensor(NEW_BIAS))
            weights[f"{name}.bn2.weight"].mul_(scale)
            weights[f"{name}.bn2.bias"].mul_(scale)
            first.reset_parameters()
            last.bias.fill_(NEW_BIAS)
        for tensor in ("excitation.0.weight", "excitation.2.weight", "excitation.2.bias"):
            optimizer["state"].pop(order.index(f"{name}.se.{tensor}"), None)
        revived.append(f"{name}.se")
    if not revived:
        raise SystemExit(f"{source} has no dead SE layer. Nothing to do.")
    torch.save(everything, target)
    return revived


def sample_positions(count, seed=0):
    """Positions from random games of the newest iterations, one per game."""
    files = sorted(glob.glob(f"{DATA_DIR}/iter_*/*.npz"), key=os.path.getmtime)[-5 * count:]
    rng = np.random.default_rng(seed)
    rows = []
    for path in rng.choice(files, min(count, len(files)), replace=False):
        with np.load(path) as game:
            rows.append(game["states"][rng.integers(len(game["values"]))])
    return torch.from_numpy(np.array(rows))


@torch.no_grad()
def report(source, target, positions):
    """How far the copy's outputs are from the original's."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outputs = []
    for path in (source, target):
        model, _ = load_checkpoint(path, device)
        parts = [model(batch.to(device)) for batch in positions.split(64)]
        policy, value = (torch.cat(part).double().cpu() for part in zip(*parts))
        outputs.append((torch.log_softmax(policy, 1), torch.softmax(value, 1)))
    (old_p, old_v), (new_p, new_v) = outputs
    kl = (old_p.exp() * (old_p - new_p)).sum(1)
    change = ((new_v[:, 0] - new_v[:, 2]) - (old_v[:, 0] - old_v[:, 2])).abs()
    return {"positions": len(positions), "policy_kl_mean": kl.mean().item(), "policy_kl_max": kl.max().item(),
            "same_top_move": (old_p.argmax(1) == new_p.argmax(1)).double().mean().item(),
            "value_change_mean": change.mean().item(), "value_change_max": change.max().item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("target", help="the new file")
    parser.add_argument("--positions", type=int, default=300, help="how many positions to compare the two on")
    args = parser.parse_args()
    revived = migrate(args.source, args.target)
    print(f"Wrote {args.target}: revived {len(revived)} SE layers ({', '.join(revived)})")
    for name, value in report(args.source, args.target, sample_positions(args.positions)).items():
        print(f"  {name:<18} {value:.3g}")


if __name__ == "__main__":
    main()
