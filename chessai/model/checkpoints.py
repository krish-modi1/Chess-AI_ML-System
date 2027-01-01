"""Checks and copies of checkpoint files."""
import os
import shutil

import torch

from chessai.config import NO_PROMOTE
from chessai.model.cnn import ChessCNN
from chessai.utils.paths import BEST_MODEL, CANDIDATE_MODEL


TRAINING_ONLY = ("material_head.", "plies_head.", "reply_head.")    # may be missing: play does not use these heads


def read_checkpoint(path):
    """(weights, everything in the file). For code that needs the numbers; load_checkpoint() makes a network."""
    # weights_only=False: these are our own files, and some hold numpy values, which weights_only=True rejects.
    everything = torch.load(path, map_location="cpu", weights_only=False)
    weights = everything.get("model_state_dict") or everything.get("state_dict") or everything
    return {k.removeprefix("_orig_mod."): v for k, v in weights.items()}, everything    # the prefix is torch.compile's


def load_checkpoint(path, device="cpu"):
    """(network in eval mode, everything in the file). The only way to load a network: raises if any weight is
    missing or left over, because the missing part would silently play with random weights."""
    weights, everything = read_checkpoint(path)
    model = ChessCNN()
    result = model.load_state_dict(weights, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith(TRAINING_ONLY)]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"{path} does not fit this network: {len(missing)} weights missing {missing[:4]}, "
                           f"{len(result.unexpected_keys)} unknown {result.unexpected_keys[:4]}")
    return model.eval().to(device), everything


def require_champion(new_run):
    """Stop if there is no champion. Only a new run, without any data, may start from a random network."""
    if os.path.exists(BEST_MODEL):
        return
    if not new_run or "CHAMPION_PATH" in os.environ:
        raise SystemExit(f"ERROR: no champion at {BEST_MODEL}. Get it with scripts/download_models.py, "
                         "or set CHAMPION_PATH to its file.")
    print("Initializing random model...")
    os.makedirs(os.path.dirname(BEST_MODEL), exist_ok=True)
    torch.save(ChessCNN().state_dict(), BEST_MODEL)


def _params_finite(path):
    """True iff every tensor in the checkpoint is finite. Guards against training from a poisoned
    lineage base: if candidate.pth has NaN/Inf params (e.g. BN buffers from an fp16 forward
    overflow — see the batchnorm-nan-poisoning failure mode), lineage would train NaN every
    iteration and spiral. A file that cannot be read raises."""
    return all(torch.isfinite(v).all() for v in read_checkpoint(path)[0].values())


def _promote_best():
    """Copy candidate → best, unless NO_PROMOTE (dry-run eval that must not mutate the champion)."""
    if NO_PROMOTE:
        print("  (NO_PROMOTE: keeping best_model.pth unchanged)")
    else:
        shutil.copyfile(CANDIDATE_MODEL, BEST_MODEL + ".tmp")
        os.replace(BEST_MODEL + ".tmp", BEST_MODEL)    # a crash during the copy leaves the old champion whole
