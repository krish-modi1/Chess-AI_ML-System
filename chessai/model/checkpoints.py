"""Checks and copies of checkpoint files."""
import os
import shutil

import torch

from chessai.config import NO_PROMOTE
from chessai.model.cnn import ChessCNN
from chessai.utils.paths import BEST_MODEL, CANDIDATE_MODEL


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
    iteration and spiral. On any load error, treat as not-finite so we fall back to the champion."""
    try:
        ck = torch.load(path, map_location='cpu', weights_only=True)
        sd = ck.get('model_state_dict', ck) if isinstance(ck, dict) else ck
        return all(torch.isfinite(v).all() for v in sd.values() if torch.is_tensor(v))
    except Exception:
        return False


def _promote_best():
    """Copy candidate → best, unless NO_PROMOTE (dry-run eval that must not mutate the champion)."""
    if NO_PROMOTE:
        print("  (NO_PROMOTE: keeping best_model.pth unchanged)")
    else:
        shutil.copyfile(CANDIDATE_MODEL, BEST_MODEL)
