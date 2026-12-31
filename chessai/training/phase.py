"""The training stage: turns the self-play window into a candidate network."""
import os
import shutil
import time

import torch

from chessai.config import (
    ITERATIONS, TRAIN_BATCH_SIZE, TRAIN_EPOCHS, TRAIN_FROM_LINEAGE, TRAIN_LR, TRAIN_WINDOW)
from chessai.model.checkpoints import _params_finite
from chessai.training.trainer import train_model
from chessai.utils.paths import BEST_MODEL, CANDIDATE_MODEL, DATA_DIR, MODEL_DIR
from chessai.utils.process import cleanup_memory


def _update_swa():
    """SWA (KataGo): maintain swa_model.pth = decay·swa + (1−decay)·candidate across iterations.
    Offline only (Option A) — NOT used by the pipeline; probe it vs candidate. Off by default
    (SWA_ENABLE=1 to turn on). Note: benefit is uncertain in our discrete-iteration loop (each
    candidate is an independent fine-tune of best_model, not a continuous trajectory)."""
    if os.environ.get("SWA_ENABLE", "0") != "1" or not os.path.exists(CANDIDATE_MODEL):
        return
    decay = float(os.environ.get("SWA_DECAY", 0.75))
    swa_path = f"{MODEL_DIR}/swa_model.pth"
    cand = torch.load(CANDIDATE_MODEL, map_location="cpu", weights_only=False)
    cand_sd = cand["model_state_dict"] if isinstance(cand, dict) and "model_state_dict" in cand else cand
    if not os.path.exists(swa_path):
        torch.save({"model_state_dict": cand_sd}, swa_path)
        print("  [SWA] initialized swa_model.pth from candidate"); return
    swa = torch.load(swa_path, map_location="cpu", weights_only=False)
    swa_sd = swa["model_state_dict"] if isinstance(swa, dict) and "model_state_dict" in swa else swa
    for k in swa_sd:
        if k in cand_sd and torch.is_floating_point(swa_sd[k]):
            swa_sd[k].mul_(decay).add_(cand_sd[k].float(), alpha=1.0 - decay)
    torch.save({"model_state_dict": swa_sd}, swa_path)
    print(f"  [SWA] updated swa_model.pth (decay={decay})")


def run_training_phase(iteration):
    print(f"\n=== ITERATION {iteration}: TRAINING PHASE ===")
    cleanup_memory()  # Clear VRAM before training

    # Wait for the inference server subprocess's CUDA memory to be reclaimed by the
    # GPU driver before allocating training tensors. The server process has exited by
    # this point but the driver can take a few seconds to return pages to the free pool.
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        free_gb = free / (1024 ** 3)
        total_gb = total / (1024 ** 3)
        # DIAGNOSTIC (iter-72 OOM hunt): the training process OOM'd holding ~22.9GB, but self-play GPU
        # lives in killed subprocesses, so where is it? memory_allocated/reserved = live/cached tensors
        # in THIS process's allocator; mem_get_info free = whole-device free across ALL processes.
        #   allocated≫0  → THIS process leaks across iterations (training state never freed).
        #   allocated≈0 but free≈0 → a leftover subprocess (self-play/eval) still holds the device.
        _alloc = torch.cuda.memory_allocated(0) / (1024 ** 3)
        _resv = torch.cuda.memory_reserved(0) / (1024 ** 3)
        print(f"  [VRAM diag] this-process allocated={_alloc:.2f}GB reserved={_resv:.2f}GB | "
              f"device free={free_gb:.2f}/{total_gb:.2f}GB → "
              f"{'LEAK IN THIS PROCESS' if _alloc > 5 else 'held by ANOTHER process (leftover subproc)'}")
        # Target enough free VRAM for training. 8 GB suits the 22 GB L4; on a small GPU
        # (e.g. 6 GB laptop) 8 GB is unreachable, so scale to 70% of total. Env-overridable.
        target_gb = float(os.environ.get("VRAM_DRAIN_TARGET_GB", min(8.0, total_gb * 0.7)))
        if free_gb < target_gb:
            print(f"  GPU: {free_gb:.1f}/{total_gb:.1f} GB free — waiting for VRAM to drain (target {target_gb:.1f})...")
            deadline = time.time() + 120
            while time.time() < deadline:
                time.sleep(5)
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info(0)
                free_gb = free / (1024 ** 3)
                print(f"  GPU: {free_gb:.1f} GB free")
                if free_gb >= target_gb:
                    break
            if free_gb < target_gb:
                print(f"  ⚠️ VRAM did not drain after 120s — proceeding ({free_gb:.1f} GB free)")
    
    # KL-anchor reference. DEFAULT = a one-time frozen pretrained snapshot (anti-forgetting toward the
    # Lichess-1800 prior). best_model is pretrained until the first promotion, so capture it now.
    pretrained_anchor = f"{MODEL_DIR}/pretrained_anchor.pth"
    if not os.path.exists(pretrained_anchor):
        shutil.copy(BEST_MODEL, pretrained_anchor)
        print(f"  Captured frozen KL-anchor reference → {pretrained_anchor}")

    # KL_ANCHOR_TO_CHAMPION=1 → "reference reset" (Rethinking KL Regularization, arXiv 2510.01555):
    # re-point the anchor at the LIVE champion (best_model) instead of the stale 1800 prior, so the KL
    # penalty regularizes toward CURRENT strong play and the candidate can specialize past 1800 to beat
    # the champion. The champion updates on each promotion, so the reference resets with progress.
    anchor_to_champion = os.environ.get("KL_ANCHOR_TO_CHAMPION", "0") == "1"
    anchor_path = BEST_MODEL if anchor_to_champion else pretrained_anchor

    # Train-from-lineage: build on the latest candidate (continual), not the frozen champion, so
    # gains compound.
    train_base = BEST_MODEL
    if TRAIN_FROM_LINEAGE and os.path.exists(CANDIDATE_MODEL):
        if _params_finite(CANDIDATE_MODEL):
            train_base = CANDIDATE_MODEL
            _anc = "CHAMPION (best_model) [reference-reset]" if anchor_to_champion else "pretrained-1800"
            print(f"  Train-from-lineage: base = candidate.pth  |  KL anchor = {_anc}")
        else:
            print("  ⚠️ candidate.pth has non-finite params (NaN/Inf) — training from the CHAMPION "
                  "instead. A poisoned lineage base trains NaN every iteration (the iter-70 BN "
                  "overflow). Delete candidate.pth to reset the lineage cleanly.")

    p_loss, v_loss, train_metrics = train_model(data_path=DATA_DIR,
                input_model_path=train_base,
                output_model_path=CANDIDATE_MODEL,
                epochs=TRAIN_EPOCHS,
                batch_size=TRAIN_BATCH_SIZE,
                lr=TRAIN_LR,
                window_size=TRAIN_WINDOW,
                total_iterations=ITERATIONS,
                anchor_model_path=anchor_path)

    _update_swa()
    return p_loss, v_loss, train_metrics
