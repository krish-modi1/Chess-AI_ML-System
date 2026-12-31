"""Which iteration and phase a run starts at, and the checkpoint that records progress."""
import json
import os

from chessai.utils.paths import DATA_DIR, RUN_STATE_FILE


def get_start_iteration(data_dir):
    if not os.path.exists(data_dir):
        return 1
    
    subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)) and d.startswith("iter_")]
    if not subdirs:
        return 1
        
    try:
        nums = [int(d.split("_")[1]) for d in subdirs]
        return max(nums) + 1
    except ValueError:
        return 1


# Phase-level checkpoint. get_start_iteration() only sees self-play data dirs, so it treats
# "self-play done" as "iteration done" and would skip an iteration's training+eval if the run
# stopped between phases. run_state.json records the last completed phase so a restart resumes
# at the NEXT phase of the same iteration.
_PHASES = ("self_play", "training", "eval")

def save_phase(iteration, phase, extra=None):
    os.makedirs(DATA_DIR, exist_ok=True)
    state = {"iteration": iteration, "phase": phase}
    if extra:
        state.update(extra)   # e.g. training losses, so a resume-into-eval keeps them (not 0.0)
    tmp = RUN_STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        # default= coerces numpy/torch scalars in train_metrics to plain numbers for JSON.
        json.dump(state, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, RUN_STATE_FILE)  # atomic write


def load_resume_point():
    """Return (start_iteration, start_phase, extra) where start_phase is 1=self-play, 2=training,
    3=eval — the phase the FIRST iteration of this run should begin at — and extra is any non-phase
    payload persisted with the checkpoint (e.g. the training losses, so a resume-into-eval logs the
    real numbers instead of 0.0). Falls back to the data-dir scan (fresh self-play of the next
    iteration) when no phase checkpoint exists."""
    data_iter = get_start_iteration(DATA_DIR)
    if not os.path.exists(RUN_STATE_FILE):
        return data_iter, 1, {}
    try:
        with open(RUN_STATE_FILE) as f:
            st = json.load(f)
        it = int(st["iteration"])
        done = _PHASES.index(st["phase"]) + 1          # phases completed so far
        extra = {k: v for k, v in st.items() if k not in ("iteration", "phase")}
        if done >= len(_PHASES):
            return it + 1, 1, {}                       # whole iteration done → next, fresh
        return it, done + 1, extra                     # resume at the phase after the last done
    except Exception:
        return data_iter, 1, {}
