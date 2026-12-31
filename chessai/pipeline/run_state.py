"""Where a run starts, and the file that records its progress.

The self-play folders (iter_1, iter_2, ...) and run_state.json must agree. run_state.json belongs to one machine and
is not in git, so a copy left over from an older run would otherwise repeat iterations that already have data.
"""
import json
import os

from chessai.utils.paths import DATA_DIR, RUN_STATE_FILE

PHASES = ("self_play", "training", "eval")


def save_phase(iteration, phase, extra=None):
    """Record the last phase that finished, so that a restart continues with the next one."""
    os.makedirs(DATA_DIR, exist_ok=True)
    state = {"iteration": iteration, "phase": phase}
    if extra:
        state.update(extra)   # e.g. training losses, so a resume-into-eval keeps them (not 0.0)
    tmp = RUN_STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        # default= coerces numpy/torch scalars in train_metrics to plain numbers for JSON.
        json.dump(state, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, RUN_STATE_FILE)  # atomic write


def newest_iteration(data_dir):
    """The highest N with a folder iter_N, or 0."""
    names = os.listdir(data_dir) if os.path.isdir(data_dir) else []
    return max((int(n[5:]) for n in names
                if n.startswith("iter_") and n[5:].isdecimal() and os.path.isdir(os.path.join(data_dir, n))), default=0)


def resume_point(data_dir, state_file, start_iteration=None):
    """Decide where to start: (iteration, phase, saved, reason).

    phase is 1 self-play, 2 training or 3 evaluation. saved holds what save_phase() stored besides the phase.
    start_iteration (the START_ITERATION setting) wins over everything and starts with self-play. Otherwise
    run_state.json decides, and without that file the self-play folders do.
    """
    newest = newest_iteration(data_dir)
    if start_iteration is not None:
        if start_iteration < 1:
            raise SystemExit(f"ERROR: START_ITERATION={start_iteration}, but iterations start at 1.")
        return start_iteration, 1, {}, f"START_ITERATION is set (newest self-play data: iter_{newest})"
    if not os.path.exists(state_file):
        found = f"the newest self-play data is iter_{newest}" if newest else "there is no self-play data"
        return newest + 1, 1, {}, f"no run_state.json, and {found}"

    fix = ("Set START_ITERATION to the iteration to start at (once, not for later restarts), "
           f"or move {state_file} away to start at iteration {newest + 1}.")
    try:
        with open(state_file) as f:
            saved = json.load(f)
        iteration = int(saved.pop("iteration"))
        done = PHASES.index(saved.pop("phase")) + 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise SystemExit(f"ERROR: cannot read {state_file} ({e!r}). {fix}")
    # After "eval" the next self-play may already have begun.
    expected = (iteration, iteration + 1) if done == len(PHASES) else (iteration,)
    if newest not in expected:
        raise SystemExit(f"ERROR: run_state.json says iteration {iteration} finished {PHASES[done - 1]}, but the newest "
                         f"self-play data in {data_dir} is iter_{newest}. {fix}")
    reason = f"run_state.json says iteration {iteration} finished {PHASES[done - 1]}"
    if done == len(PHASES):
        return iteration + 1, 1, {}, reason
    return iteration, done + 1, saved, reason
