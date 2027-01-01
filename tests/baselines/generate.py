"""Record the current code's outputs as golden files. See README.md before running this.

    python3 tests/baselines/generate.py [name ...] [--force]
"""
import argparse
import json
import platform
import subprocess
import sys

import chess
import common as c

BASELINES = {   # board_planes first: network reads it
    "board_planes": c.board_planes,
    "move_indices": c.move_indices,
    "network": lambda: c.network_outputs(c.seeded_network()),
    "mcts": lambda: c.mcts_result(c.seeded_network()),
    "mcts_deep": c.mcts_deep_result,
    "training_step": c.training_step,
    "checkpoint": c.checkpoint_manifest,
}
ARRAYS = ("board_planes", "network")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"default: all of {', '.join(BASELINES)}")
    parser.add_argument("--force", action="store_true", help="overwrite existing golden files")
    args = parser.parse_args()
    names = args.names or list(BASELINES)
    if unknown := set(names) - set(BASELINES):
        parser.error(f"unknown baseline: {', '.join(sorted(unknown))}")

    paths = {n: c.GOLDEN / f"{n}.{'npz' if n in ARRAYS else 'json'}" for n in names}
    existing = [p.name for p in paths.values() if p.exists()]
    if existing and not args.force:
        sys.exit(f"Refusing to overwrite {', '.join(existing)}.\n"
                 "A golden file changes only when the behaviour is MEANT to change, never to make a refactor pass.\n"
                 "If that is the case, re-run with --force.")

    c.GOLDEN.mkdir(exist_ok=True)
    env_path = c.GOLDEN / "environment.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else {}
    head = subprocess.run(["git", "-C", str(c.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cpu = next((line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "?")
    for name, path in paths.items():
        if name == "checkpoint" and not c.CHAMPION.exists():
            print(f"skipped checkpoint: no {c.CHAMPION.relative_to(c.ROOT)}")
            continue
        result = BASELINES[name]()
        if name in ARRAYS:
            c.np.savez_compressed(path, **result)
        else:
            path.write_text(json.dumps(result, indent=1) + "\n")
        env[name] = {"commit": head, "python": platform.python_version(), "torch": c.torch.__version__,
                     "numpy": c.np.__version__, "chess": chess.__version__, "cpu": cpu,
                     "cpp_module_sha256": c.file_hash(c.mcts_engine_cpp.__file__)}
        print(f"wrote {path.relative_to(c.ROOT)}")
    env_path.write_text(json.dumps(env, indent=1) + "\n")


if __name__ == "__main__":
    main()
