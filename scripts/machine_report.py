#!/usr/bin/env python3
"""Records the machine a run happens on: CPU, RAM, GPU, software, and how fast Stockfish 16 runs.

    python3 scripts/machine_report.py                                 save a report in results/machines/
    python3 scripts/machine_report.py --no-save                       print only, for example to judge a Vast offer
    python3 scripts/machine_report.py --model models/best_model.pth   also the model's hash and search speed
    python3 scripts/machine_report.py --compare A.json B.json         two reports side by side

Needs only the standard library and Stockfish (--stockfish, or $STOCKFISH_PATH), so it runs on a fresh machine. Stops
with an error if Stockfish is not version 16 or its build is older than AVX2. Everything else that looks wrong is a
warning. The last line of a saved report is "Report id: <id>", for the programs that call this one.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(ROOT, "configs", "reference_machine.json")
STOCKFISH_VERSION = "Stockfish 16"
BENCH_RUNS = 3              # the best one counts: single runs on a laptop differ by 30%
SPEED_TOLERANCE = 0.20
GB_PER_WORKER = 0.8         # measured in self-play at 1200 simulations


def run(*command, **kwargs):
    """Standard output and error of a command, or None if it is missing or fails."""
    try:
        done = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120, **kwargs)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


# ── Reading the outputs of other programs ─────────────────────────────────────

def parse_cpu(lscpu):
    found = re.search(r"^Model name:\s*(.+)$", lscpu or "", re.M)
    return found[1].strip() if found else None


def parse_memory(meminfo, limit="", used=""):
    """(total, available) in GB, from /proc/meminfo and the container's limit and use, if it has a limit."""
    kb = dict(re.findall(r"^(\w+):\s+(\d+) kB", meminfo, re.M))
    total, available = (int(kb[name]) / 1024 ** 2 for name in ("MemTotal", "MemAvailable"))
    if limit.strip().isdigit():
        total = min(total, int(limit) / 1024 ** 3)
        available = min(available, (int(limit) - int(used or 0)) / 1024 ** 3)
    return round(total, 1), round(available, 1)


def parse_gpus(nvidia_smi):
    """From --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits."""
    rows = [[field.strip() for field in line.split(",")] for line in (nvidia_smi or "").splitlines()]
    return [{"name": r[0], "vram_gb": round(int(r[1]) / 1024, 1), "driver": r[2]}
            for r in rows if len(r) == 3 and r[1].isdigit()]


def parse_stockfish(output):
    """Name and build settings, from its answers to `uci` and `compiler`."""
    name = re.search(r"^id name (.+)$", output or "", re.M)
    build = re.search(r"^Compilation settings include:\s*(.+)$", output or "", re.M)
    return name and name[1].strip(), build and build[1].strip()


def parse_bench(output):
    speed = re.search(r"^Nodes/second\s*:\s*(\d+)", output or "", re.M)
    return speed and int(speed[1])


# ── The report ────────────────────────────────────────────────────────────────

def stockfish_report(path):
    if not path:
        sys.exit("ERROR: no Stockfish: set STOCKFISH_PATH, or use --stockfish. scripts/build_stockfish.sh builds it.")
    output = run(path, input="uci\ncompiler\nquit\n")
    name, build = parse_stockfish(output)
    if name != STOCKFISH_VERSION:
        sys.exit(f"ERROR: {path} is {name or 'not a working Stockfish'}, not {STOCKFISH_VERSION}. "
                 "scripts/build_stockfish.sh builds it.")
    if "AVX2" not in (build or "").split():
        sys.exit(f"ERROR: {path} is a build without AVX2 ({build}). It is much slower, so its games do not compare. "
                 "scripts/build_stockfish.sh builds the right one.")
    runs = [parse_bench(run(path, "bench", "16", "1", "13")) for _ in range(BENCH_RUNS)]
    if None in runs:
        sys.exit(f"ERROR: `{path} bench 16 1 13` failed")
    return {"path": path, "version": name, "build": build, "nodes_per_second": max(runs), "bench_runs": runs}


def threads_available():
    threads = len(os.sched_getaffinity(0))
    quota = read("/sys/fs/cgroup/cpu.max").split()    # a container may get less: "400000 100000" is 4 threads
    if quota and quota[0].isdigit():
        threads = min(threads, max(1, int(quota[0]) // int(quota[1])))
    return threads


def torch_report():
    try:
        import torch
        return {"version": torch.__version__, "cuda": torch.version.cuda}
    except Exception:
        return None


def git_report():
    commit = run("git", "-C", ROOT, "rev-parse", "HEAD")
    if commit is None:
        return None
    changes = run("git", "-C", ROOT, "status", "--porcelain", "--", ".", ":!data", ":!results")
    return {"commit": commit.strip(), "uncommitted_changes": bool(changes)}


def model_report(path):
    with open(path, "rb") as f:
        report = {"path": path, "sha256": hashlib.file_digest(f, "sha256").hexdigest() if sys.version_info >= (3, 11)
                  else hashlib.sha256(f.read()).hexdigest()}
    try:
        report["search"] = search_speed(path)
    except Exception as e:
        report["search"] = {"skipped": f"{type(e).__name__}: {e}"}
    return report


def search_speed(path, simulations=400):
    """Simulations per second of one search at a time, on the GPU, in three fixed positions."""
    import torch
    if not torch.cuda.is_available():
        return {"skipped": "no GPU"}
    from chessai.game.chess_env import ChessGame
    from chessai.model.checkpoints import load_checkpoint
    from chessai.search.mcts_worker_cpp import MCTSWorker
    model = load_checkpoint(path, torch.device("cuda"))[0]
    line = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8".split()

    def search(plies, n):
        game = ChessGame()
        for move in line[:plies]:
            game.push(move)
        MCTSWorker(0, None, None, simulations=n, batch_size=8).search_direct(game, model)

    search(0, 64)    # the first search also starts up CUDA
    started = time.perf_counter()
    for plies in (0, 8, 16):
        search(plies, simulations)
    return {"nodes_per_second": round(3 * simulations / (time.perf_counter() - started)), "simulations": simulations}


def previous_report(out, host):
    """The newest line of the index from this host, or None."""
    lines = [json.loads(line) for line in read(os.path.join(out, "index.jsonl")).splitlines() if line.strip()]
    return next((line for line in reversed(lines) if line["hostname"] == host), None)


def warnings_for(report, reference, previous, workers):
    """What looks wrong, with the numbers. workers: NUM_WORKERS, or None if it is not set."""
    found, speed = [], report["stockfish"]["nodes_per_second"]
    for name, expected in (("the reference", reference), ("this host's previous report", previous)):
        if expected and abs(speed / expected - 1) > SPEED_TOLERANCE:
            found.append(f"Stockfish runs at {speed:,} nodes/s, {speed / expected - 1:+.0%} against {name} ({expected:,})")
    # Workers mostly wait for the GPU, so the recipe puts two on a thread.
    if workers and workers > 2 * report["threads"]:
        found.append(f"NUM_WORKERS={workers} is more than twice the {report['threads']} available threads")
    if workers and workers * GB_PER_WORKER > report["ram_available_gb"]:
        found.append(f"NUM_WORKERS={workers} needs about {workers * GB_PER_WORKER:.0f} GB of RAM ({GB_PER_WORKER} GB each), "
                     f"but {report['ram_available_gb']:.0f} GB are available")
    return found


def make_report(args):
    workers = os.environ.get("NUM_WORKERS")    # first: model_report() imports chessai, which sets it
    stockfish = stockfish_report(args.stockfish)
    now = datetime.datetime.now().astimezone()
    host = socket.gethostname()
    cgroup = "/sys/fs/cgroup/memory."
    total, available = parse_memory(read("/proc/meminfo"), read(cgroup + "max"), read(cgroup + "current"))
    report = {
        "id": f"{now:%Y%m%dT%H%M%S}_{host}", "timestamp": now.isoformat(timespec="seconds"), "hostname": host,
        "wsl": "microsoft" in read("/proc/version").lower(),
        "cpu": parse_cpu(run("lscpu", env={**os.environ, "LC_ALL": "C"})), "threads": threads_available(),
        "ram_total_gb": total, "ram_available_gb": available,
        "gpus": parse_gpus(run("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader,nounits")),
        "torch": torch_report(), "git": git_report(),
        "stockfish": stockfish,
        "model": model_report(args.model) if args.model else None,
    }
    report["num_workers"] = int(workers) if workers else None
    previous = previous_report(args.out, host)
    report["warnings"] = warnings_for(report, json.loads(read(REFERENCE) or "{}").get("nodes_per_second"),
                                      previous and previous["stockfish_nodes_per_second"], report["num_workers"])
    return report


def rows(report):
    """(name, text) pairs, for the summary and the comparison."""
    sf, git, torch, model = report["stockfish"], report["git"], report["torch"], report["model"]
    yield "Host", report["hostname"] + (" (WSL)" if report["wsl"] else "")
    yield "Time", report["timestamp"]
    yield "CPU", f"{report['cpu']}, {report['threads']} threads available"
    yield "RAM", f"{report['ram_available_gb']} of {report['ram_total_gb']} GB available"
    yield "GPU", ", ".join(f"{g['name']}, {g['vram_gb']} GB, driver {g['driver']}" for g in report["gpus"]) or "none"
    yield "PyTorch", f"{torch['version']}, CUDA {torch['cuda']}" if torch else "not installed"
    yield "Stockfish", f"{sf['version']} ({sf['build']})"
    yield "Stockfish speed", f"{sf['nodes_per_second']:,} nodes/s on one thread"
    yield "Code", f"{git['commit'][:9]}{', with uncommitted changes' if git['uncommitted_changes'] else ''}" if git else "no git"
    if model:
        search = model["search"]
        yield "Model", f"{model['path']}, sha256 {model['sha256'][:12]}"
        yield "Search speed", f"{search['nodes_per_second']} nodes/s" if "nodes_per_second" in search \
            else f"skipped ({search['skipped']})"


def save(report, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, report["id"] + ".json"), "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    line = {"id": report["id"], "timestamp": report["timestamp"], "hostname": report["hostname"], "cpu": report["cpu"],
            "threads": report["threads"], "ram_available_gb": report["ram_available_gb"],
            "gpus": [g["name"] for g in report["gpus"]],
            "stockfish_nodes_per_second": report["stockfish"]["nodes_per_second"],
            "commit": report["git"] and report["git"]["commit"], "warnings": len(report["warnings"])}
    with open(os.path.join(out, "index.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")


def compare(a, b):
    left, right = dict(rows(a)), dict(rows(b))
    width = max(len(text) for text in left.values())
    lines = [f"{name:16} {left.get(name, '-'):{width}}   {right.get(name, '-')}"
             for name in dict.fromkeys([*left, *right])]
    ratio = b["stockfish"]["nodes_per_second"] / a["stockfish"]["nodes_per_second"]
    lines += ["", f"Stockfish on the second machine runs at {ratio:.2f} times the speed of the first."]
    if abs(ratio - 1) <= SPEED_TOLERANCE:
        lines.append("That is within 20%: Elo results from the two machines can be compared.")
    else:
        lines.append("That is more than 20% apart: play a cross-check on the second machine (about 100 games at one level of\n"
                     "the first) before comparing Elo results.")
    lines.append("A limited Stockfish 16 chooses its move at a fixed depth (7 at UCI_Elo 2500, 12 at 2900, 19 at 3190), so\n"
                 "the speed matters most at the highest levels, or if Stockfish does not get its time.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="a checkpoint: adds its sha256 and its search speed")
    p.add_argument("--stockfish", default=os.environ.get("STOCKFISH_PATH"), help="default: $STOCKFISH_PATH")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "machines"), help="folder of the reports")
    p.add_argument("--no-save", action="store_true", help="print only")
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="two saved reports side by side")
    args = p.parse_args()
    if args.compare:
        print(compare(*(json.load(open(path)) for path in args.compare)))
        return
    if args.model and not os.path.isfile(args.model):
        sys.exit(f"ERROR: no such model: {args.model}")
    report = make_report(args)
    for name, text in rows(report):
        print(f"{name:16} {text}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    if args.no_save:
        print("Not saved.")
        return
    save(report, args.out)
    print(f"Report id: {report['id']}")


if __name__ == "__main__":
    main()
