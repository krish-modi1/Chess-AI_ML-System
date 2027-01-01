"""scripts/machine_report.py: reading the outputs of other programs, its errors, warnings and files."""
import importlib.util
import json
import os
import subprocess
import sys

import common
import pytest

SCRIPT = common.ROOT / "scripts/machine_report.py"
spec = importlib.util.spec_from_file_location("machine_report", SCRIPT)
machine_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(machine_report)

# Recorded outputs, shortened.
LSCPU = """\
Architecture:                            x86_64
CPU(s):                                  16
Model name:                              AMD Ryzen 9 6900HS with Radeon Graphics
Model:                                   68
Hypervisor vendor:                       Microsoft
"""
MEMINFO = """\
MemTotal:       15591292 kB
MemFree:         6705860 kB
MemAvailable:   12673112 kB
"""
NVIDIA_SMI = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144, 621.47\n"
STOCKFISH = """\
Stockfish 16 by the Stockfish developers (see AUTHORS file)
id name {name}
id author the Stockfish developers (see AUTHORS file)
option name UCI_Elo type spin default 1320 min 1320 max 3190
uciok

Compiled by g++ (GNUC) 13.3.0 on Linux
Compilation settings include:  {build}
__VERSION__ macro expands to: 13.3.0
"""
AVX2, SSE41, APT = "64bit AVX2 SSE41 SSSE3 SSE2 POPCNT", "64bit SSE41 SSSE3 SSE2 POPCNT", "64bit SSE2"
BENCH = """\
===========================
Total time (ms) : 1462
Nodes searched  : 2593605
Nodes/second    : {speed}
"""


def test_parsing():
    assert machine_report.parse_cpu(LSCPU) == "AMD Ryzen 9 6900HS with Radeon Graphics"
    assert machine_report.parse_cpu(None) is None
    assert machine_report.parse_gpus(NVIDIA_SMI) == [
        {"name": "NVIDIA GeForce RTX 3060 Laptop GPU", "vram_gb": 6.0, "driver": "621.47"}]
    assert machine_report.parse_gpus(None) == []    # no nvidia-smi
    assert machine_report.parse_stockfish(STOCKFISH.format(name="Stockfish 16", build=AVX2)) == ("Stockfish 16", AVX2)
    assert machine_report.parse_stockfish(None) == (None, None)
    assert machine_report.parse_bench(BENCH.format(speed=1774011)) == 1774011


def test_memory_of_a_container():
    assert machine_report.parse_memory(MEMINFO, "max\n") == (14.9, 12.1)
    assert machine_report.parse_memory(MEMINFO, str(8 * 1024 ** 3), str(3 * 1024 ** 3)) == (8.0, 5.0)


def fake_stockfish(path, name="Stockfish 16", build=AVX2, speed=1774011):
    answers = path.parent / f"{path.name}.txt"
    answers.write_text(STOCKFISH.format(name=name, build=build))
    path.write_text(f'#!/bin/sh\nif [ "$1" = bench ]; then echo "Nodes/second    : {speed}" >&2; else cat {answers}; fi\n')
    path.chmod(0o755)
    return str(path)


def run(stockfish, out, *options, **env):
    """Without the installed packages (-I -S), as on a fresh machine. Importing torch would also be slow."""
    env = {k: v for k, v in os.environ.items() if k != "NUM_WORKERS"} | env
    return subprocess.run([sys.executable, "-I", "-S", SCRIPT, "--stockfish", stockfish, "--out", out, *options], env=env,
                          capture_output=True, text=True)


@pytest.mark.parametrize("name, build, message", [
    ("Stockfish 16.1", AVX2, "is Stockfish 16.1, not Stockfish 16"),
    ("Stockfish 16", SSE41, "a build without AVX2"),
    ("Stockfish 16", APT, "a build without AVX2"),
])
def test_wrong_stockfish_is_an_error(name, build, message, tmp_path):
    done = run(fake_stockfish(tmp_path / "sf", name, build), tmp_path / "out")
    assert done.returncode != 0 and message in done.stderr
    assert not (tmp_path / "out").exists()


def test_missing_stockfish_is_an_error(tmp_path):
    for path in ("", str(tmp_path / "missing")):
        assert run(path, tmp_path / "out").returncode != 0


def test_reports_and_index(tmp_path):
    out = tmp_path / "out"
    first = run(fake_stockfish(tmp_path / "sf"), out)
    assert first.returncode == 0, first.stderr
    report_id = first.stdout.splitlines()[-1].removeprefix("Report id: ")
    report = json.loads((out / f"{report_id}.json").read_text())
    assert report["id"] == report_id and report["stockfish"]["nodes_per_second"] == 1774011
    assert report["threads"] >= 1 and report["ram_total_gb"] >= report["ram_available_gb"] > 0
    assert report["num_workers"] is None and not report["warnings"]

    # Slower than the reference and than this host's previous report, and far too many workers.
    second = run(fake_stockfish(tmp_path / "slow", speed=1309901), out, NUM_WORKERS="100000")
    assert second.stdout.count("WARNING") == 4 and "-26% against the reference" in second.stdout
    assert "this host's previous report" in second.stdout
    lines = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert [line["stockfish_nodes_per_second"] for line in lines] == [1774011, 1309901]

    assert run(fake_stockfish(tmp_path / "sf"), out, "--no-save").returncode == 0
    assert len((out / "index.jsonl").read_text().splitlines()) == 2


def test_worker_warnings():
    report = {"threads": 96, "ram_available_gb": 140.0, "stockfish": {"nodes_per_second": 1_500_000}}
    assert machine_report.warnings_for(report, 1_774_011, None, 130) == []    # the recipe of the Vast machine
    assert "104 GB" in machine_report.warnings_for(report | {"ram_available_gb": 90.0}, None, None, 130)[0]
    assert "twice the 64" in machine_report.warnings_for(report | {"threads": 64}, None, None, 130)[0]


def test_compare(tmp_path):
    for name, speed in (("a", 1774011), ("b", 1309901)):
        run(fake_stockfish(tmp_path / name, speed=speed), tmp_path / f"out_{name}")
    a, b = (next((tmp_path / f"out_{name}").glob("2*.json")) for name in "ab")
    text = subprocess.run([sys.executable, SCRIPT, "--compare", a, b], capture_output=True, text=True, check=True).stdout
    assert "0.74 times the speed" in text and "cross-check" in text
    text = subprocess.run([sys.executable, SCRIPT, "--compare", a, a], capture_output=True, text=True, check=True).stdout
    assert "can be compared" in text


def test_model_without_the_package(tmp_path):
    """On a fresh machine: no chessai and no torch. The hash is there, the search speed is skipped."""
    (tmp_path / "model.pth").write_bytes(b"weights")
    done = run(fake_stockfish(tmp_path / "sf"), tmp_path / "out", "--no-save", "--model", tmp_path / "model.pth")
    assert done.returncode == 0, done.stderr
    assert "skipped (ModuleNotFoundError" in done.stdout and "PyTorch          not installed" in done.stdout


@pytest.mark.slow
@pytest.mark.stockfish
@pytest.mark.checkpoint
def test_this_machine(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}    # common.py hides the GPU
    done = subprocess.run([sys.executable, SCRIPT, "--stockfish", common.STOCKFISH, "--out", tmp_path, "--model",
                           common.CHAMPION], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    report = json.loads(next(tmp_path.glob("2*.json")).read_text())
    assert report["cpu"] and report["git"]["commit"] and report["stockfish"]["nodes_per_second"] > 100_000
    search = report["model"]["search"]
    assert search.get("nodes_per_second", 0) > 0 or search["skipped"] == "no GPU"
