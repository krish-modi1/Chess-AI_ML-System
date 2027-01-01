"""The machine report of a run: scripts/machine_report.py, run as a separate program."""
import os
import re
import subprocess
import sys

from chessai.utils.paths import METRICS_FILE, ROOT


def machine_report():
    """Saves a report in the folder machines/ next to metrics.json and returns its id. Run it when the CPU is idle.
    Returns None if it fails: that must never stop a training run."""
    command = [sys.executable, os.path.join(ROOT, "scripts", "machine_report.py"),
               "--out", os.path.join(os.path.dirname(METRICS_FILE), "machines")]
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        print(f"\n[Machine report]\n{done.stdout}")
        return re.search(r"^Report id: (.+)$", done.stdout, re.M)[1]
    except Exception as e:
        print(f"[Machine report] ⚠️ failed, the run continues: {e!r}")
        return None
