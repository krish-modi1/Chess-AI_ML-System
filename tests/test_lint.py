"""Undefined names and unused imports. A name that is left over after a change only fails when its line runs."""
import subprocess
import sys

import common


def lint(*paths):
    """ruff's exit code is 0 for clean, 1 for findings. Anything else, such as a missing ruff, must not pass."""
    return subprocess.run([sys.executable, "-m", "ruff", "check", "--isolated", "--no-cache", "--select", "F401,F821",
                           "--output-format", "concise", *paths], cwd=common.ROOT, capture_output=True, text=True)


def test_no_undefined_names_or_unused_imports():
    done = lint("chessai", "scripts", "tools", "tests")
    assert "No module named ruff" not in done.stderr, 'ruff is missing: pip install -e ".[dev]"'
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_check_works(tmp_path):
    (tmp_path / "bad.py").write_text("import os\n\n\ndef f():\n    return iters\n")
    done = lint(tmp_path)
    assert done.returncode == 1 and "F401" in done.stdout and "F821" in done.stdout
