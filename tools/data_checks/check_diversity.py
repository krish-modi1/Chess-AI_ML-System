"""Self-play game-diversity check — reads an iteration's recorded positions (states) and reports
opening diversity + overall position repetition, so you can tell if self-play is collapsing
(low diversity → over-fit/saturated targets) or staying varied.

Usage (from repo root):
    python3 tools/data_checks/check_diversity.py            # latest numeric iter
    python3 tools/data_checks/check_diversity.py 24          # iter_24
    python3 tools/data_checks/check_diversity.py iter_aws    # a named bank dir
"""
import sys, glob, os, hashlib, math
from collections import Counter
import numpy as np

from chessai.utils.paths import DATA_DIR, iteration_folders
from opening import OPENING_PLY, opening_signature


def pick_dir(arg):
    if arg and arg.isdigit():
        return f"{DATA_DIR}/iter_{arg}"
    if arg:
        return arg if os.path.isdir(arg) else f"{DATA_DIR}/{arg}"
    folders = iteration_folders()
    if not folders:
        sys.exit(f"no iter_N folder in {DATA_DIR}")
    return folders[max(folders)]


def H(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).digest()[:10]


d = pick_dir(sys.argv[1] if len(sys.argv) > 1 else None)
files = sorted(glob.glob(f"{d}/*.npz"))
if not files:
    sys.exit(f"no .npz in {d}")

openings, all_pos, total, lens = Counter(), set(), 0, []
for f in files:
    s = np.load(f)["states"]
    if len(s) == 0:
        continue
    if (signature := opening_signature(s)) is not None:
        openings[signature] += 1
    for st in s:
        all_pos.add(H(st))
        total += 1
    lens.append(len(s))

ng = sum(openings.values())
ent = -sum((c / ng) * math.log2(c / ng) for c in openings.values())
max_ent = math.log2(ng) if ng > 1 else 1.0

print(f"=== self-play diversity: {os.path.basename(d)} ===")
print(f"games {len(lens)} | recorded positions {total} | unique positions {len(all_pos)} "
      f"({100 * len(all_pos) / total:.1f}%  — low % = repetitive lines)")
print(f"distinct openings (position after {OPENING_PLY} plies): {len(openings)} of {ng} games"
      + (f"; {len(lens) - ng} games too short" if len(lens) > ng else ""))
print(f"opening entropy: {ent:.2f} / {max_ent:.2f} bits  ({100 * ent / max_ent:.0f}% of max; "
      f"100% = every game a distinct opening)")
print("top opening clusters (share of games):")
for sig, c in openings.most_common(8):
    print(f"   {sig.hex()}: {c:>4} games  {100 * c / ng:5.1f}%")
print(f"game length (recorded plies): mean {np.mean(lens):.1f}  median {int(np.median(lens))}  "
      f"range [{min(lens)}, {max(lens)}]")
