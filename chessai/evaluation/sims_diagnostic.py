"""Does deeper search play stronger? A one-off match, run instead of training."""
import math
import os

from chessai.config import MAX_MOVES_PER_GAME
from chessai.evaluation.arena import run_arena_eval_gpu
from chessai.utils.paths import BEST_MODEL


def run_sims_diagnostic():
    hi = int(os.environ.get("SIMS_HIGH", "2000"))
    lo = int(os.environ.get("SIMS_LOW", "800"))
    gm = int(os.environ.get("DIAG_GAMES", "100"))
    print("=" * 72)
    print(f"SEARCH-SATURATION DIAGNOSTIC — champion @ {hi} sims  vs  same champion @ {lo} sims")
    print(f"  model = {BEST_MODEL}   games = {gm}   (the HIGH-sims side's score is reported)")
    print("=" * 72)
    r = run_arena_eval_gpu(BEST_MODEL, BEST_MODEL, gm, hi, MAX_MOVES_PER_GAME,
                           sims_champ=lo, early_stop=False)
    w, d, l, fd = r["wins"], r["draws"], r["losses"], r["forced_draws"]
    tot = w + d + l + fd
    wr = (w + 0.5 * d + 0.5 * fd) / tot if tot else 0.0
    se = math.sqrt(max(wr * (1.0 - wr), 1e-9) / tot) if tot else 0.0
    print("\n" + "=" * 72)
    print(f"RESULT: HIGH({hi}) scored {100*wr:.1f}% ± {196*se:.1f}%  vs  LOW({lo})"
          f"   [W-D-L-FD {w}-{d}-{l}-{fd}, {tot} games]")
    if wr - 1.96 * se <= 0.55:
        print(f"VERDICT: search looks SATURATED at {lo} sims — deeper search barely wins. Dropping "
              f"self-play sims to {lo} costs ~nothing; the plateau ceiling is the VALUE function, not depth.")
    else:
        print(f"VERDICT: depth MATTERS — {hi}-sim play is clearly stronger than {lo}. Dropping self-play "
              f"sims to {lo} sacrifices real teacher strength; keep sims high.")
    print("=" * 72)
