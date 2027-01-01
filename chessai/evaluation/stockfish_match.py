"""Matches between a network and Stockfish, and the Elo they give."""
import os

from chessai.config import STOCKFISH_WORKERS
from chessai.evaluation.bayeselo_runner import BayesEloRunner
from chessai.evaluation.match import Network, run_match, tally
from chessai.evaluation.pgn import make_pgn


def run_stockfish_eval_gpu(model_path, num_games, stockfish, sims, max_moves, pgn_path, workers=STOCKFISH_WORKERS):
    """Play the model against `stockfish` (a match.Stockfish), save the games and rate them with BayesElo.
    Returns the result dict, or None if no game was completed."""
    results = run_match(Network(model_path, sims), stockfish, num_games, workers, max_moves, "SF")
    if not results:
        print("❌ All Stockfish eval games failed")
        return None

    os.makedirs(os.path.dirname(os.path.abspath(pgn_path)), exist_ok=True)
    with open(pgn_path, "w") as f:
        for r in results:
            white, black = ("Model", "Stockfish") if r.first_is_white else ("Stockfish", "Model")
            print(make_pgn(white, black, r.result, r.moves, Event="Model vs Stockfish", Round=str(r.game_id + 1)),
                  file=f, end="\n\n")
    t = tally(results)
    w, d, fd, l, n = t["wins"], t["draws"], t["forced_draws"], t["losses"], t["games"]
    print(f"  Saved {n} games to {pgn_path}  (W{w}/D{d}/FD{fd}/L{l})")

    # A sweep has no finite Elo; BayesElo would return a number that only reflects its prior.
    elo = elo_lo = elo_hi = None
    if w == n or l == n:
        note = f"{'100%' if w == n else '0%'} sweep over {n} games — Elo unbounded, {'raise' if w == n else 'lower'} the anchor"
        print(f"  [Elo] not measurable — {note}")
    else:
        rating = BayesEloRunner(stockfish_elo=stockfish.elo).run(pgn_path)
        if rating:
            elo, elo_lo, elo_hi = rating["model_elo"], rating["model_ci_lower"], rating["model_ci_upper"]
            note = f"BayesElo {elo:.0f} vs SF {stockfish.elo} over {n} games"
        else:
            note = "BayesElo failed (is the native binary built on this box? train_vast.sh builds it)"
        print(f"  [Elo] {note}")
    return {
        'model_elo': elo, 'elo_lower': elo_lo, 'elo_upper': elo_hi, 'elo_note': note,
        'win_count': w, 'loss_count': l, 'draw_count': d, 'forced_draw_count': fd,
        'total_games': n, 'win_rate': t["win_rate"],
    }
