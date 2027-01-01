"""Matches between two networks."""
from chessai.config import ARENA_EARLY_STOP, EVAL_WORKERS, PROMOTION_WIN_RATE
from chessai.evaluation.match import Network, run_match, tally
from chessai.game.openings import ARENA_OPENINGS


def run_arena_eval_gpu(cand_model, champ_model, num_games, sims, max_moves, sims_champ=None, early_stop=True):
    """Candidate against champion. Every opening of the suite is played twice, once with each colour, so its imbalance
    cancels. Returns the tally from the candidate's side."""
    def decided(t):
        """True once the remaining games cannot change the gate's decision. Same expression as the gate's."""
        score, left = t["wins"] + 0.5 * (t["draws"] + t["forced_draws"]), num_games - t["games"]
        return (score + left) / num_games < PROMOTION_WIN_RATE or score / num_games >= PROMOTION_WIN_RATE

    print(f"  Arena: candidate + champion on 2 GPU servers ({num_games} games)")
    t = tally(run_match(Network(cand_model, sims), Network(champ_model, sims_champ or sims), num_games, EVAL_WORKERS,
                        max_moves, "Arena", openings=ARENA_OPENINGS,
                        decided=decided if early_stop and ARENA_EARLY_STOP else None))
    if t["games"] and t["games"] < num_games:
        print(f"  ⏹ Arena: stopped after {t['games']}/{num_games} games")
    return t
