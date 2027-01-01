"""The shared match code: results, colours, openings, and which Stockfish it accepts."""
import math
import os
import stat

import common  # noqa: F401  first: sets CPU, one thread and the hyperparameters
import pytest
from chessai.evaluation import match
from chessai.evaluation.bayeselo_runner import BayesEloRunner
from chessai.evaluation.pgn import make_pgn
from chessai.search.mcts_worker_cpp import MCTSWorker


class Scripted:
    """Plays given moves and records what the match tells it."""
    def __init__(self, moves):
        self.moves, self.heard = moves.split(), []

    def start_game(self):
        self.turns = iter(self.moves)

    def move(self, game):
        return next(self.turns)

    def played(self, uci):
        self.heard.append(uci)


def test_checkmate():
    white, black = Scripted("f2f3 g2g4"), Scripted("e7e5 d8h4")
    game, result = match.play_game(white, black, 100)
    assert (result, game.is_over) == ("0-1", True)
    assert white.heard == black.heard == game.moves


def test_opening_then_players():
    game, _ = match.play_game(Scripted("g1f3"), Scripted("b8c6"), 4, opening="e2e4 e7e5")
    assert game.moves == "e2e4 e7e5 g1f3 b8c6".split()


def test_move_limit_is_a_draw_for_bayeselo_too(tmp_path):
    game, result = match.play_game(Scripted("e2e4"), Scripted("e7e5"), 2)
    assert result == "1/2-1/2" and not game.is_over
    capped = match.Result(0, True, result, True, game.moves)
    won = match.Result(1, False, "0-1", False, "f2f3 e7e5 g2g4 d8h4".split())
    counts = match.tally([capped, won])
    assert (counts["wins"], counts["forced_draws"], counts["games"], counts["win_rate"]) == (1, 1, 2, 0.75)
    if not os.path.exists(BayesEloRunner().bayeselo_path):
        pytest.skip("BayesElo is not built")
    pgn = tmp_path / "games.pgn"
    pgn.write_text("".join(f"{make_pgn('Model', 'Stockfish', r.result, r.moves)}\n\n" for r in (capped, won)))
    assert BayesEloRunner().ratings(pgn)["Model"]["games"] == counts["games"]


def test_illegal_move_counts_nowhere():
    with pytest.raises(RuntimeError, match="illegal move e2e5"):
        match.play_game(Scripted("e2e5"), Scripted(""), 10)


def test_search_plays_without_noise(network):
    """Evaluation must be repeatable: the most visited move, no Dirichlet noise, no random moves."""
    def first_moves():
        player = match.SearchPlayer(MCTSWorker(0, None, None, simulations=32, batch_size=8), network)
        return match.play_game(player, Scripted("e7e5 b8c6"), 4)[0].moves
    assert first_moves() == first_moves()
    assert os.environ["FPU_REDUCTION"] == "0.5"    # the training recipe, loaded before the engine


def fake_engine(path, name):
    path.write_text(f"""#!/bin/sh
while read line; do
  case "$line" in
    uci) echo "id name {name}"; echo uciok;;
    isready) echo readyok;;
    quit) exit;;
  esac
done
""")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_only_stockfish_16(tmp_path):
    match.require_stockfish(fake_engine(tmp_path / "sf16", "Stockfish 16"))
    with pytest.raises(RuntimeError, match="Stockfish 16.1"):
        match.require_stockfish(fake_engine(tmp_path / "sf161", "Stockfish 16.1"))
    with pytest.raises(RuntimeError, match="STOCKFISH_PATH is not set"):
        match.require_stockfish(None)
    with pytest.raises(RuntimeError, match="cannot run"):
        match.require_stockfish(str(tmp_path / "missing"))


def test_stockfish_never_plays_unlimited(tmp_path):
    path = fake_engine(tmp_path / "sf16", "Stockfish 16")
    with pytest.raises(ValueError, match="without a limit"):
        match.StockfishPlayer(None, path=path)
    with pytest.raises(Exception, match="UCI_LimitStrength|UCI_Elo"):    # this engine cannot limit its strength
        match.StockfishPlayer(1320, path=path)


@pytest.mark.stockfish
def test_stockfish_clock():
    sf = match.StockfishPlayer(1320, clock=(1.0, 0.1), path=common.STOCKFISH)
    try:
        game, _ = match.play_game(sf, Scripted("e7e5 b8c6 g8f6"), 6)
        assert len(game.moves) == 6 and 0.05 <= sf.left < 1.3
    finally:
        sf.close()
    with pytest.raises(Exception, match="UCI_Elo"):    # the lowest level is 1320
        match.StockfishPlayer(1000, path=common.STOCKFISH)


def test_combined_elo():
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_elo", common.ROOT / "tools/elo/eval_elo.py")
    eval_elo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_elo)
    results = [{"model_elo": e, "elo_lower": e - 30, "elo_upper": e + 30} for e in (2500, 2600)]
    elo, error = eval_elo.combined(results)
    assert elo == pytest.approx(2550) and error == pytest.approx(30 / math.sqrt(2))
