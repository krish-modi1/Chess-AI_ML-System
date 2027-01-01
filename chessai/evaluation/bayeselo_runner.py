"""Ratings from PGN files, by the BayesElo program in third_party/BayesElo."""
import os
import re
import subprocess

from chessai.utils.paths import THIRD_PARTY_DIR


class BayesEloRunner:
    def __init__(self, stockfish_elo=None, binary=os.path.join(THIRD_PARTY_DIR, "BayesElo", "bayeselo")):
        """stockfish_elo: the rating that run() assigns to Stockfish."""
        self.stockfish_elo = stockfish_elo
        self.bayeselo_path = binary

    def _execute(self, pgn_filepath, *commands):
        """BayesElo's output for these commands on the games of a PGN file, or None if it failed."""
        if not os.path.exists(self.bayeselo_path):
            print(f"❌ BayesElo not found at {self.bayeselo_path} (scripts/train_vast.sh builds it)")
            return None
        commands = "\n".join([f"readpgn {os.path.abspath(pgn_filepath)}", *commands, "x", "x", "x", ""])
        try:
            return subprocess.run([self.bayeselo_path], input=commands, capture_output=True, text=True, timeout=300).stdout
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"❌ BayesElo error: {e}")
            return None

    def ratings(self, pgn_filepath):
        """{player: {"elo", "plus", "minus", "games"}}. plus and minus reach the ends of the 95% interval. The Elos
        are relative to the average of the players. None if BayesElo failed."""
        output = self._execute(pgn_filepath, "elo", "mm", "covariance", "ratings")
        if output is None:
            return None
        # Rank Name  Elo  +  -  games score oppo. draws. A name may contain spaces.
        rows = re.findall(r"^\s*\d+ (.+?)\s+(-?\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\d+%", output, re.M)
        if not rows:
            print(f"❌ Failed to parse BayesElo output (first 500 chars):\n{output[:500]}")
            return None
        return {name: {"elo": int(elo), "plus": int(plus), "minus": int(minus), "games": int(games)}
                for name, elo, plus, minus, games in rows}

    def run(self, pgn_filepath):
        """The rating of "Model" in a match against Stockfish, on Stockfish's scale, with its 95% interval."""
        ratings = self.ratings(pgn_filepath)
        if not ratings:
            return None
        model = ratings.get("Model")
        stockfish = next((r for name, r in ratings.items() if name.startswith("Stockfish")), None)
        if model is None or stockfish is None:
            print(f"❌ BayesElo rated {list(ratings)}, not a model and Stockfish")
            return None
        elo = self.stockfish_elo + model["elo"] - stockfish["elo"]
        return {"model_elo": elo, "model_ci_lower": elo - model["minus"], "model_ci_upper": elo + model["plus"]}

    def anchored(self, pgn_filepath, player, anchors):
        """(Elo, lower, upper) of `player` with its 95% interval, while every opponent keeps its Elo in
        `anchors` = {name: Elo}. None if BayesElo failed."""
        output = self._execute(pgn_filepath, "players", "elo", "mm", "scale")
        if output is None:
            return None
        numbers = {name: int(number) for number, name in re.findall(r"^\s*(\d+) (.+?)\s+\d+\s+[\d.]+\s*$", output, re.M)}
        scale = re.search(r"EloRating>(0\.\d+)$", output, re.M)
        if scale is None or set(numbers) != {player, *anchors}:
            print(f"❌ BayesElo read the players {sorted(numbers)}, not {player} and {sorted(anchors)}")
            return None
        # `elo N X` sets ratings in BayesElo's internal unit, which `scale` converts to ordinary Elo. They are entered
        # relative to the middle, because its range is -1500 to 1500.
        # exactdist gives the likelihood of one player's rating. Whatever its help says, it does not hold the others
        # still: it moves them the other way, so that the average of the n players stays the same. Only differences
        # count, so n / (n - 1) corrects that.
        scale, middle = float(scale[1]), sum(anchors.values()) / len(anchors)
        output = self._execute(
            pgn_filepath, "elo", "resolution 3001", "mm", f"elo {numbers[player]} 0",
            *(f"elo {numbers[name]} {(elo - middle) / scale:.3f}" for name, elo in anchors.items()),
            f"exactdist {numbers[player]}", "mostlikely", "lower", "upper")
        found = re.findall(r"Distribution>(-?[\d.]+)$", output or "", re.M)
        if len(found) != 3:
            print(f"❌ Failed to parse BayesElo output (last 500 chars):\n{(output or '')[-500:]}")
            return None
        moved = len(numbers) / (len(numbers) - 1)
        return tuple(middle + scale * moved * float(x) for x in found)
