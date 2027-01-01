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

    def ratings(self, pgn_filepath):
        """{player: {"elo", "plus", "minus", "games"}}. plus and minus reach the ends of the 95% interval. The Elos
        are relative to the average of the players. None if BayesElo failed."""
        if not os.path.exists(self.bayeselo_path):
            print(f"❌ BayesElo not found at {self.bayeselo_path} (scripts/train_vast.sh builds it)")
            return None
        commands = f"readpgn {os.path.abspath(pgn_filepath)}\nelo\nmm\ncovariance\nratings\nx\nx\n"
        try:
            done = subprocess.run([self.bayeselo_path], input=commands, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"❌ BayesElo error: {e}")
            return None
        # Rank Name  Elo  +  -  games score oppo. draws. A name may contain spaces.
        rows = re.findall(r"^\s*\d+ (.+?)\s+(-?\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\d+%", done.stdout, re.M)
        if not rows:
            print(f"❌ Failed to parse BayesElo output (first 500 chars):\n{done.stdout[:500]}")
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
