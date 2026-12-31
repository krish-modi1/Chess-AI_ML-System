"""The repo root and the folders and files the pipeline uses.

DATA_DIR, MODEL_DIR, CHAMPION_PATH, LOG_DIR, METRICS_FILE, PGN_DIR and PLOT_DIR can be set in the environment. A
relative path starts at the repo root.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _path(name, default):
    return os.path.join(ROOT, os.environ.get(name, default))


DATA_DIR = _path("DATA_DIR", "data/self_play")
MODEL_DIR = _path("MODEL_DIR", "models")
LOG_DIR = _path("LOG_DIR", "logs")
METRICS_FILE = _path("METRICS_FILE", "results/metrics.json")
PGN_DIR = _path("PGN_DIR", "results/pgn")
PLOT_DIR = _path("PLOT_DIR", "results/plots")

# The champion. Training starts from this file, and every promotion overwrites it.
BEST_MODEL = _path("CHAMPION_PATH", os.path.join(MODEL_DIR, "best_model.pth"))
CANDIDATE_MODEL = os.path.join(MODEL_DIR, "candidate.pth")
CHAMP_SF_CACHE = os.path.join(MODEL_DIR, "champ_sf.json")      # the champion's Stockfish score (_champ_sf_score)
RUN_STATE_FILE = os.path.join(DATA_DIR, "run_state.json")
LOG_FILE = os.path.join(LOG_DIR, "training_log.txt")
THIRD_PARTY_DIR = os.path.join(ROOT, "third_party")            # holds BayesElo/
OPENING_SUITE = os.path.join(ROOT, "assets", "openings_suite.txt")
