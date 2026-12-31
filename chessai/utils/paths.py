"""The repo root and the folders and files the pipeline uses."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIRD_PARTY_DIR = os.path.join(ROOT, "third_party")   # holds BayesElo/
MODEL_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data", "self_play")
BEST_MODEL = f"{MODEL_DIR}/best_model.pth"             # the champion
CANDIDATE_MODEL = f"{MODEL_DIR}/candidate.pth"
CHAMP_SF_CACHE = f"{MODEL_DIR}/champ_sf.json"   # cached champion Stockfish-gate baseline (see _champ_sf_score)
RUN_STATE_FILE = os.path.join(DATA_DIR, "run_state.json")
METRICS_FILE = os.path.join(ROOT, "results", "metrics.json")
PGN_DIR = os.path.join(ROOT, "results", "pgn")
LOG_FILE = os.path.join(ROOT, "logs", "training_log.txt")
OPENING_SUITE = os.path.join(ROOT, "assets", "openings_suite.txt")
