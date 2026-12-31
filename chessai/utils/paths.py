"""The repo root and the folders and files the pipeline uses."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIRD_PARTY_DIR = os.path.join(ROOT, "third_party")   # holds BayesElo/
MODEL_DIR = os.path.join(ROOT, "chess_ai", "game_engine", "model")
DATA_DIR = os.path.join(ROOT, "chess_ai", "data", "self_play")
METRICS_FILE = os.path.join(MODEL_DIR, "metrics.json")
PGN_DIR = os.path.join(ROOT, "chess_ai", "game_engine", "evaluation", "pgn")
LOG_FILE = os.path.join(ROOT, "chess_ai", "training_log.txt")
OPENING_SUITE = os.path.join(ROOT, "chess_ai", "game_engine", "openings_suite.txt")
