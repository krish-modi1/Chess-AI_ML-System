"""The repo root and the folders and files the pipeline uses."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIRD_PARTY_DIR = os.path.join(ROOT, "third_party")   # holds BayesElo/
