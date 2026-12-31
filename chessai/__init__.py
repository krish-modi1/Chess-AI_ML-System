from chessai import config  # noqa: F401  First: the engine and the math libraries read the environment on load
import torch  # noqa: F401  Before mcts_engine_cpp: the other order crashes Python
