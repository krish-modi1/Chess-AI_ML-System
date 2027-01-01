"""What self-play saves must describe the game it played: one real game, with random numbers as the network."""
import queue
import threading

import common  # noqa: F401  sets the search settings before the engine loads
import numpy as np
import pytest
import torch
from chessai.game.chess_env import ChessGame
from chessai.game.move_encoding import move_to_index
from chessai.selfplay import worker

import autopsy

TEMP_MOVES = 10


@pytest.fixture(scope="module")
def saved_game(tmp_path_factory):
    """(the arrays of the file, its path, the game, every input the network got)"""
    folder, games, seen = tmp_path_factory.mktemp("self_play"), [], set()

    class RecordedGame(ChessGame):
        def __init__(self):
            super().__init__()
            games.append(self)

    requests, replies = queue.Queue(), queue.Queue()
    inputs, policies, values = (torch.zeros(1, 8, *shape).share_memory_() for shape in ((120, 8, 8), (4672,), (3,)))

    def serve():
        rng = torch.Generator().manual_seed(0)
        while (request := requests.get()) is not None:
            for i in range(request[1]):
                seen.add(inputs[0, i].numpy().tobytes())
                policies[0, i] = torch.randn(4672, generator=rng)
                values[0, i] = torch.randn(3, generator=rng)
            replies.put((request[1],))

    with pytest.MonkeyPatch.context() as patch:
        for name, value in dict(
                DATA_DIR=str(folder), SEED_BASE=0, SIMULATIONS=32, FAST_SIMULATIONS=16, FULL_SEARCH_PROB=0.5,
                TEMP_MOVES=TEMP_MOVES, MAX_MOVES_PER_GAME=60, USE_OPENING_BOOK=True, OPENING_BOOK_PROB=1.0,
                WORKER_BATCH_SIZE=8, ChessGame=RecordedGame, setup_child_logging=lambda: None,
                OPENING_BOOK=["g1f3 g8f6 f3g1 f6g8 e2e4"]).items():    # the starting position comes back at ply 4
            patch.setattr(worker, name, value)
        patch.delattr(worker.os, "sched_setaffinity", raising=False)
        server = threading.Thread(target=serve)
        server.start()
        try:
            worker.run_worker_batch(0, requests, replies, 1, 1, shm_inp=inputs, shm_pol=policies, shm_val=values)
        finally:
            requests.put(None)
            server.join()
    [path], [game] = folder.glob("iter_1/*.npz"), games
    with np.load(path) as data:
        return {k: data[k] for k in data.files}, path, game, seen


def plies(data):
    return 2 * (np.rint(data["states"][:, 119, 0, 0] * 400).astype(int) - 1) + data["states"][:, 117, 0, 0].astype(int)


def test_autopsy_passes(saved_game):
    result = autopsy.check_game(str(saved_game[1]))
    assert not result["fails"] and not any(result["known"].values()), result
    assert result["last_ply"] == len(saved_game[2].moves) - 1


def test_states_are_what_the_search_saw(saved_game):
    """Search and training data must encode a position alike, also one whose history holds a repetition."""
    data, _, _, seen = saved_game
    assert data["states"][:, [14 * k + 12 for k in range(1, 8)]].any(), "no repetition in the history: a weak test"
    assert all(state.tobytes() in seen for state in data["states"])


def test_policy_targets_keep_the_visits_of_every_searched_move(saved_game):
    data = saved_game[0]
    greedy = data["policies"][plies(data) >= TEMP_MOVES]
    assert len(greedy) and ((greedy > 0).sum(axis=1) > 1).all()


def test_labels_follow_the_moves_of_the_game(saved_game):
    data, _, game, _ = saved_game
    ply, moves = plies(data), [move_to_index(uci) for uci in game.moves] + [-1]
    assert (np.diff(ply) > 1).any(), "every ply was stored: a weak test"
    assert data["played"].tolist() == [moves[p] for p in ply]
    assert data["reply"].tolist() == [moves[p + 1] for p in ply]
    np.testing.assert_allclose(data["plies_left"], (len(game.moves) - 1 - ply) / 100, atol=1e-6)


def test_workers_do_not_share_random_numbers(monkeypatch, tmp_path):
    """The engine's seed is the worker's plus the number of the search: no two workers may reach the same one."""
    seeds = []

    class NoSearch(worker.MCTSWorker):
        def __init__(self, *args, seed, **kwargs):
            seeds.append(seed)

    monkeypatch.setattr(worker, "MCTSWorker", NoSearch)
    monkeypatch.setattr(worker, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(worker, "setup_child_logging", lambda: None)
    monkeypatch.setattr(worker.time, "time", lambda: 1.8e9)
    monkeypatch.delattr(worker.os, "sched_setaffinity", raising=False)
    for worker_id in range(200):
        worker.run_worker_batch(worker_id, None, None, game_limit=0, iteration=1)
    searches = 100 * 250    # far more games than a worker plays in an iteration
    assert min(np.diff(seeds)) > searches and max(seeds) + searches < 2 ** 32
