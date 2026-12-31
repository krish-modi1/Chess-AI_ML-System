"""Computes every baseline from the CURRENT code. Shared by generate.py (records) and the tests (compare).

Import this before anything from the project: it forces CPU + one thread and loads the shipped
hyperparameters, and both the C++ engine and trainer.py read their settings once, at import.

If a refactor moves modules, update the imports and paths here. Never the golden files.
"""
import collections
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
CHESS_AI = ROOT / "chess_ai"
GOLDEN = Path(__file__).parent / "golden"
CHAMPION = CHESS_AI / "game_engine/model/best_model.pth"
HYPERPARAMS = CHESS_AI / "game_engine/hyperparams.env.sh"

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _load_hyperparams():
    """Export hyperparams.env.sh into this process, starting from a clean shell."""
    out = subprocess.run(["env", "-i", f"PATH={os.environ['PATH']}", "VRAM_MIB=24000", "bash", "-c",
                          f"source '{HYPERPARAMS}' >/dev/null && env -0"],
                         check=True, capture_output=True, text=True).stdout
    for item in filter(None, out.split("\0")):
        key, value = item.split("=", 1)
        if key not in ("PATH", "PWD", "OLDPWD", "SHLVL", "_", "VRAM_MIB"):
            os.environ[key] = value


_load_hyperparams()
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TRAIN_DL_WORKERS="0")
for p in (CHESS_AI / "game_engine", CHESS_AI):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from chessai import mcts_engine_cpp  # noqa: E402
from game_engine import trainer  # noqa: E402
from game_engine.aux_labels import derive_aux_labels  # noqa: E402
from chessai.game.chess_env import ChessGame  # noqa: E402
from chessai.model.cnn import ChessCNN  # noqa: E402
from chessai.search.mcts_worker_cpp import MCTSWorker  # noqa: E402
from chessai.game.move_encoding import move_to_index  # noqa: E402  (the Python port of cpp/src/mcts_engine.h)

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

CASES = json.loads((Path(__file__).parent / "cases.json").read_text())
NETWORK_CASES = ["open_italian", "mid_kiwipete_b", "promo_white", "hist_castled", "game_3_ply37", "game_10_ply120"]
MCTS_CASES = ["hist_najdorf", "game_8_ply92"]
MCTS_SIMS = 64


def replay(case):
    """Play a case on both encoders' boards. History follows self-play: appended AFTER each push."""
    py = ChessGame(fen=case["fen"])
    cpp = mcts_engine_cpp.ChessBoard(case["fen"]) if case["fen"] else mcts_engine_cpp.ChessBoard()
    py_hist, cpp_hist = collections.deque(maxlen=7), collections.deque(maxlen=7)
    for uci in case["moves"].split():
        assert py.push(uci) and cpp.push(uci), f"{case['name']}: illegal move {uci}"
        py_hist.appendleft(py.board.copy())
        cpp_hist.appendleft(cpp.copy())
    return py, list(py_hist), cpp, list(cpp_hist)


def board_planes():
    """{'py/<case>' and 'cpp/<case>': (120, 8, 8) planes}"""
    out = {}
    for case in CASES:
        py, py_hist, cpp, cpp_hist = replay(case)
        out[f"py/{case['name']}"] = py.to_tensor(py_hist)
        out[f"cpp/{case['name']}"] = cpp.to_tensor(cpp_hist)
    return out


def _no_network(leaves):
    return np.zeros((len(leaves), 4672), np.float32), np.zeros(len(leaves), np.float32)


def move_indices():
    """{case: {uci: policy index}} for every legal move, confirmed by the C++ engine both ways.

    C++ does not expose move_to_index, so ask it through a one-simulation search: a prior spike at
    index i must come back as the move (index -> move), with its visit at index i (move -> index).
    """
    out = {}
    for case in CASES:
        py, _, cpp, _ = replay(case)
        table = {}
        for uci in sorted(py.legal_moves()):
            idx = move_to_index(uci)
            prior = np.zeros(4672, np.float32)
            prior[idx] = 30.0
            move, visits = mcts_engine_cpp.MCTSEngine(1, 1).search(cpp.copy(), prior, 0.0, 0, _no_network, False)
            assert move == uci and np.flatnonzero(visits).tolist() == [idx], (
                f"{case['name']}: {uci} -> {idx}, but C++ plays {move} at {np.flatnonzero(visits)}")
            table[uci] = idx
        assert len(set(table.values())) == len(table), f"{case['name']}: two moves share an index"
        assert sorted(cpp.legal_moves()) == sorted(table), f"{case['name']}: C++ and Python legal moves differ"
        out[case["name"]] = table
    return out


def seeded_network(seed=0):
    torch.manual_seed(seed)
    return ChessCNN().eval()


def network_outputs(model):
    """All five heads on fixed planes. Input comes from the golden file, so an encoder change can't leak in."""
    planes = np.load(GOLDEN / "board_planes.npz")
    x = torch.from_numpy(np.stack([planes[f"cpp/{n}"] for n in NETWORK_CASES]))
    with torch.no_grad():
        heads = model(x, with_aux=True)
    return {n: h.numpy() for n, h in zip(("policy", "value", "material", "plies", "reply"), heads)}


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint_manifest():
    """The champion as the network holds it after a strict load: {key: [shape, dtype, sha256]}."""
    raw = torch.load(CHAMPION, map_location="cpu", weights_only=False)  # our own file
    model = ChessCNN()
    model.load_state_dict(raw["model_state_dict"], strict=True)
    return {"file_sha256": file_hash(CHAMPION),
            "tensors": {k: [list(v.shape), str(v.dtype), tensor_hash(v)] for k, v in model.state_dict().items()}}


def mcts_result(model):
    """Visit counts and root value: no noise, no random moves, one thread."""
    out = {}
    for case in (c for c in CASES if c["name"] in MCTS_CASES):
        py, py_hist, _, _ = replay(case)
        worker = MCTSWorker(0, None, None, simulations=MCTS_SIMS, batch_size=8, seed=0)
        # temperature 1 returns visits / total; the played move is sampled from it with the fixed seed.
        move, policy = worker.search_direct(py, model, temperature=1.0, use_dirichlet=False, history=py_hist)
        visits = policy * MCTS_SIMS
        assert np.abs(visits - visits.round()).max() < 1e-3, "policy is not visits / simulations"
        out[case["name"]] = {
            "visits": {uci: int(round(float(visits[move_to_index(uci)]))) for uci in sorted(py.legal_moves())},
            "played": move,
            "network_value": worker.last_root_value,
            "root_value": float(worker.mcts_engine.last_search_value),
        }
    return out


def _hash_evaluator(leaves):
    """Opinionated but fixed stand-in for the network: logits in [0, 4) and a value, both from the FEN."""
    raw = np.stack([np.frombuffer(hashlib.shake_256(b.fen().encode()).digest(4673), np.uint8) for b in leaves])
    return raw[:, :4672].astype(np.float32) / 64, raw[:, 4672].astype(np.float32) / 128 - 1


def mcts_deep_result():
    """A seeded random network searches almost uniformly, so also pin a deep, peaked tree and its reuse."""
    out = {}
    for case in (c for c in CASES if c["name"] in MCTS_CASES):
        _, _, board, _ = replay(case)
        engine, moves = mcts_engine_cpp.MCTSEngine(1200, 8), []
        for _ in range(4):
            prior, value = _hash_evaluator([board])
            move, visits = engine.search(board, prior[0], 1.0, 0, _hash_evaluator, False)
            nonzero = np.flatnonzero(visits)
            moves.append({"played": move, "root_value": float(engine.last_search_value),
                          "visit_share": {str(i): float(visits[i]) for i in nonzero},
                          "distinct_leaves": [engine.leaves_unique, engine.leaves_total]})
            assert engine.advance_root(move)
            board.push(move)
        out[case["name"]] = moves
    return out


def _synthetic_game():
    """Four positions of a fixed line, in exactly the format main.py saves."""
    rng = np.random.default_rng(0)
    game, hist, states, policies = ChessGame(), collections.deque(maxlen=7), [], []
    for uci in "e2e4 c7c5 g1f3 d7d6".split():
        states.append(game.to_tensor(list(hist)))
        policy = np.zeros(4672, np.float32)
        legal = [move_to_index(m) for m in sorted(game.legal_moves())]
        policy[legal] = rng.dirichlet(np.ones(len(legal)))
        policies.append(policy)
        game.push(uci)
        hist.appendleft(game.board.copy())
    states, policies = np.array(states), np.array(policies)
    values = np.array([0, 2, 0, 2], np.int8)
    material, plies_left, reply = derive_aux_labels(states, policies)
    # 2.0 is the "no q" sentinel: that row must fall back to the plain outcome target.
    return dict(states=states, policies=policies, values=values, qvals=np.array([.3, -.2, 2., .6], np.float32),
                material=material, plies_left=plies_left, reply=reply)


def training_step():
    """One optimizer step of the real train_model(); each loss term is captured as the trainer computes it."""
    seen = collections.defaultdict(list)

    def record(name, fn, pick=lambda args, out: out):
        def wrapped(*args, **kwargs):
            out = fn(*args, **kwargs)
            seen[name].append(float(pick(args, out)))
            return out
        return wrapped

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "data/iter_1").mkdir(parents=True)
        np.savez_compressed(tmp / "data/iter_1/game.npz", **_synthetic_game())
        torch.save({"model_state_dict": seeded_network(0).state_dict()}, tmp / "base.pth")
        torch.save({"model_state_dict": seeded_network(1).state_dict()}, tmp / "anchor.pth")
        scaler = torch.amp.GradScaler
        with mock.patch.dict(os.environ, TRAIN_MIN_ITER="0"), \
                mock.patch.object(trainer.F, "mse_loss", record("mse", trainer.F.mse_loss)), \
                mock.patch.object(scaler, "scale", record("total", scaler.scale, lambda a, o: a[1])), \
                mock.patch.object(torch.nn.utils, "clip_grad_norm_", record("norm", torch.nn.utils.clip_grad_norm_)), \
                mock.patch.object(trainer.F, "cross_entropy", record("ce", trainer.F.cross_entropy)), \
                contextlib.redirect_stdout(sys.stderr):
            torch.manual_seed(0)
            policy, value, _ = trainer.train_model(
                data_path=str(tmp / "data"), input_model_path=str(tmp / "base.pth"),
                output_model_path=str(tmp / "out.pth"), anchor_model_path=str(tmp / "anchor.pth"),
                epochs=1, batch_size=4, lr=float(os.environ["TRAIN_LR"]), window_size=1, total_iterations=1)
        assert (tmp / "out.pth").exists()
    assert {k: len(v) for k, v in seen.items()} == {"mse": 2, "ce": 1, "total": 1, "norm": 1}, dict(seen)
    material, plies = seen["mse"]
    terms = {"policy": policy, "value": value, "material": material, "plies": plies, "reply": seen["ce"][0],
             "total": seen["total"][0], "grad_norm": seen["norm"][0]}
    weights = {k: float(os.environ[k]) for k in
               ("VALUE_LOSS_WEIGHT", "AUX_W_MAT", "AUX_W_PLIES", "AUX_W_REPLY", "KL_ANCHOR_BETA",
                "VALUE_TD_LAMBDA", "VALUE_TD_DRAW")}
    # What the KL anchor contributed: the total minus every other weighted term.
    terms["kl_weighted"] = terms["total"] - (
        policy + weights["VALUE_LOSS_WEIGHT"] * value + weights["AUX_W_MAT"] * material
        + weights["AUX_W_PLIES"] * plies + weights["AUX_W_REPLY"] * terms["reply"])
    return {"terms": terms, "weights": weights}
