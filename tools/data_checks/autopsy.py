#!/usr/bin/env python3
"""Check everything one training iteration produced, and report what is wrong with it. Reads only.

    python3 tools/data_checks/autopsy.py data/self_play/iter_118 --max-moves 250
    python3 tools/data_checks/autopsy.py RUN/data/self_play/iter_2 --max-moves 40 --ckpt candidate.pth --prev-ckpt initial.pth

Metrics and PGNs are found from the iteration directory (ROOT/data/self_play/iter_N) unless given.
Exit code: 0 without new failures, 1 with, 2 if there is nothing to check.

Self-play file format, as written by run_worker_batch() in chessai/selfplay/worker.py. One .npz is one
game; a row is one FULL-search ply. Fast plies (playout cap) are played but not stored, so rows can skip plies.

    states      float32 (N, 120, 8, 8)  position before the move, [plane, rank, file]
        14*k + 0..5 / 6..11   frame k: white / black P N B R Q K
        14*k + 12, 13         frame k: position seen 2+ / 3+ times
        112..115              castling rights: white K, white Q, black K, black Q
        116                   en passant square (set after any double push)
        117                   1 = black to move
        118, 119              half-move clock / 100, full-move number / 400 (both capped)
    policies    float32 (N, 4672)       search target: source square * 73 + move plane
    values      int8    (N,)            final result for the side to move: 0 win, 1 draw, 2 loss
    qvals       float32 (N,)            search root value for the side to move, [-1, 1]
    played      int64   (N,)            policy index of the move played
    material    float32 (N,)            aux: final material margin / 10, side to move, [-1, 1]
    plies_left  float32 (N,)            aux: plies played after this one / 100, [0, 1]
    reply       int64   (N,)            aux: policy index of the opponent's next move, -1 on the last ply

Older files have no `played`. Their plies_left counts rows and their reply comes from the next row, whichever ply that
is, so the trainer ignores both and computes labels from the rows (labels_from_rows).

History is appended after each push (audit 4.2), so at ply t frame 1 repeats frame 0, frame k is ply t-k+1,
and the starting position (ply 0) is never a history frame.
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")

import chess  # noqa: E402
import chess.pgn  # noqa: E402
import numpy as np  # noqa: E402

FORMAT = {   # name: (dtype, shape after N)
    "states": ("float32", (120, 8, 8)), "policies": ("float32", (4672,)), "values": ("int8", ()),
    "qvals": ("float32", ()), "material": ("float32", ()), "plies_left": ("float32", ()), "reply": ("int64", ()),
    "played": ("int64", ()),
}
CASTLING = [   # plane, king square, rook square, right
    (112, chess.E1, chess.H1, chess.BB_H1), (113, chess.E1, chess.A1, chess.BB_A1),
    (114, chess.E8, chess.H8, chess.BB_H8), (115, chess.E8, chess.A8, chess.BB_A8)]
SATURATED = 0.95    # |v| above this counts as saturated
SPIKE = 2.0         # a loss is a spike above this multiple of the median of the previous 10 iterations
CAP_SLACK = 20      # the last stored row can be a few plies before the end of the game


def decode_board(state):
    """Rebuild the position from its planes."""
    board = chess.Board(None)
    for plane, rank, file in np.argwhere(state[:12]):
        board.set_piece_at(chess.square(int(file), int(rank)), chess.Piece(int(plane) % 6 + 1, bool(plane < 6)))
    board.turn = not state[117, 0, 0]
    board.castling_rights = sum(right for plane, _, _, right in CASTLING if state[plane, 0, 0])
    ep = np.argwhere(state[116])
    board.ep_square = chess.square(int(ep[0][1]), int(ep[0][0])) if len(ep) else None
    return board


def check_game(path):
    """All checks on one file. Returns failures and known issues as {check: count}, plus game statistics."""
    from chessai.game.move_encoding import move_to_index
    from chessai.training.aux_labels import PLIES_SCALE, labels_from_game
    fails, known, stats = collections.Counter(), collections.Counter(), {}

    def check(name, ok):
        """ok: a bool, or one bool per row."""
        bad = int(np.size(ok) - np.count_nonzero(ok))
        if bad:
            fails[name] += bad

    def result():
        return {"file": os.path.basename(path), "fails": dict(fails), "known": dict(known), **stats}

    try:
        with np.load(path) as data:
            d = {k: data[k] for k in data.files}
    except Exception as e:
        fails[f"file is readable ({type(e).__name__})"] += 1
        return result()

    # ── Format ──
    if missing := [k for k in ("states", "policies", "values") if k not in d]:
        fails[f"required arrays present (missing {', '.join(missing)})"] += 1
        return result()
    n = len(d["states"])
    shapes_ok = n > 0
    for name, (dtype, shape) in FORMAT.items():
        if name in d and (d[name].dtype != dtype or d[name].shape != (n, *shape)):
            fails[f"shape and dtype of {name}"] += 1
            shapes_ok = False
    if n == 0:
        fails["file has rows"] += 1
    if not shapes_ok:
        return result()
    finite = all(np.isfinite(d[k]).all() for k in FORMAT if k in d)
    check("no NaN or inf", finite)
    if not finite:
        return result()
    s, p, v = d["states"], d["policies"], d["values"]

    # ── Policy, before legality ──
    check("policy is non-negative", (p >= 0).all(axis=1))
    check("policy sums to 1", np.abs(p.sum(axis=1) - 1) < 1e-3)

    # ── Planes ──
    frames = s[:, :112].reshape(n, 8, 14, 8, 8)
    pieces = frames[:, :, :12]
    check("piece, castling and turn planes are 0 or 1", np.isin(s[:, :118], (0, 1)).reshape(n, -1).all(axis=1))
    one_each = pieces.sum(axis=2).max(axis=(1, 2, 3)) <= 1
    check("at most one piece per square, in every frame", one_each)
    kings = (pieces[:, 0, 5].sum(axis=(1, 2)) == 1) & (pieces[:, 0, 11].sum(axis=(1, 2)) == 1)
    check("one king each", kings)
    flat = s[:, [112, 113, 114, 115, 117, 118, 119]].reshape(n, 7, 64)
    uniform = (flat == flat[:, :, :1]).all(axis=(1, 2))
    check("castling, turn and clock planes are uniform", uniform)
    if not (one_each.all() and kings.all() and uniform.all()):
        return result()     # positions cannot be decoded
    black = s[:, 117, 0, 0] == 1
    move_no = np.rint(s[:, 119, 0, 0] * 400).astype(int)
    ply = 2 * (move_no - 1) + black
    countable = move_no < 400       # the plane is capped there
    check("ply increases from row to row", (np.diff(ply) > 0)[countable[1:]])
    check("clock planes in range", (s[:, 118:] >= 0).all(axis=(1, 2, 3)) & (s[:, 118:] <= 1).all(axis=(1, 2, 3)))

    # ── Positions and legality ──
    boards = [decode_board(x) for x in s]
    for i, board in enumerate(boards):
        check("castling rights match king and rook placement", all(
            not s[i, plane, 0, 0] or (board.piece_at(k) == chess.Piece(chess.KING, k < 8)
                                     and board.piece_at(r) == chess.Piece(chess.ROOK, k < 8))
            for plane, k, r, _ in CASTLING))
        ep = np.argwhere(s[i, 116])
        check("en passant plane is one square on the right rank",
              len(ep) == 0 or (len(ep) == 1 and ep[0][0] == (2 if black[i] else 5)))
        legal = {move_to_index(m.uci()) for m in board.legal_moves}
        check("policy mass only on legal moves", set(np.flatnonzero(p[i]).tolist()) <= legal)

    # ── Values: one result per game, seen from the side to move ──
    check("values are 0, 1 or 2", np.isin(v, (0, 1, 2)))
    white = np.where(v == 1, 0, np.where((v == 0) != black, 1, -1))    # white's result per row
    check("values agree on one game result", len(set(white.tolist())) == 1)
    # The final position, if the last row is the last ply. Older files do not say so, nor which move was played: there
    # a last move that got all the visits is taken as played, and only a mate or a dead draw proves it was the last.
    last, new = boards[-1].copy(), "played" in d
    move = d["played"][-1] if new else p[-1].argmax()
    best = next((m for m in last.legal_moves if move_to_index(m.uci()) == int(move)), None)
    stats["mates"] = 0
    if best is not None and (d["plies_left"][-1] == 0 if new else p[-1].max() > 0.999):
        last.push(best)
        if last.is_checkmate():
            stats["mates"] = 1
            check("a side that mates is labelled as winning", v[-1] == 0)
        elif last.is_stalemate() or last.is_insufficient_material():
            check("a drawn final position is labelled as a draw", v[-1] == 1)
    if "qvals" in d:
        check("search values are within [-1, 1]", np.abs(d["qvals"]) <= 1 + 1e-5)
        stats["q"] = d["qvals"]

    # ── History frames: every frame that shows ply x must show the same position ──
    seen = {}
    if countable.all():
        filled = pieces.any(axis=(2, 3, 4))
        for i in range(n):
            for k in range(8):
                shown = ply[i] if k == 0 else ply[i] - k + 1
                expected = k == 0 or shown >= 1
                if filled[i, k] != expected:
                    fails["history has a frame for every earlier ply, and no others"] += 1
                elif expected and not np.array_equal(seen.setdefault(int(shown), pieces[i, k]), pieces[i, k]):
                    fails["history frames match the game's earlier positions"] += 1
        # A history frame must carry the repetition marks which that position has in its own row, if it has one.
        marks = frames[:, :, 12:].max(axis=(3, 4))
        own = {int(x): marks[i, 0] for i, x in enumerate(ply)}
        differ = np.array([any(not np.array_equal(own.get(int(ply[i]) - k + 1, marks[i, k]), marks[i, k])
                               for k in range(1, 8) if filled[i, k]) for i in range(n)])
        if marks[:, 1:].any():
            check("history repetition planes match the position's own", ~differ)
        elif "played" in d:
            check("history repetition planes are filled", ~differ)
        else:
            known["4.1"] = int(differ.sum())    # games saved before the C++ encoder never have the marks

    # ── Aux labels ──
    last_ply = int(ply[-1])
    if new:
        played, reply = d["played"], d["reply"]
        left = np.rint(d["plies_left"] * PLIES_SCALE).astype(int)
        last_ply += left[-1]
        check("aux plies_left counts plies", left == np.clip(last_ply - ply, 0, PLIES_SCALE))
        check("aux reply is -1 on the last ply, and only there", (reply == -1) == (ply == last_ply))
        check("aux reply is the move of the next row, if that is the next ply",
              (reply[:-1] == played[1:]) | (np.diff(ply) != 1))
        for i, board in enumerate(boards):
            move = next((m for m in board.legal_moves if move_to_index(m.uci()) == played[i]), None)
            check("the played move is legal", move is not None)
            if move and reply[i] >= 0:
                board = board.copy()
                board.push(move)
                check("aux reply is legal", reply[i] in {move_to_index(m.uci()) for m in board.legal_moves})
        if best is not None and left[-1] == 0:
            material, _, _ = labels_from_game(last, played, np.zeros(n, int), black)
            check("aux material is that of the final position", np.isclose(material, d["material"]))
    else:
        known["8.1 #10"] = int((np.diff(ply) != 1).sum())

    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(p > 0, p * np.log(p), 0).sum(axis=1)
    stats.update(rows=n, ply=ply, entropy=entropy, result=int(white[0]), last_ply=last_ply,
                 keys=[(b.board_fen(), b.turn, b.castling_rights, b.ep_square) for b in boards])
    return result()


def check_flip(path):
    """Mirror real rows through the trainer's own augmentation and compare with python-chess mirroring."""
    from unittest import mock
    import torch
    from chessai.training import trainer
    from chessai.game.move_encoding import move_to_index
    with np.load(path) as d:
        n = len(d["states"])
        states, policies = d["states"], d["policies"].astype(np.float16).astype(np.float32)
    with mock.patch.multiple(trainer, MAX_POSITIONS_PER_GAME=0, DRAW_MAX_POSITIONS=0):    # load every row
        data = trainer.ChessDataset(None, file_plan=[(path, n)], quiet=True)
    if len(data) != n:
        return "the trainer did not load every row"
    with mock.patch.object(torch, "rand", return_value=torch.zeros(1)):     # below 0.5: always flip
        rows = [data[i] for i in range(n)]
    for i, row in enumerate(rows):
        board = decode_board(states[i])
        want = states[i][:, :, ::-1].copy()
        want[[112, 113, 114, 115]] = want[[113, 112, 115, 114]]
        if not np.allclose(row["state"].numpy(), want, atol=1e-3):
            return f"row {i}: planes are not the mirrored position"
        policy = np.zeros(4672, np.float32)
        for move in board.legal_moves:
            mirror = chess.Move(move.from_square ^ 7, move.to_square ^ 7, move.promotion)
            policy[move_to_index(mirror.uci())] = policies[i][move_to_index(move.uci())]
        if not np.array_equal(row["policy"].numpy(), policy):
            return f"row {i}: policy is not on the mirrored moves"
    return None


def elo_estimate(wins, draws, losses, anchor):
    """Elo from the score, with a 95% normal interval on the score. None where it is unbounded."""
    n = wins + draws + losses
    score = (wins + draws / 2) / n
    se = math.sqrt((wins * (1 - score) ** 2 + draws * (.5 - score) ** 2 + losses * score ** 2) / n / n)
    def to_elo(x):
        return anchor + 400 * math.log10(x / (1 - x)) if 0 < x < 1 else None
    return to_elo(score), to_elo(score - 1.96 * se), to_elo(score + 1.96 * se)


class Report:
    def __init__(self):
        self.failures = 0

    def section(self, title):
        print(f"\n{title}\n{'-' * len(title)}")

    def line(self, status, text):
        self.failures += status == "FAIL"
        print(f"  {status:<5} {text}")

    def verdict(self, ok, text, detail=""):
        self.line("ok" if ok else "FAIL", text + (f": {detail}" if detail and not ok else ""))


def report_data(r, files, args):
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        games = list(pool.map(check_game, files, chunksize=4))
    r.section(f"Self-play data: {len(files)} games")
    fails = collections.defaultdict(list)
    for g in games:
        for name, count in g["fails"].items():
            fails[name].append((g["file"], count))
    for name, hits in sorted(fails.items()):
        r.line("FAIL", f"{name}: {sum(c for _, c in hits)} violations in {len(hits)} files, first {hits[0][0]}")
    clean = sum(not g["fails"] for g in games)
    r.line("ok" if clean else "note", f"{clean} of {len(games)} files pass every check: format, finite values, legal "
                                      "policies, results, planes, history, aux labels")
    r.line("info", f"{sum(g.get('mates', 0) for g in games)} games end in a stored mating move, which confirms "
                   "the sign of their result")
    try:
        errors = [e for f in files[:: max(1, len(files) // 5)][:5] if (e := check_flip(f))]
        r.verdict(not errors, "flip augmentation maps planes and policy to the mirrored position", errors and errors[0])
    except Exception as e:
        r.line("FAIL", f"flip augmentation could not be checked: {e!r}")

    games = [g for g in games if "rows" in g]
    if not games:
        return
    r.section("Game statistics")
    rows = sum(g["rows"] for g in games)
    last = np.array([g["last_ply"] + 1 for g in games])
    print(f"  Stored positions   {rows} ({rows / len(games):.1f} per game)")
    print(f"  Length in plies    median {np.median(last):.0f}, mean {last.mean():.0f}, max {last.max()} "
          "(older files, without `played`: up to the last stored row)")
    results = collections.Counter(g["result"] for g in games)
    print("  Results            " + ", ".join(f"{name} {results[k]} ({results[k] / len(games):.0%})" for k, name in
                                              ((1, "white wins"), (0, "draws"), (-1, "black wins"))))
    capped = sum(g["result"] == 0 and g["last_ply"] + 1 > args.max_moves - CAP_SLACK for g in games)
    print(f"  At the move cap    about {capped} ({capped / len(games):.0%}): drawn, last row within {CAP_SLACK} plies "
          f"of {args.max_moves}")
    keys = [k for g in games for k in g["keys"]]
    print(f"  Duplicates         {1 - len(set(keys)) / len(keys):.1%} of positions repeat another one")
    ply, entropy = (np.concatenate([g[k] for g in games]) for k in ("ply", "entropy"))
    print("  Policy entropy     by ply, in nats:")
    for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 10 ** 6)):
        pick = (ply >= lo) & (ply < hi)
        if pick.any():
            print(f"    {f'{lo}-{hi - 1}' if hi < 10 ** 6 else f'{lo}+':>8}  {entropy[pick].mean():.2f}  ({pick.sum()} positions)")
    q = [g["q"] for g in games if "q" in g]
    if q:
        q = np.concatenate(q)
        print(f"  Value saturation   {(np.abs(q) > SATURATED).mean():.1%} of stored search values have |v| > {SATURATED}")

    r.section("Known issues (documented in local/code_map.md, not counted as failures)")
    known = sum((collections.Counter(g["known"]) for g in games), collections.Counter())
    r.line("KNOWN", f"audit 4.1: {known['4.1']} positions ({known['4.1'] / rows:.1%}) have a repeated position in "
                    "their history, which search marks and the stored planes do not")
    r.line("KNOWN", f"audit 8.1 #10: {known['8.1 #10']} rows ({known['8.1 #10'] / rows:.1%}) have a 'reply' label "
                    "that is not the next ply; the trainer leaves those out")


def report_training(r, metrics, iteration, args):
    r.section("Training")
    entry = next((m for m in reversed(metrics) if m.get("iteration") == iteration), None)
    if entry is None:
        print(f"  not checked: no metrics for iteration {iteration}")
    else:
        earlier = [m for m in metrics if m.get("iteration", iteration) < iteration][-10:]
        for key in ("policy_loss", "value_loss", "val_policy_loss", "val_value_loss", "kl_anchor", "grad_norm"):
            value = entry.get(key)
            if value is None:
                r.line("note", f"{key} not recorded")
                continue
            history = [m[key] for m in earlier if m.get(key) is not None and math.isfinite(m[key])]
            spike = key != "kl_anchor" and len(history) >= 3 and value > SPIKE * np.median(history)
            r.verdict(math.isfinite(value) and not spike, f"{key} {value:.4f}",
                      "spike, " + f"{SPIKE:g}x the recent median {np.median(history):.4f}" if spike else "not finite")
        if "value_decisive_cand" in entry:
            print(f"  Candidate network: {entry['value_decisive_cand']}% of values have |v| >= 0.9 (recorded probe)")
    if args.ckpt and args.prev_ckpt:
        import torch
        from chessai.model.checkpoints import read_checkpoint
        new, old = (read_checkpoint(f)[0] for f in (args.ckpt, args.prev_ckpt))
        r.verdict(all(torch.isfinite(t).all() for t in new.values()), "checkpoint is finite")
        r.verdict(new.keys() == old.keys(), "checkpoint has the same tensors as the previous one")
        changed = sum(k in old and not torch.equal(t, old[k]) for k, t in new.items())
        r.verdict(changed > 0, f"checkpoint changed: {changed} of {len(new)} tensors differ from the previous one")
    else:
        print("  not checked: whether the checkpoint changed (needs --ckpt and --prev-ckpt)")


def report_eval(r, pgns, metrics, iteration):
    r.section("Evaluation")
    if not pgns:
        print("  not checked: no PGNs for this iteration")
    anchor = next((m.get("stockfish_elo") for m in reversed(metrics) if m.get("iteration") == iteration), None)
    for path in pgns:
        w = d = l = unfinished = 0
        with open(path) as f:
            while (h := chess.pgn.read_headers(f)) is not None:
                result, model_white = h["Result"], h["White"] == "Model"
                if result == "1/2-1/2":
                    d += 1
                elif result in ("1-0", "0-1"):
                    won = (result == "1-0") == model_white
                    w, l = w + won, l + (not won)
                else:
                    unfinished += 1
        name = os.path.basename(path)
        r.verdict(w + d + l + unfinished > 0, f"{name}: contains games")
        r.verdict(not unfinished, f"{name}: no unfinished games", f"{unfinished} have result *")
        if w + d + l:
            elo, lo, hi = elo_estimate(w, d, l, anchor or 0)
            text = f"  {name}: W {w} / D {d} / L {l}"
            if elo is None:
                print(f"{text}; Elo is unbounded after a sweep")
            else:
                low, high = (f"{x:.0f}" if x is not None else "unbounded" for x in (lo, hi))
                print(f"{text}; {'Elo' if anchor else 'Elo difference'} {elo:.0f} (95% CI {low} to {high})"
                      + (f" against Stockfish {anchor}" if anchor else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("iter_dir")
    parser.add_argument("--max-moves", type=int, default=250, help="the run's MAX_MOVES_PER_GAME (default 250)")
    parser.add_argument("--metrics", help="metrics.json")
    parser.add_argument("--pgn", nargs="*", help="evaluation PGNs")
    parser.add_argument("--ckpt", help="checkpoint this iteration trained")
    parser.add_argument("--prev-ckpt", help="checkpoint it started from")
    args = parser.parse_args()

    iter_dir = os.path.abspath(args.iter_dir)
    match = re.fullmatch(r"iter_(\d+)", os.path.basename(iter_dir))
    if not match:
        parser.error("the directory must be named iter_N")
    iteration = int(match.group(1))
    results = os.path.join(os.path.dirname(iter_dir), "../../results")
    metrics_path = args.metrics or os.path.join(results, "metrics.json")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else []
    pgns = args.pgn if args.pgn is not None else sorted(
        glob.glob(os.path.join(results, f"pgn/iter_{iteration}_*.pgn")))
    files = sorted(glob.glob(os.path.join(iter_dir, "*.npz")))
    if not files:
        print(f"No .npz files in {iter_dir}", file=sys.stderr)
        return 2

    print(f"Autopsy of {iter_dir}")
    r = Report()
    report_data(r, files, args)
    report_training(r, metrics, iteration, args)
    report_eval(r, pgns, metrics, iteration)
    print(f"\nResult: {f'{r.failures} new failures' if r.failures else 'no new failures'}")
    return int(r.failures > 0)


if __name__ == "__main__":
    sys.exit(main())
