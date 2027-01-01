"""Build a unified, validated opening suite (UCI move-lines) for BOTH the arena gate and the 5%
self-play seed. A2 = a broad community book of real-game openings; a curated list guarantees the
major families. Both are Stockfish-filtered to a playable "slight-edge" band, deduped by resulting
FEN, and family-balanced. Output: assets/openings_suite.txt.

Run from repo root:  python3 tools/openings/build_opening_suite.py
Every emitted line is GUARANTEED legal + replayable + non-terminal (validation gate), so the committed
suite is clean.
"""
import os, io, collections, urllib.request, zipfile
import chess, chess.engine, chess.pgn

from chessai.config import STOCKFISH_PATH
from chessai.evaluation.match import open_stockfish

ROOT      = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT       = f"{ROOT}/assets/openings_suite.txt"

TARGET_PLY   = 8          # opening depth in plies (4 moves/side) — matches the old book's depth range
BAND_CP      = 70         # keep |white-POV eval| <= 0.70 pawns (drop already-won/lost openings)
SF_NODES     = 50000      # SF budget per opening (fast, ample for opening eval)
TARGET_SIZE  = 200        # cap on the final suite
A2_URL       = "https://github.com/official-stockfish/books/raw/master/8moves_v3.pgn.zip"

# Major opening families for the breadth check (coarse: first 1-2 plies → family tag).
def family_tag(ucis):
    """Coarse opening-family signature from the first plies (for gap-fill / breadth coverage)."""
    b = chess.Board(); sig = []
    for u in ucis[:4]:
        try:
            b.push_uci(u)
        except Exception:
            break
        sig.append(u)
    return " ".join(sig[:3])   # first 3 plies = structure signature


def fetch_a2():
    """Broad community book (8moves_v3), truncated to TARGET_PLY. Returns set of opening tuples.
    On any failure returns empty set — the curated backstop still carries breadth."""
    try:
        print(f"[A2] fetching {A2_URL} ...")
        data = urllib.request.urlopen(A2_URL, timeout=30).read()
        zf = zipfile.ZipFile(io.BytesIO(data))
        pgn_name = next(n for n in zf.namelist() if n.endswith(".pgn"))
        text = zf.read(pgn_name).decode("utf-8", "replace")
        openings = set()
        pgn = io.StringIO(text)
        while True:
            game = chess.pgn.read_game(pgn)
            if game is None:
                break
            b = game.board(); ucis = []
            for mv in game.mainline_moves():
                ucis.append(b.uci(mv)); b.push(mv)
                if len(ucis) == TARGET_PLY:
                    break
            if len(ucis) == TARGET_PLY:
                openings.add(tuple(ucis))
        print(f"[A2] unique {TARGET_PLY}-ply community openings: {len(openings)}")
        return openings
    except Exception as e:
        print(f"[A2] fetch/parse failed ({e}) — using curated backstop only.")
        return set()


# Curated broad-family backstop (guarantees breadth even if A2 fetch fails). UCI, >= TARGET_PLY plies.
CURATED = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6",   # Ruy Lopez
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6",   # Italian
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",   # Sicilian Open
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g7g6",   # Sicilian Accelerated Dragon
    "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7",   # Sicilian Closed
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7",   # French Classical
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6",   # French Advance
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5",   # Caro-Kann Classical
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6",   # Caro-Kann Advance
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6",   # Scandinavian
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 f2f4 f8g7",   # Pirc Austrian
    "e2e4 g7g6 d2d4 f8g7 b1c3 d7d6 f2f4 g8f6",   # Modern
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6",   # Scotch
    "e2e4 e7e5 f2f4 e5f4 g1f3 g7g5 h2h4 g5g4",   # King's Gambit
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4",   # Petrov
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7",   # QGD
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4",   # Slav
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6",   # QGA
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",   # King's Indian
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8",   # Nimzo-Indian
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7",   # Queen's Indian
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5",   # Grünfeld
    "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 f8e7",   # Catalan
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6 g1f3 f8e7",   # Dutch
    "d2d4 d7d5 c1f4 g8f6 e2e3 e7e6 g1f3 f8d6",   # London
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5",   # English Reversed Sicilian
    "c2c4 g8f6 b1c3 e7e6 g1f3 d7d5 d2d4 f8e7",   # English → QGD
    "g1f3 d7d5 c2c4 e7e6 g2g3 g8f6 f1g2 f8e7",   # Réti
    "g1f3 g8f6 c2c4 g7g6 b1c3 f8g7 d2d4 e8g8",   # KID via Nf3
    "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1b5 f8b4",   # Four Knights
]


def main():
    eng = open_stockfish(STOCKFISH_PATH)
    a2 = fetch_a2()
    curated = set()
    for line in CURATED:
        t = tuple(line.split()[:TARGET_PLY])
        if len(t) == TARGET_PLY:
            curated.add(t)

    print(f"\npool: A2={len(a2)} curated={len(curated)}")

    def validate_and_eval(ucis):
        """Replay legally → no tempo-waste round-trip → non-terminal → SF white-POV eval in band.
        Returns (final_fen, cp) or None. Tempo-waste = a NON-capture move later exactly reversed
        (g1f3…f3g1, the τ=1 junk); capture-then-retreat is allowed (it gained material)."""
        b = chess.Board(); hist = []
        for u in ucis:
            try:
                mv = chess.Move.from_uci(u)
            except Exception:
                return None
            if mv not in b.legal_moves:
                return None
            cap = b.is_capture(mv); f, t = u[:2], u[2:4]
            if any(f == pt and t == pf and not pcap for (pf, pt, pcap) in hist):
                return None                      # non-capture round-trip → tempo-waste junk
            hist.append((f, t, cap)); b.push(mv)
        if b.is_game_over():
            return None
        info = eng.analyse(b, chess.engine.Limit(nodes=SF_NODES))
        cp = info["score"].white().score(mate_score=100000)
        if cp is None or abs(cp) > BAND_CP:
            return None
        return (b.fen(), cp)

    # Build suite (family-balanced, shuffled — NOT alphabetical, which biases to a/b-file moves):
    #   Phase 1: curated — guarantee the major-family floor.
    #   Phase 2: A2 community — fill the remaining slots, absent signatures first (breadth).
    import random as _random
    rng = _random.Random(42)
    a2_list = list(a2); rng.shuffle(a2_list)

    suite, seen_fen, fam_count = [], set(), collections.Counter()
    def consider(ucis, source, cap_per_family):
        if len(suite) >= TARGET_SIZE:
            return False
        fam = family_tag(list(ucis))
        if fam_count[fam] >= cap_per_family:
            return False
        res = validate_and_eval(ucis)
        if res is None:
            return False
        fen, cp = res
        if fen in seen_fen:
            return False
        seen_fen.add(fen); fam_count[fam] += 1
        suite.append((" ".join(ucis), source, fam, cp))
        return True

    n_cu = sum(consider(u, "curated", cap_per_family=2) for u in sorted(curated))  # family floor
    # A2: absent families first (False < True) → fills breadth gaps.
    a2_sorted = sorted(a2_list, key=lambda u: family_tag(list(u)) in fam_count)
    n_a2 = sum(consider(u, "A2", cap_per_family=2) for u in a2_sorted)          # breadth to TARGET_SIZE
    eng.quit()

    print(f"\nkept: A2={n_a2} curated={n_cu}  total={len(suite)}")
    print(f"distinct family signatures: {len(fam_count)}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("# Unified opening suite (UCI move-lines) — arena gate + 5% self-play seed.\n")
        f.write(f"# Generated by tools/openings/build_opening_suite.py | {TARGET_PLY} plies | "
                f"|eval|<={BAND_CP}cp | {len(suite)} lines | families={len(fam_count)}\n")
        for line, source, fam, cp in suite:
            f.write(line + "\n")
    print(f"\nwrote {len(suite)} openings → {OUT}")
    if len(suite) < TARGET_SIZE // 2:
        print(f"⚠️ only {len(suite)} lines (< {TARGET_SIZE//2}); gate CI will be wider than target.")


if __name__ == "__main__":
    main()
