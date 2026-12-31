"""Move to policy index."""


def move_to_index(uci):
    """Python port of move_to_index in cpp/src/mcts_engine.h (AlphaZero 73x64 = 4672)."""
    sf, sr = ord(uci[0]) - 97, ord(uci[1]) - 49
    dfile, drank = ord(uci[2]) - 97, ord(uci[3]) - 49
    src = sf + sr * 8
    df, dr = dfile - sf, drank - sr
    if len(uci) == 5 and uci[4] != 'q':
        piece = {'n': 0, 'b': 1, 'r': 2}[uci[4]]
        d = 0 if df < 0 else (1 if df == 0 else 2)
        return src * 73 + 64 + d * 3 + piece
    adf, adr = abs(df), abs(dr)
    if (adf == 1 and adr == 2) or (adf == 2 and adr == 1):
        kdir = {(1, 2): 0, (2, 1): 1, (2, -1): 2, (1, -2): 3,
                (-1, -2): 4, (-2, -1): 5, (-2, 1): 6, (-1, 2): 7}[(df, dr)]
        return src * 73 + 56 + kdir
    if df == 0:
        d, dist = (0 if dr > 0 else 4), adr - 1
    elif dr == 0:
        d, dist = (2 if df > 0 else 6), adf - 1
    else:
        dist = adf - 1
        d = 1 if (df > 0 and dr > 0) else 7 if (df < 0 and dr > 0) else 3 if (df > 0 and dr < 0) else 5
    return src * 73 + d * 7 + dist
