# Elo of /home/krish/Chess-AI_ML-System/models/best_model.pth

**Elo 2731, 95% interval 2707 to 2755**

600 games against Stockfish 16 at 60 s + 0.6 s, rated by BayesElo with every level fixed at its UCI_Elo. The interval covers the luck in the games, not errors in Stockfish's own scale.

| Level | Games | W-D-L | Score | Elo from this level alone | Move-limit draws | Time losses | Network s/move | Stockfish s/move | Processor time |
|---|---|---|---|---|---|---|---|---|---|
| 2500 | 200 | 119-53-28 | 72.8% | 2671 (2629 to 2718) | 0 | 0 | 4.32 | 1.61 | 101% |
| 2700 | 200 | 55-98-47 | 52.0% | 2714 (2680 to 2749) | 0 | 0 | 4.38 | 1.49 | 100% |
| 2900 | 200 | 13-107-80 | 33.2% | 2779 (2746 to 2810) | 0 | 0 | 4.55 | 1.58 | 98% |

## Warnings

None.

## Browser app

The rule is not decided yet.

## Setup

- Model sha256: 8193f5e6bc6cf93454ddf28a8c79db9a5de9973477d85ed789aecb6a4e960f39
- Commit: b37223a2359995a933f75287609b2c44077d91e4
- Network: 800 simulations per move. Stockfish: 1 thread, 64 MB hash
- Move limit: 800 plies, then the game is a draw
- Machine reports (start, end): 20261231T223812_Krish, 20270101T091956_Krish
- Pilot levels: 2250, 2550, 2700, 2700. Its games are not in the result
