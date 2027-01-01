# Baselines

Recorded outputs of the code as it was before the refactor. `tests/test_baselines.py` recomputes each one and
compares it, so a refactor step that changes behaviour fails.

**Golden files are regenerated deliberately, never as part of a refactor step.** If a test fails during a
refactor, the refactor is wrong. Regenerate only when behaviour is meant to change (a bug fix, a new loss weight),
together with that change, and log it in `CHANGELOG.md`.

| File in `golden/` | Contents | Comparison |
|---|---|---|
| `board_planes.npz` | 120 input planes for the 50 positions in `cases.json`, from the Python and the C++ encoder | exact |
| `move_indices.json` | Policy index of every legal move in those positions (1,155 moves), checked both ways against C++ | exact |
| `network.npz` | All five heads of `ChessCNN`, seed 0, on six positions | 1e-6 |
| `mcts.json` | Visits, played move and root value: seeded network, 64 simulations, no noise | exact |
| `mcts_deep.json` | The same with a fixed hash in place of the network: 1,200 simulations, four moves with tree reuse | exact |
| `training_step.json` | Loss terms and gradient norm of one real `train_model()` step, with the weights in `base.env` | 1e-5 |
| `checkpoint.json` | Key, shape, type and hash of every tensor in the champion after a strict load | exact |
| `environment.json` | Commit, library versions and CPU each file was recorded with | not compared |

`mcts_deep.json` exists because an untrained network searches almost uniformly: a 1% change to the exploration
constant passes `mcts.json` and fails `mcts_deep.json`.

`cases.json` holds the positions: hand-picked FENs, short opening lines, and prefixes of games from a committed
evaluation PGN. Cases with moves carry history the way self-play builds it.

## Regenerating

```
python3 tests/baselines/generate.py training_step --force     # one file
python3 tests/baselines/generate.py --force                   # all of them
```

Without `--force` it refuses to overwrite. `kl_weighted` in `training_step.json` is the total loss minus every other
weighted term, because the trainer does not expose it.

## When a failure is not the code

- **Another machine.** The network, search and training files depend on the CPU's instruction set (the C++ is built
  with `-march=native`, and CPU autocast uses bfloat16). On a new machine, check out the commit in
  `environment.json`, regenerate there, and compare the refactor against that. The board and move files are portable.
- **Changed hyperparameters.** `training_step.json` records the loss weights and says so if they moved.
- **A new champion.** The checkpoint test skips when `best_model.pth` is not the recorded file.
- **A stale C++ build.** The pytest header warns if the engine is older than its source.
