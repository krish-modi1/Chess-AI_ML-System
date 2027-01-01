# Changes to the golden files

Every regeneration, newest last: which file, which change in behaviour, and why the new values are right.

## Phase 5

- **`mcts.json`: every position in the search gets its own history.** Leaves used to be encoded with the root's
  history planes. Only the root value of `game_8_ply92` moves, in the seventh digit, because an untrained network
  hardly reads the history. `board_planes.npz` and `mcts_deep.json` did not change: the encoder and the search itself
  are the same. `test_leaves_look_like_training_data` checks the planes of the leaves.
- **`board_planes.npz`: one encoder.** The Python encoder is gone, so the file holds one set of planes per position
  (`<case>` instead of `py/<case>` and `cpp/<case>`). The remaining planes are the old `cpp/` ones, bit for bit. The
  Python ones differed in rounding, and in games with repetitions: they never marked them in the history frames.
  `test_planes_match_python_chess` checks the planes of every case against python-chess.
- **`training_step.json`: labels from the real game.** The four synthetic rows are now labelled by `labels_from_game`,
  so `reply` is the move the opponent played instead of the most visited one. That changes `reply`, `total` and
  `grad_norm`; the other terms are the same. `test_labels_follow_the_moves_of_the_game` checks the labels.
