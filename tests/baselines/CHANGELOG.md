# Changes to the golden files

Every regeneration, newest last: which file, which change in behaviour, and why the new values are right.

## Phase 5

- **`mcts.json`: every position in the search gets its own history.** Leaves used to be encoded with the root's
  history planes. Only the root value of `game_8_ply92` moves, in the seventh digit, because an untrained network
  hardly reads the history. `board_planes.npz` and `mcts_deep.json` did not change: the encoder and the search itself
  are the same. `test_leaves_look_like_training_data` checks the planes of the leaves.
