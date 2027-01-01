"""One self-play worker process: plays games against itself and saves each as an .npz."""
import collections
import gc
import os
import time

import numpy as np

from chessai.config import (
    DECIDED_PATIENCE, DECIDED_VALUE_THRESHOLD, FAST_SIMULATIONS, FULL_SEARCH_PROB, MAX_MOVES_PER_GAME,
    MAX_WORKER_LEAD, NOPROGRESS_MIN_MOVES, NOPROGRESS_PATIENCE, NOPROGRESS_VALUE_BAND, OPENING_BOOK_PROB,
    REDUCED_SIMULATIONS, RESERVED_CORES, SEED_BASE, SELFPLAY_TEMPERATURE, SIMULATIONS, TEMP_MOVES,
    USE_OPENING_BOOK, WORKER_BATCH_SIZE)
from chessai.game.chess_env import ChessGame
from chessai.game.openings import OPENING_BOOK
from chessai.inference.inference_server import InferenceServerError
from chessai.search.mcts_worker_cpp import MCTSWorker
from chessai.training.aux_labels import derive_aux_labels
from chessai.utils.paths import DATA_DIR
from chessai.utils.process import setup_child_logging


def run_worker_batch(worker_id, input_queue, output_queue, game_limit, iteration, games_counter=None,
                     shm_inp=None, shm_pol=None, shm_val=None):
    # Generate unique seed for this worker (same for python and C++ RNG).
    # SEED_BASE makes runs reproducible for A/B correctness tests; default = wall clock.
    mcts_seed = (int(time.time()) if SEED_BASE is None else SEED_BASE) + worker_id
    np.random.seed(mcts_seed)  # Use same seed for numpy RNG
    
    if hasattr(os, 'sched_setaffinity'):
        try:
            total = len(os.sched_getaffinity(0)) or os.cpu_count() or 32
            # Reserve the top RESERVED_CORES for the OS + the GPU-feeding inference server, so
            # workers never contend with the server (a starved server can fall behind, trip its
            # deadlock timeout, self-kill, and then every worker hangs). Workers fill cores
            # [0 .. total-reserve-1]; e.g. 32 vCPU, reserve=2 → workers on 0-29, server/OS on 30-31.
            worker_cores = max(1, total - RESERVED_CORES)
            os.sched_setaffinity(0, {worker_id % worker_cores})
        except Exception:
            pass  # CPU affinity is optional; ignore if not supported

    setup_child_logging()
    
    iter_dir = os.path.join(DATA_DIR, f"iter_{iteration}")
    os.makedirs(iter_dir, exist_ok=True)
    
    # PASS SEED TO MCTSWorker for C++ RNG seeding
    worker = MCTSWorker(worker_id, input_queue, output_queue,
                        simulations=SIMULATIONS,
                        batch_size=WORKER_BATCH_SIZE,
                        seed=mcts_seed,
                        shm_inp=shm_inp, shm_pol=shm_pol, shm_val=shm_val)
    
    for i in range(game_limit):
        # Pacing: don't start game i until no worker is more than MAX_WORKER_LEAD behind.
        if games_counter is not None and i > 0:
            wait_start = time.time()
            pacing_logged = False
            while True:
                min_done = min(games_counter)
                if games_counter[worker_id] <= min_done + MAX_WORKER_LEAD:
                    break
                if not pacing_logged:
                    print(f" [Worker {worker_id}] ⏸ Pacing: waiting for slowest worker ({min_done} games done)")
                    pacing_logged = True
                if time.time() - wait_start > 7200:
                    print(f" [Worker {worker_id}] ⚠️ Pacing timeout (2h) — proceeding")
                    break
                time.sleep(0.5)

        print(f" [Worker {worker_id}] Starting Game {i+1}...")

        game_start = time.time()
        game = ChessGame()
        game_data = []
        forced_draw = False
        # Per-game position history: chess.Board copies, most recent first.
        # Populated before each search so the NN sees the last 7 board states.
        position_history = collections.deque(maxlen=7)

        # Reset MCTS tree cache at game start so we never carry state across games.
        worker.reset_cache()
        # Restore full simulations (a previous game may have reduced them once decided).
        worker.mcts_engine.simulations = SIMULATIONS
        decided_streak = 0
        noprogress_streak = 0
        reduced_mode = False
        game_aborted = False

        try:
            # Forced opening book: seed a fraction (OPENING_BOOK_PROB) of games with an opening picked
            # by global game id. Book plies ARE recorded (see below).
            if USE_OPENING_BOOK and OPENING_BOOK and np.random.random() < OPENING_BOOK_PROB:
                opening = OPENING_BOOK[(worker_id * game_limit + i) % len(OPENING_BOOK)]
                for u in opening.split():
                    if game.is_over:
                        break
                    # SEARCH this book position (full SIMULATIONS, set above) to RECORD a
                    # policy+value target, then PLAY the forced book move u (not the search pick) so the
                    # opening stays diverse. Mirrors the main loop's record (state/policy/turn). Book
                    # plies used to be pushed UNRECORDED → book games were missing their opening from the
                    # npz; now the WHOLE game is saved. use_dirichlet=False → a clean target (the book
                    # already supplies the exploration; play is forced, so no root noise is needed).
                    history_snapshot = list(position_history)
                    _, mcts_policy = worker.search(game, temperature=0.0,
                                                   history=history_snapshot, use_dirichlet=False)
                    current_turn = game.turn_player
                    state_tensor = game.to_tensor(history_snapshot)
                    if not game.push(u):
                        print(f" [Worker {worker_id}] ⚠️ book move {u} rejected ({opening}) — ending opening")
                        break
                    worker.advance_root(u)
                    position_history.appendleft(game.board.copy())
                    game_data.append({
                        "state": state_tensor,
                        "policy": mcts_policy,
                        "turn": current_turn,
                        "q": worker.last_search_value,   # STM-relative backed-up MCTS Q, for TD target
                    })

            while not game.is_over:
                if len(game.moves) >= MAX_MOVES_PER_GAME:
                    forced_draw = True
                    break

                move_start = time.time()
                move_count = len(game.moves)

                if move_count < TEMP_MOVES:
                    current_temp = SELFPLAY_TEMPERATURE
                else:
                    current_temp = 0.0

                # Playout-cap randomization: FULL search (recorded) with prob FULL_SEARCH_PROB,
                # else FAST search (played but not recorded, Dirichlet off). Off → record every move.
                if FULL_SEARCH_PROB > 0.0:
                    is_full = (np.random.random() < FULL_SEARCH_PROB)
                    base_sims = REDUCED_SIMULATIONS if reduced_mode else SIMULATIONS
                    # Once the decided/no-progress cut fires, base_sims drops to REDUCED_SIMULATIONS.
                    # Clamp the fast count to it too — otherwise the 75% fast moves keep running at
                    # FAST_SIMULATIONS (200 > 100), defeating the cut (and costing more than the
                    # recorded full moves). min() leaves normal mode unchanged (fast stays 200).
                    fast_sims = min(FAST_SIMULATIONS, base_sims)
                    worker.mcts_engine.simulations = base_sims if is_full else fast_sims
                else:
                    is_full = True

                # History snapshot for this search. NOTE the actual convention (the comment here used
                # to claim the opposite): position_history is appended AFTER game.push() below, so
                # from move 2 on history_snapshot[0] IS the current board — to_tensor's Frame 1
                # duplicates Frame 0 and every deeper frame is shifted a ply. That costs one frame of
                # history depth, but it defines the distribution the net has been trained on for 100+
                # iterations, so the EVAL workers were changed to match this (not the reverse).
                # Changing it here would shift the training distribution and needs a full window to
                # wash through — do it only at a deliberate reset.
                history_snapshot = list(position_history)
                best_move, mcts_policy = worker.search(
                    game, temperature=current_temp, history=history_snapshot,
                    use_dirichlet=is_full
                )

                # KataGo-style decided-game detection: if the position has been lopsided for
                # DECIDED_PATIENCE consecutive moves, cap sims for the rest of the game (still
                # played to completion — no resignation, so labels stay honest).
                if not reduced_mode:
                    if abs(worker.last_root_value) >= DECIDED_VALUE_THRESHOLD:
                        decided_streak += 1
                    else:
                        decided_streak = 0
                    if decided_streak >= DECIDED_PATIENCE:
                        worker.mcts_engine.simulations = REDUCED_SIMULATIONS
                        reduced_mode = True
                        print(f" [Worker {worker_id}] Game {i+1} move {move_count}: decided "
                              f"(|v|={abs(worker.last_root_value):.2f}) — sims "
                              f"{SIMULATIONS}→{REDUCED_SIMULATIONS} to completion")

                    # No-progress (dead-draw) cut: the decided cut above only catches WON games
                    # (|v|>=threshold). A long game whose value sits NEAR ZERO is a shuffling draw
                    # heading to MAX_MOVES that no value threshold can catch — once it's gone
                    # NOPROGRESS_MIN_MOVES and stayed within ±NOPROGRESS_VALUE_BAND for
                    # NOPROGRESS_PATIENCE consecutive moves, cap sims for the rest. Still played to
                    # completion (honest labels), MAX_MOVES unchanged. (Mutually exclusive with the
                    # decided cut: |v| can't be both >=0.9 and <0.2 in the same move.)
                    if abs(worker.last_root_value) < NOPROGRESS_VALUE_BAND:
                        noprogress_streak += 1
                    else:
                        noprogress_streak = 0
                    if (not reduced_mode and move_count >= NOPROGRESS_MIN_MOVES
                            and noprogress_streak >= NOPROGRESS_PATIENCE):
                        worker.mcts_engine.simulations = REDUCED_SIMULATIONS
                        reduced_mode = True
                        print(f" [Worker {worker_id}] Game {i+1} move {move_count}: no-progress draw "
                              f"(|v|<{NOPROGRESS_VALUE_BAND} for {NOPROGRESS_PATIENCE} moves) — sims "
                              f"{SIMULATIONS}→{REDUCED_SIMULATIONS} to completion")

                # Capture state and turn BEFORE push — MCTS searched this position.
                # Storing post-push state would mismatch the policy targets.
                current_turn = game.turn_player
                state_tensor = game.to_tensor(history_snapshot)

                # Advance tree cache to the played move before the next search.
                # This retains the explored subtree, saving redundant simulations.
                worker.advance_root(best_move)

                # Try to apply the move
                move_applied = game.push(best_move)
                if not move_applied:
                    print(f" [Worker {worker_id}] ❌ Illegal move from MCTS: {best_move}")
                    print(f" [Worker {worker_id}]   Legal moves: {game.legal_moves()}")
                    worker.reset_cache()
                    game_aborted = True
                    break

                # Update history with the committed board for the next move's search
                position_history.appendleft(game.board.copy())

                if is_full:   # playout-cap: only full-search positions enter the training data
                    game_data.append({
                        "state": state_tensor,
                        "policy": mcts_policy,
                        "turn": current_turn,
                        "q": worker.last_search_value,   # STM-relative backed-up MCTS Q, for TD target
                    })


                dur = time.time() - move_start
                # Use the engine's CURRENT sim count, not the module constant — KataGo
                # decided-game reduction may have lowered it, so SIMULATIONS would over-report.
                cur_sims = worker.mcts_engine.simulations
                nps = cur_sims / dur if dur > 0 else 0
                print(f" [Worker {worker_id}] Move {move_count+1}: {best_move} "
                      f"({dur:.2f}s | {nps:.0f} sim/s | {cur_sims} sims | v={worker.last_root_value:+.2f})")
        except InferenceServerError as e:
            print(f" [Worker {worker_id}] ❌ stopping during game {i+1}: {e}")
            raise    # no further game can be played, so run_self_play_phase stops the run
        except Exception as e:
            print(f" [Worker {worker_id}] ❌ ERROR during game {i+1}: {e}")
            import traceback
            traceback.print_exc()
            if games_counter is not None:
                games_counter[worker_id] += 1
            continue

        if game_aborted or not game_data:
            print(f" [Worker {worker_id}] Game {i+1} aborted or empty — skipping save")
            gc.collect()
            if games_counter is not None:
                games_counter[worker_id] += 1
            continue

        if forced_draw:
            print(f" [Worker {worker_id}] Game {i+1} ended in FORCED DRAW (Max moves {MAX_MOVES_PER_GAME})")
            result = "1/2-1/2"
        else:
            result = game.result

        # WDL class indices: 0=win, 1=draw, 2=loss (from perspective of player to move)
        values = []
        if result == "1/2-1/2":
            values = [1] * len(game_data)
        else:
            winner_turn = 1.0 if result == "1-0" else 0.0
            for g in game_data:
                values.append(0 if g['turn'] == winner_turn else 2)

        timestamp = int(time.time())
        filename = f"{iter_dir}/w{worker_id}_g{i}_{timestamp}.npz"
        
        states_arr   = np.array([g["state"] for g in game_data])
        policies_arr = np.array([g["policy"] for g in game_data])
        values_arr   = np.array(values, dtype=np.int8)
        # Backed-up MCTS Q per position (STM-relative, [-1,1]) — the TD (z+Q) value target.
        qvals_arr    = np.array([g.get("q", 0.0) for g in game_data], dtype=np.float32)
        # Bake auxiliary trunk-regularizer labels so the trainer reads them directly. See local/plans/auxiliary-targets.md.
        material, plies_left, reply = derive_aux_labels(states_arr, policies_arr)
        np.savez_compressed(filename,
                          states=states_arr,
                          policies=policies_arr,
                          values=values_arr,
                          qvals=qvals_arr,
                          material=material,
                          plies_left=plies_left,
                          reply=reply)

        # eff = the fraction of MCTS selections that reached a DISTINCT leaf. Virtual loss exists to
        # keep this at ~100%; the pre-iter-109 inverted sign ran it at ~26%, so `SIMULATIONS` bought
        # only about a quarter of the search it claimed. It must stay near 100% — if it sags, the
        # search is self-colliding again and every sim count in the config is a lie.
        _lt = worker.mcts_engine.leaves_total
        _eff = (worker.mcts_engine.leaves_unique / _lt * 100.0) if _lt else 100.0
        print(f" [Worker {worker_id}] Finished Game {i+1} in {time.time()-game_start:.1f}s | "
              f"Total Moves {len(game.moves)} | Result {result} | eff-sims {_eff:.0f}%")

        gc.collect()
        if games_counter is not None:
            games_counter[worker_id] += 1
