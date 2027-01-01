"""The evaluation stage: probes, the promotion gate, and the metrics record."""
import json
import os
import sys
import time

from chessai.config import (
    EVAL_MAX_MOVES_PER_GAME, EVAL_SIMULATIONS, EVAL_WORKERS, GAMES_PER_EVAL_WORKER, NO_PROMOTE, PROBE_ON_ITER,
    PROMOTION_WIN_RATE, STOCKFISH_ELO, STOCKFISH_EVERY_ITER, STOCKFISH_GAMES, STOCKFISH_GATE)
from chessai.evaluation.arena import run_arena_eval_gpu
from chessai.evaluation.match import Stockfish
from chessai.evaluation.stockfish_match import run_stockfish_eval_gpu
from chessai.utils.paths import BEST_MODEL, CANDIDATE_MODEL, CHAMP_SF_CACHE, DATA_DIR, MODEL_DIR, PGN_DIR, ROOT
from chessai.utils.process import cleanup_memory

MIN_GAMES_PERCENT = 95    # a match with fewer finished games decides nothing


def run_probes(iteration):
    """Offline diagnostics (read-only) run before the arena: value-head calibration vs the champion
    anchor (probe_all) and policy-target sharpness (search_probe). Subprocess the standalone scripts
    so their full output lands in training_log.txt, then parse the headline markers for metrics.json
    (a per-iteration trend). NEVER raises — diagnostics must not break the iteration. CPU-only, so it
    won't contend with the arena's GPU servers. See local/plans/baked-in-probes.md."""
    import subprocess, re
    if not PROBE_ON_ITER:
        return None
    markers = {}
    print(f"\n=== ITERATION {iteration}: PROBES (offline diagnostics) ===")

    # probe_all: champion (best_model) anchor vs candidate (+ swa) on the window. value_acc_gap =
    # cand − champ is the drift-controlled value-head marker.
    try:
        cmd = [sys.executable, "-m", "chessai.evaluation.probe_all",
               f"champ={BEST_MODEL}", f"cand={CANDIDATE_MODEL}", f"swa={MODEL_DIR}/swa_model.pth",
               "--data", DATA_DIR, "--games-per-iter", "60"]
        out = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900).stdout
        print(out)
        accs = dict(re.findall(r"^\s*(\w+)\s+mean\|v\|=.*?acc=\s*(\d+)%", out, re.M))
        if "cand" in accs and "champ" in accs:
            markers["value_acc_cand"] = int(accs["cand"])
            markers["value_acc_champ"] = int(accs["champ"])
            markers["value_acc_gap"] = int(accs["cand"]) - int(accs["champ"])
        # Value-head sharpness (mean|v|) and decisiveness (|v|>=0.9 share) per model — the headline
        # value-head trend for the cand-vs-champ comparison chart.
        meanv = dict(re.findall(r"^\s*(\w+)\s+mean\|v\|=([\d.]+)", out, re.M))
        dec   = dict(re.findall(r"^\s*(\w+)\s+mean\|v\|=.*?\|v\|>=0\.9:\s*(\d+)%", out, re.M))
        for who in ("cand", "champ"):
            if who in meanv: markers[f"value_meanv_{who}"] = float(meanv[who])
            if who in dec:   markers[f"value_decisive_{who}"] = int(dec[who])
        # champ‖cand policy divergence — THE leading promotion indicator (a candidate must diverge
        # from the champion to win the arena; a near-mirror sits at 50%). Was stdout-only; log it so
        # the promotion↔divergence relationship shows up in the metrics.json trend.
        cc = re.search(r"champ\s+vs\s+cand\s*:\s*top1-agree=\s*([\d.]+)%\s+KL=([\d.]+)", out)
        if cc:
            markers["champ_cand_top1"] = float(cc.group(1))
            markers["champ_cand_kl"] = float(cc.group(2))
    except Exception as e:
        print(f"  [probe] probe_all failed: {e}")

    # search_probe: candidate vs the stored MCTS targets on THIS iter's data (meaningful from iter-10).
    try:
        cmd = [sys.executable, "-m", "chessai.evaluation.search_probe",
               "--model", CANDIDATE_MODEL, "--data", DATA_DIR, "--iter", str(iteration)]
        out = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900).stdout
        print(out)
        mkl = re.search(r"KL\(MCTS.*?:\s*([\d.]+)\s*nats", out)
        mov = re.search(r"override.*?:\s*([\d.]+)%", out)
        mt1 = re.search(r"top1-agree.*?:\s*([\d.]+)%", out)
        mde = re.search(r"Δ=([+\-]?[\d.]+)", out)
        if mkl: markers["search_kl"] = float(mkl.group(1))
        if mov: markers["search_override"] = float(mov.group(1))
        if mt1: markers["search_top1"] = float(mt1.group(1))
        if mde: markers["search_dentropy"] = float(mde.group(1))
    except Exception as e:
        print(f"  [probe] search_probe failed: {e}")

    print(f"  [probe] markers iter {iteration}: {markers}")
    return markers or None


def _sf_eval(model_path, iteration, tag, num_games=None):
    """One Stockfish match for `model_path`; returns (win_rate, elo, results) or (None, None, None), also when too
    few games finished, so that nothing is promoted or cached on them. Used by the STOCKFISH_GATE. win_rate counts draws as 0.5. num_games defaults to STOCKFISH_GAMES."""
    n = num_games or STOCKFISH_GAMES
    pgn_path = f"{PGN_DIR}/iter_{iteration}_{tag}_{int(time.time())}.pgn"
    try:
        r = run_stockfish_eval_gpu(model_path=model_path, num_games=n,
                                   stockfish=Stockfish(STOCKFISH_ELO), sims=EVAL_SIMULATIONS,
                                   max_moves=EVAL_MAX_MOVES_PER_GAME, pgn_path=pgn_path)
    except Exception as e:
        print(f" [SF-gate] {tag} match error: {e}"); return None, None, None
    if not r:
        return None, None, None
    w, d = r['win_count'], r['draw_count']; fd = r.get('forced_draw_count', 0); l = r['loss_count']
    tot = w + d + fd + l
    wr = (w + 0.5 * fd + 0.5 * d) / tot if tot else 0.0
    print(f" [SF-gate] {tag:5s}: {wr*100:5.1f}%  ({w}W-{d}D-{fd}FD-{l}L)  Elo {r['model_elo']}  [{tot} games]")
    if 100 * tot < MIN_GAMES_PERCENT * n:
        print(f" [SF-gate] ⚠️ {tag}: only {tot} of {n} games finished, fewer than {MIN_GAMES_PERCENT}%. This score does "
              "not count and is not saved; the reason is in the match's messages above.")
        return None, None, None
    return wr, r['model_elo'], r


def _champ_sf_score(iteration):
    """Champion's Stockfish score, CACHED across iters — the champion (best_model.pth) is frozen between
    promotions, so re-measuring it every iter just re-samples noise. Re-measures when best_model.pth
    changed (mtime differs, incl. a manual cp promotion), when the STOCKFISH_ELO anchor changed (a score
    measured vs a DIFFERENT Stockfish is not comparable to the candidate's — this is what silently broke
    the gate when the anchor was raised 2300→2500), or when the cache is missing. Measured at the SAME
    game count as the candidate (STOCKFISH_GAMES) so champ and cand are scored identically. Returns
    (win_rate, elo, elo_hi) — elo_hi is BayesElo's CI UPPER bound, the bar a candidate must CLEAR to
    promote. Cache: models/champ_sf.json."""
    try:
        mtime = os.path.getmtime(BEST_MODEL)
    except OSError:
        mtime = 0.0
    if os.path.exists(CHAMP_SF_CACHE):
        try:
            c = json.load(open(CHAMP_SF_CACHE))
            # elo_hi must be present: a pre-CI-gate cache would otherwise serve bar=None and silently
            # fall back to the old no-margin (coin-flip) gate. Missing → re-measure to get the CI.
            # Every input the measurement depends on must be part of the cache key. `games` in
            # particular: the CI width (and therefore the promotion bar elo_hi) scales with the
            # sample size, so serving a 150-game champion measurement against 300-game candidates
            # inflates the bar and rejects genuinely stronger candidates — the exact failure the
            # CI gate exists to prevent. Same for the search budget the champion was measured at.
            if (c.get("wr") is not None and c.get("elo_hi") is not None
                    and abs(c.get("mtime", -1.0) - mtime) < 1e-6
                    and c.get("sf_elo") == STOCKFISH_ELO
                    and c.get("games") == STOCKFISH_GAMES
                    and c.get("eval_sims") == EVAL_SIMULATIONS):
                print(f" [SF-gate] champ: {c['wr']*100:5.1f}%  Elo {c.get('elo')} (hi {c.get('elo_hi')})  "
                      f"(cached — best_model & SF-{STOCKFISH_ELO} unchanged)")
                return c["wr"], c.get("elo"), c.get("elo_hi")
        except Exception:
            pass
    wr, elo, r = _sf_eval(BEST_MODEL, iteration, "champ")   # same game count as the candidate
    elo_hi = r.get("elo_upper") if r else None
    if wr is not None:
        try:
            json.dump({"wr": wr, "elo": elo, "elo_hi": elo_hi, "mtime": mtime,
                       "sf_elo": STOCKFISH_ELO, "games": STOCKFISH_GAMES,
                       "eval_sims": EVAL_SIMULATIONS}, open(CHAMP_SF_CACHE, "w"))
        except Exception:
            pass
    return wr, elo, elo_hi


def gate_decision(cand_wr, cand_elo, champ_wr, champ_elo, champ_hi):
    """(promote, reason) from the two Stockfish matches. The champion stays unless the candidate is clearly better:
      - a match that failed or is incomplete, or a candidate that scored 0: no
      - both Elos measured: yes if the candidate's is above the upper end of the champion's 95% interval. Comparing
        with the champion's Elo itself promoted coin flips (iterations 103-107: 4 promotions, and no gain)
      - a sweep has no Elo. If either side scored 0% or 100%: yes if the candidate's win rate is higher
    A tie is not higher, so it keeps the champion."""
    if cand_wr is None or champ_wr is None:
        who = " and ".join(name for name, wr in (("candidate", cand_wr), ("champion", champ_wr)) if wr is None)
        return False, f"no complete Stockfish match for the {who}, so the champion stays"
    rates = f"win rate {cand_wr:.1%} against the champion's {champ_wr:.1%}"
    if cand_wr == 0:
        return False, f"the candidate scored nothing ({rates})"
    if cand_elo is not None and champ_elo is not None:
        return cand_elo > champ_hi, (f"candidate Elo {cand_elo:.0f}, champion {champ_elo:.0f}, needed more than "
                                     f"{champ_hi:.0f} ({rates})")
    if cand_wr == 1 or champ_wr in (0, 1):
        return cand_wr > champ_wr, f"no Elo after a sweep, so the higher win rate decides: {rates}"
    return False, f"BayesElo gave no rating ({rates})"


def evaluate_candidate(iteration):
    """Probe the candidate, play it, and decide whether it replaces the champion. Changes no model.
    Returns the decision and scores; record_evaluation() needs them after the promotion."""
    print(f"\n=== ITERATION {iteration}: EVALUATION PHASE ===")
    probe_markers = run_probes(iteration)
    cleanup_memory() # Clear VRAM before launching multiple evaluation workers

    est_elo = est_hi = None
    win_rate = None
    sf_gate = STOCKFISH_GATE and not NO_PROMOTE

    # 1. ARENA EVALUATION — candidate vs champion. SKIPPED under the SF gate: Stockfish is the exact
    #    ground-truth strength read, and the arena head-to-head is the self-referential artifact the gate
    #    replaced (the SF-16 A/B proved the arena rejects candidates that are STRONGER vs Stockfish).
    #    Running it would just burn EVAL_WORKERS*GAMES_PER_EVAL_WORKER games/iter for a non-gating number.
    if not sf_gate:
        total_games = EVAL_WORKERS * GAMES_PER_EVAL_WORKER
        print(f" [Arena] Playing {total_games} games (candidate vs champion, 2 GPU servers)...")
        arena = run_arena_eval_gpu(CANDIDATE_MODEL, BEST_MODEL, total_games,
                                   EVAL_SIMULATIONS, EVAL_MAX_MOVES_PER_GAME)
        total_wins, total_draws = arena['wins'], arena['draws']
        total_losses, total_forced_draws = arena['losses'], arena['forced_draws']
        total_score = total_wins + 0.5 * total_forced_draws + 0.5 * total_draws
        total_game_count = total_wins + total_draws + total_forced_draws + total_losses
        win_rate = total_score / total_game_count if total_game_count > 0 else 0
        print(f" [Arena] Final Result: {win_rate*100:.1f}% Win Rate ({total_wins}W - {total_draws}D - {total_forced_draws}FD - {total_losses}L)")

    # 2. PROMOTION GATE.
    if sf_gate:
        # GROUND-TRUTH gate: both networks play the same neutral Stockfish, and gate_decision() compares the
        # results. The champion is measured again whenever the anchor changes, so both always met the SAME SF.
        print(f" [SF-gate] gating vs SF-{STOCKFISH_ELO}: candidate ({STOCKFISH_GAMES} games) vs cached champion baseline")
        cleanup_memory()
        champ_wr, champ_elo, champ_hi = _champ_sf_score(iteration)   # re-measures on best_model OR anchor change
        cleanup_memory()
        cand_wr, cand_elo, cand_result = _sf_eval(CANDIDATE_MODEL, iteration, "cand")
        promote, reason = gate_decision(cand_wr, cand_elo, champ_wr, champ_elo, champ_hi)
        print(f" [SF-gate] {'⭐ PROMOTED' if promote else 'rejected'}: {reason}")
        # the Elo of whoever is champion now, None if not measurable, and the upper end of its interval
        est_elo, est_hi = (cand_elo, cand_result["elo_upper"]) if promote else (champ_elo, champ_hi)
        # Record the SF-gate A/B scores into metrics.json (via probe markers) so the gate decision is
        # trackable per-iter alongside the diagnostic arena WR. est_elo already carries the champion's Elo.
        gate_markers = {"sf_gate_champ_wr": None if champ_wr is None else round(champ_wr, 4),
                        "sf_gate_cand_wr": None if cand_wr is None else round(cand_wr, 4),
                        "sf_gate_champ_elo": champ_elo, "sf_gate_cand_elo": cand_elo,
                        "sf_gate_champ_hi": champ_hi}   # the promotion bar (champion's CI upper)
        probe_markers = {**(probe_markers or {}), **gate_markers}
    else:
        # An arena that stops early is decided: enough points even if every missing game were lost.
        complete = 100 * total_game_count >= MIN_GAMES_PERCENT * total_games
        promote = win_rate >= PROMOTION_WIN_RATE and (complete or total_score / total_games >= PROMOTION_WIN_RATE)
        if win_rate >= PROMOTION_WIN_RATE and not promote:
            print(f" [Arena] Candidate rejected: only {total_game_count} of {total_games} games finished, fewer than "
                  f"{MIN_GAMES_PERCENT}%, so the champion stays.")
        elif promote:
            print(f" [Arena] ⭐ Candidate PROMOTED! (WR >= {100*PROMOTION_WIN_RATE:.0f}%) ⭐")
        else:
            print(f" [Arena] Candidate rejected (WR < {100*PROMOTION_WIN_RATE:.0f}%).")
    return {"promote": promote, "sf_gate": sf_gate, "win_rate": win_rate, "elo": est_elo, "elo_hi": est_hi,
            "markers": probe_markers}


def record_evaluation(iteration, evaluation, logger, p_loss, v_loss, train_metrics=None):
    """After the promotion: measure the champion's Elo if the gate has not done so, then write metrics.json."""
    sf_gate, est_elo, est_hi = evaluation["sf_gate"], evaluation["elo"], evaluation["elo_hi"]
    arena_promoted = evaluation["promote"] and not sf_gate

    # STOCKFISH EVALUATION — Elo vs Stockfish. With STOCKFISH_EVERY_ITER (default on) we measure
    #    the CANDIDATE every iteration to get an absolute-strength trend independent of the promotion
    #    gate (after a promotion the candidate IS the new champion, so it doubles as the champion's
    #    Elo). Metrics-only: it never promotes. NO_PROMOTE is the dry-run/test mode.
    if not sf_gate and (STOCKFISH_EVERY_ITER or arena_promoted or NO_PROMOTE):
        tag = "new champion" if arena_promoted else "reigning champion"
        print(f" [Stockfish/BayesElo] Playing {STOCKFISH_GAMES} games vs Elo {STOCKFISH_ELO} ({tag})...")
        cleanup_memory()
        try:
            pgn_path = f"{PGN_DIR}/iter_{iteration}_{int(time.time())}.pgn"
            # Measure best_model (the champion / self-play generator): the promotion already ran, so
            # it's the new champion if promoted, else the reigning one — a rejected candidate is
            # discarded and its Elo is meaningless. Ties the Elo trend to actual strength. EXCEPTION:
            # NO_PROMOTE never updates best_model, so the dry-run measures the candidate under test.
            sf_target = CANDIDATE_MODEL if NO_PROMOTE else BEST_MODEL
            bayeselo_results = run_stockfish_eval_gpu(
                model_path=sf_target,
                num_games=STOCKFISH_GAMES,
                stockfish=Stockfish(STOCKFISH_ELO),
                sims=EVAL_SIMULATIONS,
                max_moves=EVAL_MAX_MOVES_PER_GAME,
                pgn_path=pgn_path,
            )
            if bayeselo_results:
                est_elo, est_hi = bayeselo_results['model_elo'], bayeselo_results['elo_upper']
                sf_w = bayeselo_results['win_count']; sf_d = bayeselo_results['draw_count']
                sf_fd = bayeselo_results.get('forced_draw_count', 0); sf_l = bayeselo_results['loss_count']
                sf_total = sf_w + sf_d + sf_fd + sf_l
                sf_wr = (sf_w + 0.5 * sf_fd + 0.5 * sf_d) / sf_total if sf_total > 0 else 0
                note = bayeselo_results.get('elo_note', '')
                print(f" [Stockfish] Final Result: {sf_wr*100:.1f}% Win Rate ({sf_w}W - {sf_d}D - {sf_fd}FD - {sf_l}L)")
                if est_elo is not None:
                    print(f" [Elo] ✅ {tag.capitalize()} Elo: {est_elo:.0f}  ({note})")
                else:                       # 0%/100% sweep — unbounded, logged as unmeasured
                    print(f" [Elo] ⚠️  Not measurable — {note}")
            else:
                print(f" [Elo] ❌ No games completed")
        except Exception as e:
            print(f" [Elo] ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            est_elo = None
    elif not sf_gate:
        print(f" [Stockfish] Skipped (STOCKFISH_EVERY_ITER=0, no promotion).")

    logger.log(iteration, p_loss, v_loss, evaluation["win_rate"], est_elo, stockfish_elo=STOCKFISH_ELO,
               probe=evaluation["markers"], train=train_metrics,
               elo_ci=None if est_elo is None or est_hi is None else est_hi - est_elo)
