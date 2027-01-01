#!/usr/bin/env python3
"""The true Elo of a network: games against Stockfish 16 at known levels, with a real clock for Stockfish.

    python3 tools/elo/calibrated_elo.py --model models/best_model.pth --auto
    python3 tools/elo/calibrated_elo.py --model models/best_model.pth --levels 2300 2500 2700
    python3 tools/elo/calibrated_elo.py --model models/best_model.pth --quick      test of this script, NOT CALIBRATED

Stockfish's UCI_Elo scale was made at 60 s + 0.6 s per move, so that is its clock here. The network searches a fixed
number of simulations, without noise or random moves. Every opening is played with both colours. BayesElo rates the
network while each Stockfish level keeps its UCI_Elo.

--auto first plays a pilot of 40 games to find the three levels. A stopped run continues with the same command. The
games and the report are in results/calibration/<model hash>_<date>/. Nothing else should run on the machine.
"""
import argparse
import datetime
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys
import tempfile

import chess.pgn

from chessai.config import EVAL_MAX_MOVES_PER_GAME, EVAL_SIMULATIONS, STOCKFISH_PATH
from chessai.evaluation.bayeselo_runner import BayesEloRunner
from chessai.evaluation.match import Network, Stockfish, run_match
from chessai.evaluation.pgn import make_pgn
from chessai.game.openings import ARENA_OPENINGS
from chessai.utils.paths import ROOT

LOWEST, HIGHEST = 1320, 3190            # the range of UCI_Elo in Stockfish 16
CLOCK, QUICK_CLOCK = (60.0, 0.6), (10.0, 0.1)
PILOT_STAGES, PILOT_GAMES, PILOT_START = 4, 10, 2250
STEP = 200                              # between levels: the outer two score about 25% and 75%
HASH_MB = 64
GB_FIXED, GB_PER_GAME = 3.0, 0.8        # RAM of the server and the main process, and of each game at the same time
MIN_CPU_SHARE = 0.90                    # of the time on its clock, Stockfish should get this much processor time
MAX_BENCH_DROP = 0.10
NOT_CALIBRATED = "NOT CALIBRATED"


# ── The app rule ──────────────────────────────────────────────────────────────
def app_rule(report):
    """Does this result let the model into the browser app?

    TODO(Krish): NOT DECIDED YET. The rule comes after the champion's baseline. It gets the finished report, for
    example report["elo"], report["elo_low"] and report["calibrated"], and returns True or False."""
    return None


# ── Games on disk: one PGN per level, and one per pilot level ─────────────────

def stockfish_name(level):
    return f"Stockfish {level}"


def pgn_text(result, level, label):
    """One game. Everything the report needs is in its headers, so the PGN files are all there is to resume from."""
    players = ("Model", stockfish_name(level))
    ending = "normal"
    if result.capped:
        ending = "move limit"
    elif lost_on_time(result):
        ending = "time forfeit"
    model, stockfish = result.usage
    return str(make_pgn(
        *(players if result.first_is_white else players[::-1]), result.result, result.moves, Event=label,
        Round=str(result.game_id + 1), Termination=ending, PlyCount=str(len(result.moves)),
        ModelSeconds=str(model["seconds"]), ModelMoves=str(model["moves"]), StockfishSeconds=str(stockfish["seconds"]),
        StockfishMoves=str(stockfish["moves"]), StockfishCpuSeconds=str(stockfish["cpu_seconds"]))) + "\n\n"


def lost_on_time(result):
    """Only the clock ends a game with a winner before the rules do."""
    if result.capped or result.result == "1/2-1/2":
        return False
    board = chess.Board()
    for move in result.moves:
        board.push_uci(move)
    return not board.is_checkmate()


def read_games(path):
    """{game id: headers and score} of the complete games in a PGN file. A game cut short by a crash is taken out of
    the file, so that it is played again."""
    games, texts, damaged = {}, [], False
    if os.path.exists(path):
        with open(path) as f:
            while (game := chess.pgn.read_game(f)) is not None:
                h = game.headers
                complete = h.get("PlyCount") == str(game.end().ply()) and h["Result"] != "*" and not game.errors \
                    and h["Round"].isdigit() and int(h["Round"]) - 1 not in games
                if not complete:
                    damaged = True
                    continue
                points = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[h["Result"]]
                games[int(h["Round"]) - 1] = dict(h, score=points if h["White"] == "Model" else 1 - points)
                texts.append(f"{game}\n\n")
    if damaged:
        print(f"⚠️ {path}: an incomplete game is removed and played again")
        with open(path + ".tmp", "w") as f:
            f.writelines(texts)
        os.replace(path + ".tmp", path)
    return games


# ── Ratings ───────────────────────────────────────────────────────────────────

def logistic_elo(level, scores):
    """(Elo, low, high) from the score against one level alone. None where the score is 0% or 100%."""
    n = len(scores)
    mean = sum(scores) / n
    error = 1.96 * math.sqrt(sum((s - mean) ** 2 for s in scores) / n / n)
    return tuple(level - 400 * math.log10(1 / s - 1) if 0 < s < 1 else None for s in (mean, mean - error, mean + error))


def anchored_elo(files):
    """BayesElo's (Elo, low, high) over {level: PGN file}, with every level fixed at its UCI_Elo."""
    with tempfile.NamedTemporaryFile("w", suffix=".pgn") as f:
        for path in files.values():
            f.write(open(path).read())
        f.flush()
        return BayesEloRunner().anchored(f.name, "Model", {stockfish_name(level): level for level in files})


def three_levels(elo):
    middle = min(max(50 * round(elo / 50), LOWEST + STEP), HIGHEST - STEP)
    return [middle - STEP, middle, middle + STEP]


# ── The machine ───────────────────────────────────────────────────────────────

def default_concurrency(threads):
    """One thread for Stockfish and one for the search per game, 2 for the inference server. An even number, so that
    the two games of an opening run together."""
    return max(1, (threads - 2) // 2 // 2 * 2)


def check_machine(concurrency, threads, ram_available, force):
    """Too many games at once would take time away from Stockfish and make the network look stronger."""
    problems = []
    if 2 * concurrency + 2 > threads:
        problems.append(f"{concurrency} games at once need {2 * concurrency + 2} threads, and {threads} are available")
    if GB_FIXED + GB_PER_GAME * concurrency > ram_available:
        problems.append(f"{concurrency} games at once need about {GB_FIXED + GB_PER_GAME * concurrency:.0f} GB of RAM, and "
                        f"{ram_available:.0f} GB are available")
    if problems and not force:
        sys.exit("ERROR: " + "; ".join(problems) + ". Lower --concurrency, or use --force.")
    return problems


def machine_report(model, folder):
    """Runs scripts/machine_report.py and returns its report. Stops if it stops."""
    env = {k: v for k, v in os.environ.items() if k != "NUM_WORKERS"}    # a setting of self-play, not of this tool
    done = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "machine_report.py"), "--model", model,
                           "--stockfish", STOCKFISH_PATH or "", "--out", folder], env=env, stdout=subprocess.PIPE, text=True)
    print(done.stdout)
    found = re.search(r"^Report id: (.+)$", done.stdout, re.M)
    if done.returncode or not found:
        sys.exit("ERROR: scripts/machine_report.py failed, see above")
    return json.load(open(os.path.join(folder, found[1] + ".json")))


# ── The report ────────────────────────────────────────────────────────────────

def level_summary(level, games):
    total = {name: sum(float(g[name]) for g in games) for name in
             ("ModelSeconds", "ModelMoves", "StockfishSeconds", "StockfishMoves", "StockfishCpuSeconds")}
    scores = [g["score"] for g in games]
    elo, low, high = logistic_elo(level, scores)
    return {
        "level": level, "games": len(games), "wins": scores.count(1.0), "draws": scores.count(0.5),
        "losses": scores.count(0.0), "score": sum(scores) / len(scores),
        "logistic_elo": elo, "logistic_low": low, "logistic_high": high,
        "move_cap_draws": sum(g["Termination"] == "move limit" for g in games),
        "time_losses": sum(g["Termination"] == "time forfeit" for g in games),
        "model_seconds_per_move": total["ModelSeconds"] / max(1, total["ModelMoves"]),
        "stockfish_seconds_per_move": total["StockfishSeconds"] / max(1, total["StockfishMoves"]),
        "stockfish_cpu_share": total["StockfishCpuSeconds"] / max(0.01, total["StockfishSeconds"]),
    }


def build_report(folder, run):
    """The report, from the games on disk and run.json."""
    settings = run["settings"]
    files = {level: os.path.join(folder, f"stockfish_{level}.pgn") for level in run["levels"]}
    levels = [level_summary(level, games) for level in run["levels"] if (games := list(read_games(files[level]).values()))]
    played, wanted = sum(r["games"] for r in levels), settings["games"] * len(run["levels"])
    points = sum(r["score"] * r["games"] for r in levels)
    rating = anchored_elo({r["level"]: files[r["level"]] for r in levels}) if 0 < points < played else None
    elo, low, high = rating or (None, None, None)
    clock = settings["clock"]

    warnings = list(run["notes"])
    calibrated = not settings["quick"] and tuple(clock) == CLOCK
    if not calibrated:
        warnings.append(f"{NOT_CALIBRATED}: " + ("a quick test of the script" if settings["quick"] else
                        f"Stockfish had {clock[0]:g}+{clock[1]:g}, and its scale was made at 60+0.6"))
    if played < wanted:
        warnings.append(f"only {played} of {wanted} games are finished; run the same command again")
    if rating is None:
        warnings.append("no Elo: the network scored 0% or 100%, or BayesElo failed")
    for r in levels:
        where = f"Stockfish {r['level']}"
        if r["time_losses"]:
            warnings.append(f"{where} lost {r['time_losses']} games on time, which counts as wins for the network")
        if r["stockfish_cpu_share"] < MIN_CPU_SHARE:
            warnings.append(f"{where} got only {r['stockfish_cpu_share']:.0%} of the time on its clock as processor time: "
                            "the machine was too busy, and the Elo is too high. Lower --concurrency")
        if not 0.25 <= r["score"] <= 0.75 and not settings["quick"]:
            warnings.append(f"{where}: a score of {r['score']:.0%} says little about the Elo")
    if levels and levels[-1]["level"] == HIGHEST and levels[-1]["score"] > 0.75:
        warnings.append(f"the network is too strong for Stockfish's highest level, {HIGHEST}")
    for s in run["sessions"]:
        if s.get("end") and s["end_speed"] < (1 - MAX_BENCH_DROP) * s["start_speed"]:
            warnings.append(f"Stockfish's bench fell from {s['start_speed']:,} to {s['end_speed']:,} nodes/s during the run "
                            f"({s['end_speed'] / s['start_speed'] - 1:+.0%}): the processor got too hot, or something else ran")
    for what in ("host", "commit"):
        if len({s[what] for s in run["sessions"]}) > 1:
            warnings.append(f"the games were played with more than one {what}")

    report = {
        "label": "calibrated" if calibrated else NOT_CALIBRATED, "calibrated": calibrated, "complete": played >= wanted,
        "model": run["model"], "model_sha256": settings["model_sha256"], "elo": elo, "elo_low": low, "elo_high": high,
        "games": played, "levels": levels, "settings": settings, "pilot": run["pilot"],
        "time_losses": sum(r["time_losses"] for r in levels), "move_cap_draws": sum(r["move_cap_draws"] for r in levels),
        "machine_reports": [[s["start"], s.get("end")] for s in run["sessions"]],
        "git_commit": run["sessions"][-1]["commit"], "warnings": list(dict.fromkeys(warnings)),
    }
    report["app_rule"] = app_rule(report)
    return report


def number(x):
    return "-" if x is None else f"{x:.0f}"


def markdown(report):
    s = report["settings"]
    label = "" if report["calibrated"] else f" ({NOT_CALIBRATED})"
    lines = [f"# Elo of {report['model']}{label}", ""]
    lines += ["No Elo, see the warnings." if report["elo"] is None else
              f"**Elo {report['elo']:.0f}, 95% interval {report['elo_low']:.0f} to {report['elo_high']:.0f}**{label}", "",
              f"{report['games']} games against Stockfish 16 at {s['clock'][0]:g} s + {s['clock'][1]:g} s, rated by BayesElo with "
              "every level fixed at its UCI_Elo. The interval covers the luck in the games, not errors in Stockfish's own scale.",
              "", "| Level | Games | W-D-L | Score | Elo from this level alone | Move-limit draws | Time losses | Network s/move "
              "| Stockfish s/move | Processor time |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["levels"]:
        lines.append(f"| {r['level']} | {r['games']} | {r['wins']}-{r['draws']}-{r['losses']} | {r['score']:.1%} | "
                     f"{number(r['logistic_elo'])} ({number(r['logistic_low'])} to {number(r['logistic_high'])}) | "
                     f"{r['move_cap_draws']} | {r['time_losses']} | {r['model_seconds_per_move']:.2f} | "
                     f"{r['stockfish_seconds_per_move']:.2f} | {r['stockfish_cpu_share']:.0%} |")
    lines += ["", "## Warnings", "", *([f"- {w}" for w in report["warnings"]] or ["None."]),
              "", "## Browser app", "", {None: "The rule is not decided yet.", True: "Passes the rule.",
                                         False: "Does not pass the rule."}[report["app_rule"]],
              "", "## Setup", "", f"- Model sha256: {report['model_sha256']}", f"- Commit: {report['git_commit']}",
              f"- Network: {s['sims']} simulations per move. Stockfish: 1 thread, {s['hash_mb']} MB hash",
              f"- Move limit: {s['max_moves']} plies, then the game is a draw",
              "- Machine reports (start, end): " + "; ".join(f"{a}, {b or 'not finished'}" for a, b in report["machine_reports"])]
    if report["pilot"]:
        lines.append(f"- Pilot levels: {', '.join(map(str, report['pilot']))}. Its games are not in the result")
    return "\n".join(lines) + "\n"


# ── A run ─────────────────────────────────────────────────────────────────────

class Run:
    """The folder of one calibration. run.json holds the settings and the chosen levels, the PGN files the games."""

    def __init__(self, out, model, settings):
        self.data = {"model": model, "settings": settings, "levels": [], "pilot": [], "sessions": [], "notes": []}
        name = f"{settings['model_sha256'][:8]}_{datetime.date.today()}" + ("_quick" if settings["quick"] else "")
        for path in sorted(glob.glob(os.path.join(out, settings["model_sha256"][:8] + "_*", "run.json"))):
            saved, folder = json.load(open(path)), os.path.dirname(path)
            report = os.path.join(folder, "report.json")
            self.finished = os.path.exists(report) and json.load(open(report))["complete"]
            if saved["settings"] == settings and (not self.finished or os.path.basename(folder).startswith(name)):
                self.folder, self.data = folder, saved
                return
        self.finished = False
        self.folder, n = os.path.join(out, name), 2
        while os.path.exists(self.folder):
            self.folder, n = os.path.join(out, f"{name}_{n}"), n + 1
        os.makedirs(self.folder)
        self.save()

    def save(self):
        path = os.path.join(self.folder, "run.json")
        with open(path + ".tmp", "w") as f:
            json.dump(self.data, f, indent=2)
        os.replace(path + ".tmp", path)


def play(run, level, first, count, filename, concurrency):
    """Plays the games first to first+count-1 against a level that are not in the file yet. Returns the file."""
    path, settings = os.path.join(run.folder, filename), run.data["settings"]
    missing = sorted(set(range(first, first + count)) - set(read_games(path)))
    label = f"{os.path.basename(run.folder)}, {settings['clock'][0]:g}+{settings['clock'][1]:g}"
    if settings["quick"] or tuple(settings["clock"]) != CLOCK:
        label += f", {NOT_CALIBRATED}"
    if missing:
        print(f"\n── Stockfish {level}: {len(missing)} of {count} games to play, {concurrency} at once ({label})")
        openings = random.Random(0).sample(ARENA_OPENINGS, len(ARENA_OPENINGS))    # the file is sorted by first move
        with open(path, "a") as f:
            def write(result):
                f.write(pgn_text(result, level, label))
                f.flush()
            run_match(Network(run.data["model"], settings["sims"]),
                      Stockfish(level, 0, clock=tuple(settings["clock"]), hash_mb=settings["hash_mb"]),
                      missing, concurrency, settings["max_moves"], f"SF {level}", openings=openings, on_result=write)
    return path


def pilot(run, concurrency):
    """Four short matches, each at the Elo that the games so far suggest. Returns the three levels."""
    levels, files, estimate = run.data["pilot"], {}, PILOT_START
    for stage in range(PILOT_STAGES):
        if stage == len(levels):
            levels.append(min(max(50 * round(estimate / 50), LOWEST), HIGHEST))
            run.save()
        level = levels[stage]
        files[level] = play(run, level, PILOT_GAMES * levels[:stage].count(level), PILOT_GAMES, f"pilot_{level}.pgn", concurrency)
        if not read_games(files[level]):
            sys.exit("ERROR: no game of the pilot finished, see above")
        rating = anchored_elo(files)
        if rating is None:
            sys.exit("ERROR: BayesElo could not rate the pilot")
        estimate = rating[0]
        print(f"Pilot, stage {stage + 1} of {PILOT_STAGES}: about {estimate:.0f}")
    if estimate > HIGHEST:
        run.data["notes"].append(f"the network is too strong for Stockfish's highest level, {HIGHEST}: the pilot gave "
                                 f"{estimate:.0f}, so the result will be less exact")
    return three_levels(estimate)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def clock(text):
    seconds, increment = text.split("+")
    return float(seconds), float(increment)


def level(text):
    if not LOWEST <= int(text) <= HIGHEST:
        raise argparse.ArgumentTypeError(f"{text} is outside {LOWEST} to {HIGHEST}")
    return int(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--levels", type=level, nargs="+", help="Stockfish's UCI_Elo (default: 2300 2500 2700)")
    p.add_argument("--auto", action="store_true", help="find the levels with a short pilot; --levels overrides it")
    p.add_argument("--games", type=int, default=200, help="games per level, half with each colour")
    p.add_argument("--sims", type=int, default=EVAL_SIMULATIONS, help="simulations per move of the network")
    p.add_argument("--clock", type=clock, default=CLOCK, metavar="SECONDS+INCREMENT", help="Stockfish's time (default: 60+0.6)")
    p.add_argument("--max-moves", type=int, default=EVAL_MAX_MOVES_PER_GAME, help="plies; then the game is a draw")
    p.add_argument("--concurrency", type=int, help="games at the same time (default: from the threads)")
    p.add_argument("--force", action="store_true", help="play even if the machine is too small for --concurrency")
    p.add_argument("--quick", action="store_true", help="4 games at one level, 10+0.1: tests this script")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "calibration"))
    args = p.parse_args()
    if args.quick:
        args.auto, args.games, args.clock, args.levels = False, 4, QUICK_CLOCK, (args.levels or [2500])[:1]
    if args.games < 2 or args.games % 2:
        sys.exit("ERROR: --games must be even: every opening is played with both colours")
    if not os.path.isfile(args.model):
        sys.exit(f"ERROR: no such model: {args.model}")
    if not os.path.exists(BayesEloRunner().bayeselo_path):
        sys.exit("ERROR: BayesElo is not built: cd third_party/BayesElo && g++ -o bayeselo -O3 -w bayeselo.cpp")

    levels = sorted(set(args.levels or ([] if args.auto else [2300, 2500, 2700])))
    args.out = os.path.abspath(args.out)
    run = Run(args.out, os.path.abspath(args.model), {
        "model_sha256": sha256(args.model), "levels": levels or "auto", "games": args.games, "sims": args.sims,
        "clock": list(args.clock), "hash_mb": HASH_MB, "max_moves": args.max_moves, "quick": args.quick})
    if run.finished:
        print(f"Already finished today: {run.folder}/report.md")
        return
    print(f"Folder: {run.folder}")

    machines = os.path.join(os.path.dirname(args.out), "machines")
    start = machine_report(args.model, machines)
    concurrency = args.concurrency or default_concurrency(start["threads"])
    notes = check_machine(concurrency, start["threads"], start["ram_available_gb"], args.force)
    run.data["notes"] += notes + [f"machine: {w}" for w in start["warnings"]]
    session = {"start": start["id"], "start_speed": start["stockfish"]["nodes_per_second"], "host": start["hostname"],
               "commit": start["git"] and start["git"]["commit"], "concurrency": concurrency}
    run.data["sessions"].append(session)
    run.save()

    os.environ["LOG_DIR"] = os.path.join(run.folder, "logs")    # the players and the server write their log there
    mp.set_start_method("spawn")
    try:
        if not run.data["levels"]:
            run.data["levels"] = levels or pilot(run, concurrency)
            run.save()
        print(f"Levels: {run.data['levels']}, {args.games} games each")
        for elo in run.data["levels"]:
            play(run, elo, 0, args.games, f"stockfish_{elo}.pgn", concurrency)
    except KeyboardInterrupt:
        sys.exit("\nStopped. The finished games are saved; the same command continues.")

    end = machine_report(args.model, machines)
    session.update(end=end["id"], end_speed=end["stockfish"]["nodes_per_second"])
    run.save()
    report = build_report(run.folder, run.data)
    with open(os.path.join(run.folder, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(run.folder, "report.md"), "w") as f:
        f.write(markdown(report))
    if report["complete"]:
        line = {name: report[name] for name in ("label", "model", "model_sha256", "elo", "elo_low", "elo_high", "games",
                                                "git_commit", "machine_reports")}
        with open(os.path.join(args.out, "index.jsonl"), "a") as f:
            f.write(json.dumps({"folder": os.path.basename(run.folder), **line, "levels": run.data["levels"],
                                "warnings": len(report["warnings"])}) + "\n")
    print("\n" + markdown(report))
    print(f"Report: {run.folder}/report.md")
    if not report["complete"]:
        sys.exit("ERROR: some games are missing; the same command plays them")


if __name__ == "__main__":
    main()
