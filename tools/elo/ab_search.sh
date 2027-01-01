#!/usr/bin/env bash
# =============================================================================
# ab_search.sh — does a change to the search code make the champion stronger?
#
# Plays the champion against itself: the search code of commit NEW against that
# of commit OLD, with the same network, settings and number of simulations.
# Both commits are exported and built in AB_DIR; the working tree is not touched.
# Needs a GPU, an environment set up by scripts/train_vast.sh, and no training run
# on the same GPU.
#
# Usage:  tools/elo/ab_search.sh [NEW] [OLD]
#           NEW   default: the commit that added this script, which gave every
#                 position in the search its own history
#           OLD   default: the commit before NEW
# Settings (environment): GAMES=500 SIMS=800 WORKERS=50 MODEL=models/best_model.pth
#                         AB_DIR=local/ab_search
# Result: score and Elo of NEW with a 95% interval, and AB_DIR/games.pgn.
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
die() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "${VIRTUAL_ENV:-}" || ! -f .venv/bin/activate ]] || source .venv/bin/activate
NEW="${1:-$(git log --diff-filter=A --format=%H -- tools/elo/ab_search.sh | tail -1)}"
[[ -n "$NEW" ]] || die "ab_search.sh is not committed yet; name the commits to compare"
OLD="${2:-$NEW^}"
MODEL="$(realpath "${MODEL:-models/best_model.pth}")"
[[ -f "$MODEL" ]] || die "no such model: $MODEL"
AB_DIR="$(realpath -m "${AB_DIR:-local/ab_search}")"
export WORKERS="${WORKERS:-50}"

for side in new old; do
  ref="$NEW"; [[ $side == new ]] || ref="$OLD"
  commit="$(git rev-parse --verify --quiet "$ref^{commit}")" || die "unknown commit: $ref (a shallow clone? git fetch --unshallow)"
  tree="$AB_DIR/$side"
  if [[ "$(cat "$tree/BUILT" 2>/dev/null)" != "$commit" ]]; then
    rm -rf "${tree:?}"; mkdir -p "$tree"
    git archive "$commit" chessai cpp configs assets | tar -x -C "$tree"
    cmake -S "$tree/cpp" -B "$tree/build" -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(command -v python3)" > /dev/null
    cmake --build "$tree/build" -j "$(nproc)" > "$tree/build.log" || die "the build failed, see $tree/build.log"
    echo "$commit" > "$tree/BUILT"
  fi
  echo "$side: $(git log -1 --format='%h %s' "$commit")"
done

set -a
source configs/base.env
source configs/vast.env
set +a
ulimit -n 1048576 2>/dev/null || ulimit -n "$(ulimit -Hn)"
exec python3 tools/elo/ab_search.py "$AB_DIR" --model "$MODEL" --games "${GAMES:-500}" --sims "${SIMS:-800}" --workers "$WORKERS"
