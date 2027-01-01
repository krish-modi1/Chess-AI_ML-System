#!/usr/bin/env bash
# =============================================================================
# build_stockfish.sh — build Stockfish 16 as ~/.local/bin/stockfish.
#
# All evaluation uses this version; another one plays differently at the same
# UCI_Elo. The AVX2 build is about 35% faster than a generic one. Does nothing if
# an AVX2 build of Stockfish 16 is already there. scripts/train_vast.sh runs this.
# Afterwards:  export STOCKFISH_PATH=~/.local/bin/stockfish
# =============================================================================
set -euo pipefail
TARGET="$HOME/.local/bin/stockfish"
is_ours() {    # Stockfish 16 built with AVX2
  local out; out="$(printf 'compiler\nquit\n' | "$1" 2>/dev/null)" || return 1
  [[ "$out" == "Stockfish 16 "* && "$out" == *" AVX2"* ]]
}
if ! is_ours "$TARGET"; then
  BUILD="$(mktemp -d)"
  git clone -q --depth 1 --branch sf_16 https://github.com/official-stockfish/Stockfish.git "$BUILD"
  make -C "$BUILD/src" -j "$(nproc)" build ARCH=x86-64-avx2 > "$BUILD/build.log" 2>&1 \
    || { tail -20 "$BUILD/build.log" >&2; echo "ERROR: the Stockfish build failed" >&2; exit 1; }
  is_ours "$BUILD/src/stockfish" \
    || { echo "ERROR: the new Stockfish does not run here. Does this processor have AVX2?" >&2; exit 1; }
  mkdir -p "$(dirname "$TARGET")"
  cp "$BUILD/src/stockfish" "$TARGET.new"
  mv -f "$TARGET.new" "$TARGET"    # works while the old one is running
  rm -rf "$BUILD"
fi
echo "$TARGET"
