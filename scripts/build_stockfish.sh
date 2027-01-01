#!/usr/bin/env bash
# =============================================================================
# build_stockfish.sh — build Stockfish 16 as ~/.local/bin/stockfish.
#
# All evaluation uses this version; another one plays differently at the same
# UCI_Elo. Does nothing if it is already there. scripts/train_vast.sh runs this.
# Afterwards:  export STOCKFISH_PATH=~/.local/bin/stockfish
# =============================================================================
set -euo pipefail
TARGET="$HOME/.local/bin/stockfish"
is_sf16() { [[ "$("$TARGET" --version 2>/dev/null)" == *"Stockfish 16 "* ]]; }
if ! is_sf16; then
  BUILD="$(mktemp -d)"
  git clone -q --depth 1 --branch sf_16 https://github.com/official-stockfish/Stockfish.git "$BUILD"
  make -C "$BUILD/src" -j "$(nproc)" build ARCH=x86-64-sse41-popcnt > "$BUILD/build.log" 2>&1 \
    || { tail -20 "$BUILD/build.log" >&2; echo "ERROR: the Stockfish build failed" >&2; exit 1; }
  mkdir -p "$(dirname "$TARGET")"
  cp "$BUILD/src/stockfish" "$TARGET"
  rm -rf "$BUILD"
  is_sf16 || { echo "ERROR: $TARGET is not Stockfish 16" >&2; exit 1; }
fi
echo "$TARGET"
