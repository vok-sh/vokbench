#!/bin/sh
set -eu
REPO="https://github.com/vok-sh/vokbench.git"
BIN_DIR="${VOKBENCH_BIN_DIR:-$HOME/.local/bin}"
SRC_DIR="${VOKBENCH_SRC_DIR:-$HOME/.local/share/vokbench}"
if ! command -v vok >/dev/null 2>&1; then
  echo "vok CLI not found. Install it first: curl -fsSL https://vok.sh/install | sh" >&2; exit 1
fi
mkdir -p "$BIN_DIR" "$(dirname "$SRC_DIR")"
if [ -d "$SRC_DIR/.git" ]; then git -C "$SRC_DIR" pull --ff-only; else git clone --depth 1 "$REPO" "$SRC_DIR"; fi
cd "$SRC_DIR"
vok build main.vok --release -o "$BIN_DIR/vokbench"
echo "Installed vokbench to $BIN_DIR/vokbench"
echo "Next: vokbench login && vokbench run --url http://127.0.0.1:8000 --submit"
