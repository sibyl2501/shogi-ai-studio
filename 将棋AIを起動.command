#!/bin/zsh
set -eu
PROJECT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS=2
export PYTHONPATH="$PROJECT_DIR"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="$HOME/.local/share/shogi-ai-studio/venv/bin/python"
exec "$PYTHON_BIN" -m src.main
