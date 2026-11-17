#!/bin/zsh
set -eu
PROJECT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS=2
export PYTHONPATH="$PROJECT_DIR"
exec "$PROJECT_DIR/.venv/bin/python" -m src.main
