#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VENV_DIR="${EVO_MOTION_VENV:-$ROOT_DIR/.venv/evo_motion_py311}"
PYTHON_BIN="${PYTHON_BIN:-/opt/homebrew/bin/python3.11}"
ALLOW_CPU="${EVO_MOTION_ALLOW_CPU:-0}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python 3.11 not found at $PYTHON_BIN" >&2
  echo "Install it with Homebrew or set PYTHON_BIN=/path/to/python3.11" >&2
  exit 2
fi

"$PYTHON_BIN" -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install -r "$ROOT_DIR/tools/evo_motion_trainer/requirements-worker.txt"
if [[ "$ALLOW_CPU" == "1" ]]; then
  "$VENV_DIR/bin/python" -m tools.evo_motion_trainer.worker.main doctor
else
  "$VENV_DIR/bin/python" -m tools.evo_motion_trainer.worker.main doctor --require-mps
fi

cat <<EOF

EvoMotion worker environment ready:
  $VENV_DIR

Use:
  $VENV_DIR/bin/python -m tools.evo_motion_trainer.worker.main train --run-dir runs/neural_biped/manual --total-steps 8192
EOF
