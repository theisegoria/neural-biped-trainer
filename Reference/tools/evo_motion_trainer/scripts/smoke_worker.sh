#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${1:-/tmp/evo_motion_smoke}"

cd "$ROOT_DIR"
"$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main smoke --out "$OUT_DIR"
