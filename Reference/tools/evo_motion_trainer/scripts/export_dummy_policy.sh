#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VENV_DIR="${EVO_MOTION_VENV:-/tmp/evo_motion_venv}"
OUT_DIR="${1:-/tmp/BipedLocomotionPolicy_v001}"

cd "$ROOT_DIR"
"$VENV_DIR/bin/python" -m tools.evo_motion_trainer.worker.main export-dummy --out "$OUT_DIR" --validate

