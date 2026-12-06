#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${EVO_MOTION_PYTHON:-$ROOT_DIR/.venv/evo_motion_py311/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="${EVO_MOTION_PYTHON:-python3}"
fi

RUN_ROOT="${EVO_MOTION_RUN_ROOT:-$ROOT_DIR/runs/neural_biped}"
RUN_DIR="${1:-$RUN_ROOT/latest}"

if [[ ! -e "$RUN_DIR" ]]; then
  echo "No EvoMotion run found at $RUN_DIR" >&2
  exit 2
fi

RUN_DIR="$(cd "$RUN_DIR" && pwd)"

if [[ "${EVO_MOTION_ALLOW_FAILED_EXPORT:-0}" != "1" ]]; then
  set +e
  ACCEPTANCE_CHECK="$("$PYTHON_BIN" -c 'import json, pathlib, sys
run_dir = pathlib.Path(sys.argv[1])
report_path = run_dir / "train_report.json"
if not report_path.exists():
    print("missing train_report.json")
    raise SystemExit(3)
try:
    report = json.loads(report_path.read_text(encoding="utf-8"))
except Exception as exc:
    print(f"invalid train_report.json: {exc}")
    raise SystemExit(2)
gate = report.get("acceptance_gate") if isinstance(report.get("acceptance_gate"), dict) else {}
stage_eval = report.get("stage_eval") if isinstance(report.get("stage_eval"), dict) else {}
failed = (
    report.get("passed") is False
    or gate.get("passed") is False
    or stage_eval.get("passed") is False
)
if failed:
    reason = gate.get("reason") or "acceptance/stage evaluation failed"
    print(str(reason))
    raise SystemExit(3)
print("passed")
' "$RUN_DIR" 2>&1)"
  ACCEPTANCE_CODE=$?
  set -e
  if [[ "$ACCEPTANCE_CODE" -eq 3 ]]; then
    echo "Refusing to export non-promotable run: $ACCEPTANCE_CHECK" >&2
    echo "Set EVO_MOTION_ALLOW_FAILED_EXPORT=1 only for diagnostic exports." >&2
    exit 3
  elif [[ "$ACCEPTANCE_CODE" -ne 0 ]]; then
    echo "Could not validate acceptance before export: $ACCEPTANCE_CHECK" >&2
    exit "$ACCEPTANCE_CODE"
  fi
fi

if [[ -n "${EVO_MOTION_BUNDLE_DIR:-}" ]]; then
  BUNDLE_DIR="$EVO_MOTION_BUNDLE_DIR"
elif [[ -f "$RUN_DIR/training_config.json" ]] && grep -q "BipedMovementPolicy_v002" "$RUN_DIR/training_config.json"; then
  BUNDLE_DIR="$RUN_DIR/BipedMovementPolicy_v002"
else
  BUNDLE_DIR="$RUN_DIR/BipedLocomotionPolicy_v001"
fi

cd "$ROOT_DIR"
"$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main export --run-dir "$RUN_DIR" --out "$BUNDLE_DIR" --validate

echo "Exported policy bundle: $BUNDLE_DIR"
