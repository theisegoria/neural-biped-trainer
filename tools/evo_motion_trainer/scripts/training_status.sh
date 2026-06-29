#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${EVO_MOTION_PYTHON:-$ROOT_DIR/.venv/evo_motion_py311/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="${EVO_MOTION_PYTHON:-python3}"
fi
RUN_ROOT="${EVO_MOTION_RUN_ROOT:-$ROOT_DIR/runs/neural_biped}"
RUN_DIR="${1:-$RUN_ROOT/latest}"
COMMAND="${2:-}"
CONTROL_ARGS=()
if [[ $# -gt 2 ]]; then
  CONTROL_ARGS=("${@:3}")
fi

if [[ ! -e "$RUN_DIR" ]]; then
  echo "No EvoMotion run found at $RUN_DIR" >&2
  exit 2
fi

RUN_DIR="$(cd "$RUN_DIR" && pwd -P)"
RUN_ID="$(basename "$RUN_DIR")"
PID_FILE="$RUN_DIR/pid"
LABEL_FILE="$RUN_DIR/launch_label"
EXIT_FILE="$RUN_DIR/exit_code"
LOG_FILE="$RUN_DIR/worker.log"

if [[ -n "$COMMAND" ]]; then
  case "$COMMAND" in
    pause|resume|stop|snapshot|save-checkpoint|impulse|reset|label|reward|none)
      (cd "$ROOT_DIR" && "$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train-control --run-dir "$RUN_DIR" "$COMMAND" "${CONTROL_ARGS[@]}")
      ;;
    *)
      echo "unknown control command '$COMMAND' (expected pause, resume, stop, snapshot, save-checkpoint, impulse, reset, label, reward, none)" >&2
      exit 2
      ;;
  esac
fi

echo "run_dir: $RUN_DIR"

FINAL_STATE="$("$PYTHON_BIN" -c 'import json, pathlib, sys
r = pathlib.Path(sys.argv[1])
state = ""
for name in ("train_report.json", "status.json"):
    path = r / name
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            state = str(data.get("state") or state)
        except Exception:
            pass
exit_path = r / "exit_code"
if exit_path.exists() and state in {"", "running", "initializing", "unknown"}:
    try:
        state = "completed" if int(exit_path.read_text(encoding="utf-8").strip()) == 0 else "failed"
    except Exception:
        state = "failed"
print(state)
' "$RUN_DIR" 2>/dev/null || true)"

WORKER_STATUS_JSON="$((cd "$ROOT_DIR" && "$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train-status --run-dir "$RUN_DIR") 2>/dev/null || true)"
WORKER_PROCESS_SUMMARY="$(printf "%s" "$WORKER_STATUS_JSON" | "$PYTHON_BIN" -c 'import json, sys
try:
    payload = json.load(sys.stdin)
except Exception:
    payload = {}
process = payload.get("process") if isinstance(payload, dict) else {}
if not isinstance(process, dict):
    process = {}
print("running=" + ("1" if process.get("running") else "0"))
print("pid=" + ("" if process.get("pid") is None else str(process.get("pid"))))
print("stale_pid=" + ("" if payload.get("stale_pid") is None else str(payload.get("stale_pid"))))
' 2>/dev/null || true)"
WORKER_PROCESS_RUNNING=0
WORKER_PROCESS_PID=""
WORKER_STALE_PID=""
while IFS='=' read -r key value; do
  case "$key" in
    running) WORKER_PROCESS_RUNNING="${value:-0}" ;;
    pid) WORKER_PROCESS_PID="${value:-}" ;;
    stale_pid) WORKER_STALE_PID="${value:-}" ;;
  esac
done <<< "$WORKER_PROCESS_SUMMARY"

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  LAUNCHD_PID=""
  if [[ -f "$LABEL_FILE" ]] && command -v launchctl >/dev/null 2>&1; then
    LABEL="$(cat "$LABEL_FILE")"
    LAUNCHD_INFO="$(launchctl print "gui/$(id -u)/$LABEL" 2>/dev/null || true)"
    if printf "%s\n" "$LAUNCHD_INFO" | grep -q "state = running"; then
      LAUNCHD_PID="$(printf "%s\n" "$LAUNCHD_INFO" | awk -F'= ' '/pid = / { print $2; exit }')"
    fi
  fi
  RUN_MATCH_PID="$({ pgrep -fl "$RUN_DIR" 2>/dev/null || true; pgrep -fl "$RUN_ID" 2>/dev/null || true; } | awk '/tools\.evo_motion_trainer\.scripts\.pythonfirst_training_run|pythonfirst_training_run\.py/ { print $1; exit } /tools\.evo_motion_trainer\.worker\.main (train|train-movement-v2|train-movement-v2-stability|resume)( |$)/ { print $1; exit }')"
  PID_COMMAND="$(ps -p "$PID" -o command= 2>/dev/null || true)"
  PID_MATCHES_RUN=0
  if [[ "$PID_COMMAND" == *"pythonfirst_training_run.py"* || "$PID_COMMAND" == *"tools.evo_motion_trainer.scripts.pythonfirst_training_run"* || "$PID_COMMAND" == *"tools.evo_motion_trainer.worker.main train "* || "$PID_COMMAND" == *"tools.evo_motion_trainer.worker.main train-movement-v2 "* || "$PID_COMMAND" == *"tools.evo_motion_trainer.worker.main train-movement-v2-stability "* || "$PID_COMMAND" == *"tools.evo_motion_trainer.worker.main resume "* ]]; then
    if [[ "$PID_COMMAND" == *"$RUN_DIR"* || "$PID_COMMAND" == *"--run-id $RUN_ID"* || "$PID_COMMAND" == *"--run-id=$RUN_ID"* ]]; then
      PID_MATCHES_RUN=1
    fi
  fi
  if [[ -n "$LAUNCHD_PID" ]]; then
    echo "state: running"
    echo "process_state: running"
    echo "pid: $LAUNCHD_PID"
  elif [[ "$WORKER_PROCESS_RUNNING" == "1" && -n "$WORKER_PROCESS_PID" ]]; then
    echo "state: running"
    echo "process_state: running"
    echo "pid: $WORKER_PROCESS_PID"
  elif [[ -n "$RUN_MATCH_PID" ]]; then
    echo "state: running"
    echo "process_state: running"
    echo "pid: $RUN_MATCH_PID"
    echo "launcher_pid: $PID"
  elif [[ "${FINAL_STATE:-}" == "running" ]] && kill -0 "$PID" 2>/dev/null; then
    echo "state: running"
    echo "process_state: running"
    echo "pid: $PID"
  elif [[ "$PID_MATCHES_RUN" -eq 1 ]]; then
    echo "state: running"
    echo "process_state: running"
    echo "pid: $PID"
  else
    echo "state: ${FINAL_STATE:-finished}"
    echo "process_state: not_running"
    echo "pid: none"
    echo "stale_pid: ${WORKER_STALE_PID:-$PID}"
  fi
else
  echo "state: ${FINAL_STATE:-unknown}"
  echo "process_state: unknown"
fi

if [[ -f "$EXIT_FILE" ]]; then
  echo "exit_code: $(cat "$EXIT_FILE")"
fi

if [[ -f "$RUN_DIR/export_exit_code" ]]; then
  echo "export_exit_code: $(cat "$RUN_DIR/export_exit_code")"
fi

if [[ -f "$RUN_DIR/command.txt" ]]; then
  echo "command: $(cat "$RUN_DIR/command.txt")"
fi

echo
echo "worker status:"
if [[ -n "$WORKER_STATUS_JSON" ]]; then
  printf "%s\n" "$WORKER_STATUS_JSON"
else
  (cd "$ROOT_DIR" && "$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train-status --run-dir "$RUN_DIR") || true
fi

if [[ -f "$LOG_FILE" ]]; then
  echo
  echo "last log lines:"
  tail -40 "$LOG_FILE"
fi
