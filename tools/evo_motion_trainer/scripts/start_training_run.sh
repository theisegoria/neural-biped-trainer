#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:-train-smoke}"
if [[ $# -gt 0 ]]; then
  shift
fi
EXTRA_ARGS=("$@")

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${EVO_MOTION_PYTHON:-$ROOT_DIR/.venv/evo_motion_py311/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="${EVO_MOTION_PYTHON:-python3}"
fi
PYTHONFIRST_INLINE='from tools.evo_motion_trainer.scripts.pythonfirst_training_run import main; import sys; raise SystemExit(main(sys.argv[1:]))'

RUN_ROOT="${EVO_MOTION_RUN_ROOT:-$ROOT_DIR/runs/neural_biped}"
RUN_ID="${EVO_MOTION_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="$RUN_ROOT/$RUN_ID"

mkdir -p "$RUN_DIR"

resume_checkpoint_from_args() {
  local index
  for ((index = 0; index < ${#EXTRA_ARGS[@]}; index++)); do
    if [[ "${EXTRA_ARGS[$index]}" == "--resume-from" && $((index + 1)) -lt ${#EXTRA_ARGS[@]} ]]; then
      printf "%s\n" "${EXTRA_ARGS[$((index + 1))]}"
      return 0
    fi
  done
}

checkpoint_step_from_path() {
  local checkpoint="$1"
  local filename="${checkpoint##*/}"
  local sidecar="${checkpoint%.pt}.json"
  if [[ "$filename" =~ ^checkpoint_step_([0-9]+)\.pt$ ]]; then
    printf "%d\n" "$((10#${BASH_REMATCH[1]}))"
    return 0
  fi
  if [[ -f "$sidecar" ]]; then
    "$PYTHON_BIN" -c 'import json, sys; print(int(json.load(open(sys.argv[1], encoding="utf-8")).get("step", 0)))' "$sidecar"
    return 0
  fi
  printf "0\n"
}

canonicalize_resume_checkpoint_args() {
  local index checkpoint absolute
  for ((index = 0; index < ${#COMMAND[@]}; index++)); do
    if [[ "${COMMAND[$index]}" == "--resume-from" && $((index + 1)) -lt ${#COMMAND[@]} ]]; then
      checkpoint="${COMMAND[$((index + 1))]}"
      if [[ ! -f "$checkpoint" ]]; then
        echo "resume checkpoint not found before launch: $checkpoint" >&2
        exit 2
      fi
      absolute="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$checkpoint")"
      COMMAND[$((index + 1))]="$absolute"
    fi
  done
}

runner_env_exports() {
  local env_name
  for env_name in ${!EVO_MOTION_@}; do
    printf "export %q=%q\n" "$env_name" "${!env_name}"
  done | LC_ALL=C sort -u
}

case "$PROFILE" in
  doctor)
    COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main doctor --require-mps)
    ;;
  train)
    COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train --run-dir "$RUN_DIR" "$@")
    ;;
  train-debug)
    COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train --run-dir "$RUN_DIR" --allow-cpu --total-steps "${EVO_MOTION_DEBUG_STEPS:-256}" --rollout-steps "${EVO_MOTION_DEBUG_ROLLOUT_STEPS:-32}" "$@")
    ;;
  train-medium)
    COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train --run-dir "$RUN_DIR" --total-steps "${EVO_MOTION_MEDIUM_STEPS:-8192}" --rollout-steps "${EVO_MOTION_MEDIUM_ROLLOUT_STEPS:-512}" --acceptance-gate --acceptance-min-updates 2 "$@")
    ;;
  movement-v2|train-movement-v2)
    COMMAND=(
      "$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train-movement-v2
      --run-dir "$RUN_DIR"
      --total-steps "${EVO_MOTION_MOVEMENT_V2_STEPS:-65536}"
      --rollout-steps "${EVO_MOTION_MOVEMENT_V2_ROLLOUT_STEPS:-512}"
      --rollout-env-instances "${EVO_MOTION_MOVEMENT_V2_ROLLOUT_ENV_INSTANCES:-1}"
      --rollout-step-workers "${EVO_MOTION_MOVEMENT_V2_ROLLOUT_STEP_WORKERS:-1}"
      "$@"
    )
    ;;
  movement-v2-stability|train-movement-v2-stability)
    STABILITY_TOTAL_STEPS="${EVO_MOTION_MOVEMENT_V2_STABILITY_TOTAL_STEPS:-${EVO_MOTION_MOVEMENT_V2_STABILITY_STEPS:-1048576}}"
    if [[ -n "${EVO_MOTION_MOVEMENT_V2_STABILITY_ADDITIONAL_STEPS:-}" ]]; then
      RESUME_CHECKPOINT="$(resume_checkpoint_from_args || true)"
      RESUME_STEP="0"
      if [[ -n "$RESUME_CHECKPOINT" ]]; then
        RESUME_STEP="$(checkpoint_step_from_path "$RESUME_CHECKPOINT")"
      fi
      STABILITY_TOTAL_STEPS="$((RESUME_STEP + EVO_MOTION_MOVEMENT_V2_STABILITY_ADDITIONAL_STEPS))"
    fi
    COMMAND=(
      "$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train-movement-v2-stability
      --run-dir "$RUN_DIR"
      --total-steps "$STABILITY_TOTAL_STEPS"
      --rollout-steps "${EVO_MOTION_MOVEMENT_V2_STABILITY_ROLLOUT_STEPS:-1024}"
      --rollout-env-instances "${EVO_MOTION_MOVEMENT_V2_ROLLOUT_ENV_INSTANCES:-1}"
      --rollout-step-workers "${EVO_MOTION_MOVEMENT_V2_ROLLOUT_STEP_WORKERS:-1}"
      --curriculum-level "${EVO_MOTION_MOVEMENT_V2_STABILITY_CURRICULUM_LEVEL:-3}"
      --episode-seconds "${EVO_MOTION_MOVEMENT_V2_STABILITY_EPISODE_SECONDS:-14}"
      --terrain-slope "${EVO_MOTION_MOVEMENT_V2_STABILITY_TERRAIN_SLOPE:-0.28}"
      --terrain-roughness "${EVO_MOTION_MOVEMENT_V2_STABILITY_TERRAIN_ROUGHNESS:-0.32}"
      --terrain-obstacle-density "${EVO_MOTION_MOVEMENT_V2_STABILITY_OBSTACLE_DENSITY:-0.16}"
      --friction-jitter "${EVO_MOTION_MOVEMENT_V2_STABILITY_FRICTION_JITTER:-0.12}"
      --mass-jitter "${EVO_MOTION_MOVEMENT_V2_STABILITY_MASS_JITTER:-0.04}"
      --learning-rate "${EVO_MOTION_MOVEMENT_V2_STABILITY_LR:-0.00008}"
      --clip-epsilon "${EVO_MOTION_MOVEMENT_V2_STABILITY_CLIP:-0.10}"
      --entropy-coef "${EVO_MOTION_MOVEMENT_V2_STABILITY_ENTROPY:-0.001}"
      --frame-sample-interval "${EVO_MOTION_MOVEMENT_V2_STABILITY_FRAME_INTERVAL:-8}"
      --eval-episodes-per-stage "${EVO_MOTION_MOVEMENT_V2_STABILITY_EVAL_EPISODES:-4}"
      --acceptance-min-episode-length "${EVO_MOTION_MOVEMENT_V2_STABILITY_MIN_EPISODE_LENGTH:-240}"
      --acceptance-max-terminal-fall-rate "${EVO_MOTION_MOVEMENT_V2_STABILITY_MAX_TERMINAL_FALL_RATE:-0.60}"
      "$@"
    )
    ;;
  pythonfirst-movement-v2-stability|pythonfirst-train-movement-v2-stability)
    COMMAND=(
      "$PYTHON_BIN" -c "$PYTHONFIRST_INLINE"
      --run-root "$RUN_ROOT"
      --run-id "$RUN_ID"
      movement-v2-stability
      "$@"
    )
    ;;
  pythonfirst-movement-v2|pythonfirst-train-movement-v2)
    COMMAND=(
      "$PYTHON_BIN" -c "$PYTHONFIRST_INLINE"
      --run-root "$RUN_ROOT"
      --run-id "$RUN_ID"
      movement-v2
      "$@"
    )
    ;;
  resume)
    if [[ $# -eq 0 ]]; then
      COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main resume --run-dir "$RUN_ROOT/latest")
    else
      COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main resume "$@")
    fi
    ;;
  eval)
    COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main eval "$@")
    ;;
  train-smoke)
    COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main train-smoke --mujoco --out "$RUN_DIR/train_smoke_report.json")
    ;;
  export-dummy)
    COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main export-dummy --out "$RUN_DIR/BipedLocomotionPolicy_v001" --validate)
    ;;
  export)
    if [[ $# -eq 0 ]]; then
      SOURCE_RUN="$RUN_ROOT/latest"
      DEFAULT_BUNDLE="BipedLocomotionPolicy_v001"
      if [[ -f "$SOURCE_RUN/training_config.json" ]] && grep -q "BipedMovementPolicy_v002" "$SOURCE_RUN/training_config.json"; then
        DEFAULT_BUNDLE="BipedMovementPolicy_v002"
      fi
      COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main export --run-dir "$SOURCE_RUN" --out "$SOURCE_RUN/$DEFAULT_BUNDLE" --validate)
    else
      COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main export "$@")
    fi
    ;;
  worker)
    if [[ $# -eq 0 ]]; then
      echo "usage: $0 worker <worker command args>" >&2
      exit 2
    fi
    COMMAND=("$PYTHON_BIN" -m tools.evo_motion_trainer.worker.main "$@")
    ;;
  --)
    if [[ $# -eq 0 ]]; then
      echo "usage: $0 -- <custom command>" >&2
      exit 2
    fi
    PROFILE="custom"
    COMMAND=("$@")
    ;;
  *)
    echo "unknown profile '$PROFILE'" >&2
    echo "profiles: doctor, train, train-debug, train-medium, movement-v2, movement-v2-stability, pythonfirst-movement-v2, pythonfirst-movement-v2-stability, resume, eval, train-smoke, export, export-dummy, worker, -- <custom command>" >&2
    exit 2
    ;;
esac

canonicalize_resume_checkpoint_args

for ((i = 0; i < ${#COMMAND[@]}; i++)); do
  if [[ "${COMMAND[$i]}" == "--workbench-config" && $((i + 1)) -lt ${#COMMAND[@]} ]]; then
    WORKBENCH_CONFIG_SOURCE="${COMMAND[$((i + 1))]}"
    if [[ -f "$WORKBENCH_CONFIG_SOURCE" ]]; then
      cp "$WORKBENCH_CONFIG_SOURCE" "$RUN_DIR/workbench_config.json"
      COMMAND[$((i + 1))]="$RUN_DIR/workbench_config.json"
    fi
  fi
done

printf "%q " "${COMMAND[@]}" > "$RUN_DIR/command.txt"
printf "\n" >> "$RUN_DIR/command.txt"
ln -sfn "$RUN_DIR" "$RUN_ROOT/latest"

LOG_FILE="$RUN_DIR/worker.log"
LABEL="dev.indietools.neuralbipedtrainer.$RUN_ID"
LAUNCHER_ROOT="${EVO_MOTION_LAUNCHER_ROOT:-${TMPDIR:-/tmp}/evo_motion_launchers}"
RUNNER_DIR="$LAUNCHER_ROOT/$RUN_ID"
RUNNER="$RUNNER_DIR/run_worker.sh"

mkdir -p "$RUNNER_DIR"
echo "$LABEL" > "$RUN_DIR/launch_label"
echo "$RUNNER" > "$RUN_DIR/runner_path"

{
  echo "#!/usr/bin/env bash"
  echo "set +e"
  printf "cd %q || exit 98\n" "$ROOT_DIR"
  echo "unset PYTHONUNBUFFERED"
  echo "unset PYTORCH_ENABLE_MPS_FALLBACK"
  echo "unset SYSTEM_VERSION_COMPAT"
  runner_env_exports
  printf "python_bin=%q\n" "$PYTHON_BIN"
  printf "profile=%q\n" "$PROFILE"
  printf "run_dir=%q\n" "$RUN_DIR"
  printf "launch_label=%q\n" "$LABEL"
  printf "echo \"\$\$\" > %q\n" "$RUN_DIR/pid"
  printf "COMMAND=("
  printf "%q " "${COMMAND[@]}"
  printf ")\n"
  echo "echo \"started_at=\$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
  echo "echo \"profile=\$profile\""
  echo "echo \"python=\$python_bin\""
  echo "echo \"command=\${COMMAND[*]}\""
  printf "max_attempts=%q\n" "${EVO_MOTION_MPS_LAUNCH_RETRIES:-6}"
  printf "startup_timeout=%q\n" "${EVO_MOTION_STARTUP_TIMEOUT_SECONDS:-60}"
  echo "attempt=1"
  echo "while true; do"
  echo "  echo \"attempt=\$attempt/\$max_attempts\""
  echo "  if [[ \"\$profile\" == train* || \"\$profile\" == movement* || \"\$profile\" == resume ]]; then"
  echo "    \"\${COMMAND[@]}\" &"
  echo "    child=\$!"
  echo "    ("
  echo "      elapsed=0"
  echo "      while [[ ! -f \"\$run_dir/status.json\" && \"\$elapsed\" -lt \"\$startup_timeout\" ]]; do"
  echo "        sleep 1"
  echo "        elapsed=\$((elapsed + 1))"
  echo "      done"
  echo "      if [[ ! -f \"\$run_dir/status.json\" ]]; then"
  echo "        echo \"startup_status_timeout_after_seconds=\$startup_timeout\""
  echo "        kill \"\$child\" >/dev/null 2>&1 || true"
  echo "      fi"
  echo "    ) &"
  echo "    watchdog=\$!"
  echo "    wait \"\$child\""
  echo "    code=\$?"
  echo "    kill \"\$watchdog\" >/dev/null 2>&1 || true"
  echo "    wait \"\$watchdog\" >/dev/null 2>&1 || true"
  echo "  else"
  echo "    \"\${COMMAND[@]}\""
  echo "    code=\$?"
  echo "  fi"
  echo "  if [[ \"\$code\" -ne 2 || \"\$attempt\" -ge \"\$max_attempts\" ]]; then break; fi"
  echo "  echo \"retrying_after_dependency_gate_failure=1\""
  echo "  sleep 2"
  echo "  attempt=\$((attempt + 1))"
  echo "done"
  echo "echo \"\$code\" > \"\$run_dir/exit_code\""
  echo "echo \"finished_at=\$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
  echo "echo \"exit_code=\$code\""
  echo "if [[ \"\$code\" -eq 0 && \"\${EVO_MOTION_EXPORT_AT_END:-0}\" == \"1\" && \"\$profile\" != \"export-dummy\" && \"\$profile\" != \"export\" ]]; then"
  echo "  echo \"export_at_end=1\""
  echo "  export_bundle=BipedLocomotionPolicy_v001"
  echo "  if [[ -f \"\$run_dir/training_config.json\" ]] && grep -q \"BipedMovementPolicy_v002\" \"\$run_dir/training_config.json\"; then export_bundle=BipedMovementPolicy_v002; fi"
  echo "  \"\$python_bin\" -m tools.evo_motion_trainer.worker.main export --run-dir \"\$run_dir\" --out \"\$run_dir/\$export_bundle\" --validate"
  echo "  export_code=\$?"
  echo "  echo \"\$export_code\" > \"\$run_dir/export_exit_code\""
  echo "  echo \"export_exit_code=\$export_code\""
  echo "fi"
  echo "if [[ -n \"\${launch_label:-}\" && \"\${EVO_MOTION_LAUNCH_METHOD:-launchctl}\" == \"launchctl\" ]]; then"
  echo "  launchctl remove \"\$launch_label\" >/dev/null 2>&1 || true"
  echo "fi"
  echo "exit \"\$code\""
} > "$RUNNER"
chmod +x "$RUNNER"

if command -v launchctl >/dev/null 2>&1 && [[ "${EVO_MOTION_LAUNCH_METHOD:-launchctl}" == "launchctl" ]]; then
  LAUNCHCTL_ERROR="$RUN_DIR/launchctl_error.log"
  if launchctl submit -l "$LABEL" -o "$LOG_FILE" -e "$LOG_FILE" -- /bin/bash "$RUNNER" 2> "$LAUNCHCTL_ERROR"; then
    sleep 0.2
  else
    echo "launchctl submit failed; falling back to nohup" >> "$LOG_FILE"
    cat "$LAUNCHCTL_ERROR" >> "$LOG_FILE"
    nohup /bin/bash "$RUNNER" >> "$LOG_FILE" 2>&1 < /dev/null &
    echo "$!" > "$RUN_DIR/pid"
  fi
else
  nohup /bin/bash "$RUNNER" >> "$LOG_FILE" 2>&1 < /dev/null &
  echo "$!" > "$RUN_DIR/pid"
fi

PID="$(cat "$RUN_DIR/pid" 2>/dev/null || true)"
if [[ -z "$PID" ]]; then
  PID="pending"
fi

echo "Started EvoMotion worker"
echo "  run_dir: $RUN_DIR"
echo "  pid: $PID"
echo "  log: $LOG_FILE"
echo "  status: $RUN_DIR/status.json"
echo "  control: $RUN_DIR/control.json"
echo "  latest_frame: $RUN_DIR/frames/latest_frame.json"
