#!/usr/bin/env python3
"""Python-first EvoMotion trainer launcher.

On the current macOS 26 / PyTorch MPS stack, launching the trainer through a
shell wrapper can make ``torch.backends.mps`` report unavailable. Keep this
launcher as the first process after the Python executable for MPS training.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.evo_motion_trainer.worker.hardware import detect_training_hardware_profile


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _checkpoint_step(path: Path) -> int:
    sidecar = path.with_suffix(".json")
    if path.name.startswith("checkpoint_step_") and path.name.endswith(".pt"):
        try:
            return int(path.stem.removeprefix("checkpoint_step_"))
        except ValueError:
            return 0
    if sidecar.exists():
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        if "step" in payload:
            return int(payload.get("step", 0))
        if "global_step" in payload:
            return int(payload.get("global_step", 0))
        metrics = payload.get("metrics")
        if isinstance(metrics, dict):
            return int(metrics.get("global_step", 0))
    return 0


def _value_after(flag: str, args: list[str]) -> str | None:
    result: str | None = None
    for index, value in enumerate(args):
        if value == flag and index + 1 < len(args):
            result = args[index + 1]
    return result


def _set_or_append(args: list[str], flag: str, value: str) -> None:
    for index, current in enumerate(args):
        if current == flag and index + 1 < len(args):
            args[index + 1] = value
            return
    args.extend([flag, value])


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _profile_command(
    profile: str,
    run_dir: Path,
    extra: list[str],
    *,
    hardware_profile: str | None = None,
    hardware_preset: str | None = None,
) -> list[str]:
    if profile in {"movement-v2-stability", "train-movement-v2-stability"}:
        hardware = detect_training_hardware_profile(hardware_profile, hardware_preset)
        explicit_total = os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_TOTAL_STEPS")
        legacy_total = os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_STEPS")
        additional = os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_ADDITIONAL_STEPS")
        resume = _value_after("--resume-from", extra)
        resume_step = _checkpoint_step(Path(resume).resolve()) if resume else 0
        if additional is not None:
            total_steps = resume_step + int(additional)
        elif explicit_total is not None:
            total_steps = int(explicit_total)
        elif legacy_total is not None:
            total_steps = int(legacy_total)
        elif resume:
            total_steps = resume_step + int(hardware.recommended_additional_steps)
        else:
            total_steps = int(hardware.recommended_additional_steps)
        command = [
            "train-movement-v2-stability",
            "--run-dir",
            str(run_dir),
            "--total-steps",
            str(total_steps),
            "--rollout-steps",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_ROLLOUT_STEPS", str(hardware.recommended_rollout_steps)),
            "--minibatch-size",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_MINIBATCH_SIZE", str(hardware.recommended_minibatch_size)),
            "--curriculum-level",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_CURRICULUM_LEVEL", "3"),
            "--episode-seconds",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_EPISODE_SECONDS", "14"),
            "--terrain-slope",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_TERRAIN_SLOPE", "0.28"),
            "--terrain-roughness",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_TERRAIN_ROUGHNESS", "0.32"),
            "--terrain-obstacle-density",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_OBSTACLE_DENSITY", "0.16"),
            "--friction-jitter",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_FRICTION_JITTER", "0.12"),
            "--mass-jitter",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_MASS_JITTER", "0.04"),
            "--learning-rate",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_LR", "0.00008"),
            "--clip-epsilon",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_CLIP", "0.10"),
            "--entropy-coef",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_ENTROPY", "0.001"),
            "--frame-sample-interval",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_FRAME_INTERVAL", str(hardware.recommended_frame_sample_interval)),
            "--status-interval-steps",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_STATUS_INTERVAL_STEPS", str(hardware.recommended_status_interval_steps)),
            "--control-poll-interval-steps",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_CONTROL_POLL_INTERVAL_STEPS", str(hardware.recommended_control_poll_interval_steps)),
            "--checkpoint-interval-updates",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_CHECKPOINT_INTERVAL_UPDATES", str(hardware.recommended_checkpoint_interval_updates)),
            "--rollout-policy-mode",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_ROLLOUT_POLICY_MODE", hardware.rollout_policy_mode),
            "--parallel-envs",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_PARALLEL_ENVS", str(hardware.recommended_parallel_envs)),
            "--rollout-env-instances",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_ROLLOUT_ENV_INSTANCES", str(hardware.recommended_rollout_env_instances)),
            "--rollout-step-workers",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_ROLLOUT_STEP_WORKERS", str(hardware.recommended_rollout_step_workers)),
            "--eval-episodes-per-stage",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_EVAL_EPISODES", "4"),
            "--acceptance-min-episode-length",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_MIN_EPISODE_LENGTH", "240"),
            "--acceptance-max-terminal-fall-rate",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STABILITY_MAX_TERMINAL_FALL_RATE", "0.60"),
        ]
        command.extend(extra)
        return command
    if profile in {"movement-v2", "train-movement-v2"}:
        hardware = detect_training_hardware_profile(hardware_profile, hardware_preset)
        return [
            "train-movement-v2",
            "--run-dir",
            str(run_dir),
            "--total-steps",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STEPS", "65536"),
            "--rollout-steps",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_ROLLOUT_STEPS", str(hardware.recommended_rollout_steps)),
            "--minibatch-size",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_MINIBATCH_SIZE", str(hardware.recommended_minibatch_size)),
            "--frame-sample-interval",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_FRAME_INTERVAL", str(hardware.recommended_frame_sample_interval)),
            "--status-interval-steps",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_STATUS_INTERVAL_STEPS", str(hardware.recommended_status_interval_steps)),
            "--control-poll-interval-steps",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_CONTROL_POLL_INTERVAL_STEPS", str(hardware.recommended_control_poll_interval_steps)),
            "--checkpoint-interval-updates",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_CHECKPOINT_INTERVAL_UPDATES", str(hardware.recommended_checkpoint_interval_updates)),
            "--rollout-policy-mode",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_ROLLOUT_POLICY_MODE", hardware.rollout_policy_mode),
            "--parallel-envs",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_PARALLEL_ENVS", str(hardware.recommended_parallel_envs)),
            "--rollout-env-instances",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_ROLLOUT_ENV_INSTANCES", str(hardware.recommended_rollout_env_instances)),
            "--rollout-step-workers",
            os.environ.get("EVO_MOTION_MOVEMENT_V2_ROLLOUT_STEP_WORKERS", str(hardware.recommended_rollout_step_workers)),
            *extra,
        ]
    if profile in {"train-medium", "medium-gate"}:
        return [
            "train",
            "--run-dir",
            str(run_dir),
            "--total-steps",
            os.environ.get("EVO_MOTION_MEDIUM_STEPS", "8192"),
            "--rollout-steps",
            os.environ.get("EVO_MOTION_MEDIUM_ROLLOUT_STEPS", "512"),
            "--acceptance-gate",
            "--acceptance-min-updates",
            "2",
            *extra,
        ]
    if profile == "train":
        return ["train", "--run-dir", str(run_dir), *extra]
    raise SystemExit(f"unsupported python-first profile: {profile}")


def _prepare_run(run_dir: Path, run_root: Path, command: list[str]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = run_root / "latest"
    try:
        latest.unlink()
    except FileNotFoundError:
        pass
    latest.symlink_to(run_dir)
    (run_dir / "pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (run_dir / "command.txt").write_text("pythonfirst " + " ".join(command) + "\n", encoding="utf-8")
    _write_launcher_status(run_dir, command=command, state="initializing")
    _append_worker_log(run_dir, f"{_now_iso()} launcher initialized")


def _append_worker_log(run_dir: Path, message: str) -> None:
    with (run_dir / "worker.log").open("a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")


def _write_launcher_status(run_dir: Path, *, command: list[str], state: str, exit_code: int | None = None) -> None:
    total_steps = _value_after("--total-steps", command)
    global_step = _checkpoint_step(Path(_value_after("--resume-from", command)).resolve()) if _value_after("--resume-from", command) else 0
    total = int(total_steps) if total_steps and total_steps.isdigit() else max(1, global_step)
    payload = {
        "schema_id": "evo_motion_run_status_v001",
        "run_dir": str(run_dir),
        "state": state,
        "pid": os.getpid(),
        "exit_code": exit_code,
        "global_step": global_step,
        "total_steps": total,
        "progress": min(1.0, max(0.0, global_step / max(1, total))),
        "checkpoint_count": 0,
        "latest_checkpoint": None,
        "best_checkpoint": _value_after("--resume-from", command),
        "export_bundle": None,
        "updated_at": _now_iso(),
    }
    (run_dir / "status.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _preflight_mps(command: list[str], *, run_dir: Path, retries: int) -> bool:
    if "--allow-cpu" in command:
        _append_worker_log(run_dir, f"{_now_iso()} MPS preflight skipped because --allow-cpu is set")
        return True
    _write_launcher_status(run_dir, command=command, state="importing_torch_mps")
    _append_worker_log(run_dir, f"{_now_iso()} importing torch for MPS preflight")
    from tools.evo_motion_trainer.worker.policies.actor_critic import require_torch
    from tools.evo_motion_trainer.worker.ppo import select_torch_device

    torch = require_torch()
    for attempt in range(1, retries + 1):
        selection = select_torch_device(torch, "mps_if_available_else_cpu")
        print(
            f"mps_preflight attempt={attempt} selected={selection.selected} reason={selection.reason}",
            flush=True,
        )
        _append_worker_log(run_dir, f"{_now_iso()} mps_preflight attempt={attempt} selected={selection.selected} reason={selection.reason}")
        if selection.selected == "mps":
            _write_launcher_status(run_dir, command=command, state="running")
            return True
        time.sleep(0.25)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch EvoMotion training as a Python-first MPS process.")
    parser.add_argument("profile", help="Training profile: movement-v2-stability, movement-v2, or train.")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to the worker train command.")
    parser.add_argument("--run-root", default=os.environ.get("EVO_MOTION_RUN_ROOT"))
    parser.add_argument("--run-id", default=os.environ.get("EVO_MOTION_RUN_ID"))
    parser.add_argument("--hardware-profile", default=None)
    parser.add_argument("--hardware-preset", default=None)
    parser.add_argument("--mps-preflight-retries", type=int, default=int(os.environ.get("EVO_MOTION_MPS_LAUNCH_RETRIES", "20")))
    args = parser.parse_args(argv)

    run_root = Path(args.run_root).expanduser().resolve() if args.run_root else REPO_ROOT / "runs/neural_biped"
    run_id = args.run_id or f"{args.profile}-{_utc_stamp()}"
    run_dir = run_root / run_id
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    resume = _value_after("--resume-from", extra)
    if resume is not None:
        _set_or_append(extra, "--resume-from", str(Path(resume).resolve()))

    command = _profile_command(
        args.profile,
        run_dir,
        extra,
        hardware_profile=args.hardware_profile,
        hardware_preset=args.hardware_preset,
    )
    _prepare_run(run_dir, run_root, command)
    print(f"pythonfirst_started_at={_now_iso()}", flush=True)
    print(f"run_dir={run_dir}", flush=True)

    try:
        if not _preflight_mps(command, run_dir=run_dir, retries=max(1, args.mps_preflight_retries)):
            (run_dir / "exit_code").write_text("2\n", encoding="utf-8")
            _write_launcher_status(run_dir, command=command, state="failed", exit_code=2)
            _append_worker_log(run_dir, f"{_now_iso()} MPS preflight failed")
            return 2

        if args.hardware_profile:
            os.environ["EVO_MOTION_HARDWARE_PROFILE"] = args.hardware_profile
        if args.hardware_preset:
            os.environ["EVO_MOTION_HARDWARE_PRESET"] = args.hardware_preset

        _write_launcher_status(run_dir, command=command, state="importing_worker")
        _append_worker_log(run_dir, f"{_now_iso()} importing worker train command")
        from tools.evo_motion_trainer.worker.main import build_parser, command_train

        _write_launcher_status(run_dir, command=command, state="running")
        parsed = build_parser().parse_args(command)
        code = command_train(parsed)
        (run_dir / "exit_code").write_text(f"{code}\n", encoding="utf-8")
        print(f"pythonfirst_finished_at={_now_iso()} exit_code={code}", flush=True)
        return int(code)
    except BaseException as exc:
        exit_code = int(getattr(exc, "code", 1)) if isinstance(exc, SystemExit) else 1
        if exit_code == 0:
            exit_code = 1
        (run_dir / "exit_code").write_text(f"{exit_code}\n", encoding="utf-8")
        _write_launcher_status(run_dir, command=command, state="failed", exit_code=exit_code)
        details = "".join(traceback.format_exception(exc))
        _append_worker_log(run_dir, f"{_now_iso()} launcher failed exit_code={exit_code}\n{details}")
        print(details, file=sys.stderr, flush=True)
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
