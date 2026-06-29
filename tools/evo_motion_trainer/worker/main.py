from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from .config import (
    default_worker_config,
    load_workbench_settings,
    merge_workbench_overrides,
    movement_v2_stability_worker_config,
    movement_v2_worker_config,
    worker_config_from_workbench_settings,
)
from .campaigns import campaign_plan, campaign_plan_markdown
from .envs.biped_env import BipedEnvConfig, BipedMuJoCoEnv, run_minimal_mujoco_smoke
from .envs.mujoco_model_builder import MuJoCoModelBuilder
from .canonical_biped_config import load_canonical_biped_bridge, write_canonical_biped_bridge
from .schemas import (
    ACTION_OUTPUT_DIM,
    ACTION_SCHEMA_ID,
    OBS_INPUT_DIM,
    OBS_SCHEMA_ID,
    build_action_schema,
    build_observation_schema,
)
from .schemas.action_schema import validate_action_schema
from .schemas.obs_schema import validate_observation_schema


TERMINAL_TRAIN_STATES = {"completed", "failed", "stopped"}


def _dependency_status(module_name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(module_name)
    status: dict[str, Any] = {"module": module_name, "available": spec is not None}
    if spec is not None:
        try:
            status["version"] = metadata.version(module_name)
        except metadata.PackageNotFoundError:
            status["version"] = None
    return status


def _onnxruntime_status() -> dict[str, Any]:
    status = _dependency_status("onnxruntime")
    if not status["available"]:
        return status
    try:
        import onnxruntime as ort

        status["providers"] = ort.get_available_providers()
    except Exception as exc:
        status.update({"available": False, "error": str(exc)})
    return status


def _mujoco_status() -> dict[str, Any]:
    status = _dependency_status("mujoco")
    if not status["available"]:
        return status
    try:
        import mujoco

        status["version"] = getattr(mujoco, "__version__", status.get("version"))
    except Exception as exc:
        status.update({"available": False, "error": str(exc)})
    return status


def _torch_status() -> dict[str, Any]:
    status = _dependency_status("torch")
    if not status["available"]:
        return status
    try:
        import torch

        mps_available = False
        if hasattr(torch.backends, "mps"):
            for attempt in range(16):
                if getattr(torch.backends.mps, "is_built", lambda: False)():
                    try:
                        probe = torch.ones((1,), device="mps")
                        mps_available = float((probe + 1.0).cpu()[0]) == 2.0
                        if hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
                            torch.mps.synchronize()
                    except Exception:
                        mps_available = False
                    if mps_available:
                        break
                if attempt != 15:
                    time.sleep(0.15)

        status.update(
            {
                "version": torch.__version__,
                "mps_available": bool(mps_available),
                "cuda_available": bool(torch.cuda.is_available()),
            }
        )
    except Exception as exc:
        status.update({"available": False, "error": str(exc)})
    return status


def command_doctor(args: argparse.Namespace) -> int:
    from .hardware import detect_training_hardware_profile

    torch_status = _torch_status()
    hardware_profile = detect_training_hardware_profile()
    report = {
        "worker": "evo_motion_trainer",
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hardware_profile": hardware_profile.to_dict(),
        "obs_schema_id": OBS_SCHEMA_ID,
        "obs_input_dim": OBS_INPUT_DIM,
        "action_schema_id": ACTION_SCHEMA_ID,
        "action_output_dim": ACTION_OUTPUT_DIM,
        "dependencies": [
            torch_status,
            _mujoco_status(),
            _dependency_status("numpy"),
            _dependency_status("onnx"),
            _dependency_status("onnxscript"),
            _onnxruntime_status(),
        ],
        "notes": [
            "PyTorch MPS is the Apple local GPU training acceleration path when available.",
            "PyTorch does not train on the Apple Neural Engine.",
            "Real PPO locomotion training is available through the train/resume/eval/export commands.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.require_mps and not bool(torch_status.get("mps_available")):
        print("doctor failed: --require-mps requested but PyTorch MPS is unavailable", file=sys.stderr)
        return 3
    return 0


def command_campaign_plan(args: argparse.Namespace) -> int:
    if args.format == "markdown":
        print(campaign_plan_markdown())
    else:
        print(json.dumps(campaign_plan(), indent=2, sort_keys=True))
    return 0


def command_m5_benchmark(args: argparse.Namespace) -> int:
    from .benchmarks import run_m5_benchmark

    report = run_m5_benchmark(
        out_dir=args.out,
        iterations=args.iterations,
        batch_size=args.batch_size,
        env_steps=args.env_steps,
        include_mujoco=not args.no_mujoco,
        hardware_profile=args.hardware_profile,
        hardware_preset=args.hardware_preset,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def command_app_profile(args: argparse.Namespace) -> int:
    from .profiling import capture_app_profile

    report = capture_app_profile(
        run_dir=args.run_dir,
        out_dir=args.out,
        run_benchmark=args.benchmark,
        benchmark_iterations=args.iterations,
        benchmark_batch_size=args.batch_size,
        benchmark_env_steps=args.env_steps,
        include_mujoco=not args.no_mujoco,
        hardware_profile=args.hardware_profile,
        hardware_preset=args.hardware_preset,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def command_jax_rollout_smoke(args: argparse.Namespace) -> int:
    from .envs.brax_env import BraxBipedEnvConfig
    from .ppo_jax import PpoJaxConfig, run_ppo_jax_smoke

    metrics = run_ppo_jax_smoke(
        env_cfg=BraxBipedEnvConfig(parallel_envs=max(1, int(args.parallel_envs))),
        ppo_cfg=PpoJaxConfig(rollout_length=max(1, int(args.rollout_length))),
    )
    report = {
        "schema_id": "evo_motion_jax_mjx_rollout_smoke_v001",
        "backend": metrics.backend,
        "parallel_envs": int(args.parallel_envs),
        "rollout_length": int(args.rollout_length),
        "mean_reward": metrics.mean_reward,
        "mean_episode_length": metrics.mean_episode_length,
        "grad_norm": metrics.grad_norm,
        "deterministic_hash": metrics.last_rollout_hash,
    }
    print(json.dumps(report, sort_keys=True))
    return 0


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _worker_config_from_train_args(args: argparse.Namespace):
    if getattr(args, "movement_v2_stability", False) or getattr(args, "command", None) == "train-movement-v2-stability":
        base_config = movement_v2_stability_worker_config(default_worker_config())
    elif getattr(args, "movement_v2", False):
        base_config = movement_v2_worker_config(default_worker_config())
    else:
        base_config = default_worker_config()
    settings = load_workbench_settings(args.workbench_config)
    settings = merge_workbench_overrides(
        settings,
        {
            "hyperparameters": {
                "learningRate": args.learning_rate,
                "clipEpsilon": args.clip_epsilon,
                "entropyBonus": args.entropy_coef,
                "batchSize": args.minibatch_size,
                "rolloutCount": args.rollout_steps,
                "rolloutPolicyMode": getattr(args, "rollout_policy_mode", None),
                "parallelEnvs": getattr(args, "parallel_envs", None),
                "rolloutEnvInstances": getattr(args, "rollout_env_instances", None),
                "rolloutStepWorkers": getattr(args, "rollout_step_workers", None),
            },
            "reward": {
                "velocityTracking": args.reward_velocity_tracking,
                "uprightBalance": args.reward_upright_balance,
                "footSlipPenalty": args.reward_foot_slip_penalty,
                "energyPenalty": args.reward_energy_penalty,
                "combatConstraint": args.reward_combat_constraint,
            },
            "curriculum": {
                "level": args.curriculum_level,
                "episodeSeconds": args.episode_seconds,
                "promotionThreshold": args.promotion_threshold,
                "autoPromote": args.auto_promote,
                "gamepadSpeed": args.gamepad_speed,
                "commandedSpeed": args.commanded_speed,
                "crouchAmount": args.crouch_amount,
                "recoveryBias": args.recovery_bias,
                "fixedStage": getattr(args, "fixed_curriculum_stage", None),
                "allowGetUpRecovery": False if args.disable_get_up_recovery else None,
                "allowBackpedal": False if args.disable_backpedal else None,
                "allowStrafe": False if args.disable_strafe else None,
            },
            "terrain": {
                "profile": args.terrain_profile,
                "slope": args.terrain_slope,
                "roughness": args.terrain_roughness,
                "obstacleDensity": args.terrain_obstacle_density,
                "compliance": args.terrain_compliance,
                "outdoorTerrainWeight": args.outdoor_terrain_weight,
            },
            "randomization": {
                "enabled": args.randomization,
                "seed": args.randomization_seed,
                "massJitter": args.mass_jitter,
                "frictionJitter": args.friction_jitter,
                "impulseInterval": args.impulse_interval,
            },
        },
    )
    return worker_config_from_workbench_settings(settings, base=base_config)


def _process_command(pid: int | None) -> str | None:
    if pid is None or pid <= 0:
        return None
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.0,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    command = result.stdout.strip()
    return command or None


def _command_matches_run(command: str | None, run_path: Path) -> bool:
    if not command:
        return False
    if "pythonfirst_training_run.py" in command:
        workerish = True
    elif "tools.evo_motion_trainer.scripts.pythonfirst_training_run" in command:
        workerish = True
    elif "tools.evo_motion_trainer.worker.main" in command:
        workerish = any(
            token in command
            for token in (
                " train ",
                " train-movement-v2 ",
                " train-movement-v2-stability ",
                " resume ",
            )
        )
    else:
        workerish = False
    if not workerish:
        return False
    resolved = str(run_path.resolve())
    run_id = run_path.name
    return (
        resolved in command
        or str(run_path) in command
        or f"--run-id {run_id}" in command
        or f"--run-id={run_id}" in command
    )


def _matching_worker_process(run_path: Path) -> dict[str, Any] | None:
    needles = [str(run_path.resolve()), run_path.name]
    try:
        outputs: list[str] = []
        for needle in needles:
            result = subprocess.run(
                ["pgrep", "-fl", needle],
                check=False,
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            if result.returncode not in {0, 1}:
                return None
            outputs.append(result.stdout)
    except Exception:
        return None
    for line in "\n".join(outputs).splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        command = parts[1]
        if _command_matches_run(command, run_path):
            return {
                "pid": pid,
                "command": command,
                "matches_run": True,
                "running": True,
            }
    return None


def _status_file_is_recent(run_path: Path, *, max_age_seconds: float = 300.0) -> bool:
    try:
        return (time.time() - (run_path / "status.json").stat().st_mtime) <= max_age_seconds
    except OSError:
        return False


def _json_argument(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise ValueError("--payload-json must decode to an object")
    return decoded


def _json_file_argument(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    decoded = json.loads(Path(value).read_text(encoding="utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("--payload-file must contain a JSON object")
    return decoded


def _train_control_payload(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    payload.update(_json_file_argument(args.payload_file))
    payload.update(_json_argument(args.payload_json))
    vector = [args.x, args.y, args.z]
    if any(value is not None for value in vector):
        payload["vector"] = [float(value or 0.0) for value in vector]
    if args.magnitude is not None:
        payload["magnitude"] = float(args.magnitude)
    if args.label:
        payload["label"] = args.label
    if args.note:
        payload["note"] = args.note
    reward_weights = {
        "commanded_velocity_tracking": getattr(args, "reward_velocity_tracking", None),
        "uprightness": getattr(args, "reward_upright_balance", None),
        "foot_sliding": getattr(args, "reward_foot_slip_penalty", None),
        "excessive_energy": getattr(args, "reward_energy_penalty", None),
        "combat_constraint_maintenance": getattr(args, "reward_combat_constraint", None),
    }
    reward_weights = {key: float(value) for key, value in reward_weights.items() if value is not None}
    if reward_weights:
        existing = payload.get("weights") if isinstance(payload.get("weights"), dict) else {}
        payload["weights"] = {**existing, **reward_weights}
    return payload


def _enrich_train_status(report: dict[str, Any], run_dir: str | Path) -> dict[str, Any]:
    run_path = Path(run_dir)
    status = report.get("status") if isinstance(report.get("status"), dict) else {}
    train_report = _read_json_file(run_path / "train_report.json")
    exit_code = _read_int_file(run_path / "exit_code")
    file_pid = _read_int_file(run_path / "pid")
    pid_command = _process_command(file_pid)
    process = _matching_worker_process(run_path)
    if process is None and _command_matches_run(pid_command, run_path):
        process = {
            "pid": file_pid,
            "command": pid_command,
            "matches_run": True,
            "running": True,
        }
    state = str(status.get("state") or train_report.get("state") or "missing")
    if (
        process is None
        and file_pid is not None
        and exit_code is None
        and state == "running"
        and _status_file_is_recent(run_path)
    ):
        process = {
            "pid": file_pid,
            "command": pid_command,
            "matches_run": bool(pid_command and _command_matches_run(pid_command, run_path)),
            "running": True,
            "source": "fresh_status_pid",
        }
    active_pid = int(process["pid"]) if process and process.get("pid") is not None else None
    if exit_code is not None and state in {"running", "initializing", "unknown", "missing"}:
        state = "completed" if exit_code == 0 else "failed"
    if train_report.get("state") in {"completed", "stopped"}:
        state = str(train_report["state"])
    if process is not None:
        state = "running"
    enriched = dict(report)
    enriched["state"] = state
    enriched["exit_code"] = exit_code
    enriched["pid"] = active_pid
    enriched["stale_pid"] = file_pid if file_pid is not None and file_pid != active_pid else None
    enriched["process"] = process or {
        "pid": file_pid,
        "command": pid_command,
        "matches_run": False,
        "running": False,
        "terminal_state": state in TERMINAL_TRAIN_STATES,
    }
    enriched["train_report"] = train_report or None
    return enriched


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _read_int_file(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def command_write_schemas(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_schema = build_observation_schema()
    action_schema = build_action_schema()
    validate_observation_schema(obs_schema)
    validate_action_schema(action_schema)
    _write_json(out_dir / "obs_schema.json", obs_schema)
    _write_json(out_dir / "action_schema.json", action_schema)
    print(f"Wrote schemas to {out_dir}")
    print(f"  {OBS_SCHEMA_ID}: input_dim={OBS_INPUT_DIM}")
    print(f"  {ACTION_SCHEMA_ID}: output_dim={ACTION_OUTPUT_DIM}")
    return 0


def command_write_mujoco_model(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bridge = load_canonical_biped_bridge(args.biped_config)
    builder = MuJoCoModelBuilder()
    xml = builder.build_biped_xml(bridge)
    out_path.write_text(xml, encoding="utf-8")
    print(f"Wrote canonical biped MuJoCo model to {out_path}")
    print(f"  mujoco_sha256={builder.biped_hash(bridge)}")
    print(f"  canonical_biped_sha256={bridge.sha256}")
    print(f"  asset_uri={bridge.asset_uri}")
    return 0


def command_write_biped_config(args: argparse.Namespace) -> int:
    bridge = load_canonical_biped_bridge(args.source)
    out_path = write_canonical_biped_bridge(args.out, bridge)
    print(f"Wrote canonical biped config to {out_path}")
    print(f"  schema_id={bridge.schema_id}")
    print(f"  sha256={bridge.sha256}")
    print(f"  asset_uri={bridge.asset_uri}")
    return 0


def command_mujoco_smoke(args: argparse.Namespace) -> int:
    try:
        report = run_minimal_mujoco_smoke(require_mujoco=args.require)
    except Exception as exc:
        print(f"mujoco-smoke failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("available") else (2 if args.require else 0)


def command_smoke(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    obs_schema = build_observation_schema()
    action_schema = build_action_schema()
    validate_observation_schema(obs_schema)
    validate_action_schema(action_schema)
    _write_json(out_dir / "obs_schema.json", obs_schema)
    _write_json(out_dir / "action_schema.json", action_schema)

    try:
        placeholder_env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=False))
        placeholder_obs = placeholder_env.reset()
        _, _, _, placeholder_info = placeholder_env.step([0.0] * ACTION_OUTPUT_DIM)
        placeholder_report = {
            "available": True,
            "observation_dim": len(placeholder_obs),
            "step_info": placeholder_info,
        }
    except Exception as exc:
        placeholder_obs = [0.0] * OBS_INPUT_DIM
        placeholder_report = {
            "available": False,
            "observation_dim": len(placeholder_obs),
            "reason": str(exc),
        }
    try:
        mujoco_report = run_minimal_mujoco_smoke(require_mujoco=args.require_mujoco)
    except Exception as exc:
        mujoco_report = {"available": False, "skipped": False, "reason": str(exc)}

    export_report: dict[str, Any] = {"requested": False}
    if args.export_dummy:
        from .policies.actor_critic import DependencyError
        from .policies.export_onnx import export_dummy_policy_bundle

        export_dir = out_dir / "BipedLocomotionPolicy_v001"
        try:
            result = export_dummy_policy_bundle(
                export_dir,
                validate=args.validate_export,
                config=default_worker_config(),
            )
            export_report = {
                "requested": True,
                "bundle_dir": str(result.bundle_dir),
                "policy_path": str(result.policy_path),
                "validation": result.validation_report,
            }
        except DependencyError as exc:
            export_report = {"requested": True, "passed": False, "reason": str(exc)}

    export_ok = (
        not args.export_dummy
        or (
            "validation" in export_report
            and (not args.validate_export or bool(export_report["validation"].get("passed")))
        )
    )
    report = {
        "schema_id": "evo_motion_worker_smoke_v001",
        "passed": bool(
            len(placeholder_obs) == OBS_INPUT_DIM
            and (mujoco_report.get("available") or not args.require_mujoco)
            and export_ok
        ),
        "output_dir": str(out_dir),
        "placeholder_env": placeholder_report,
        "mujoco": mujoco_report,
        "export": export_report,
    }
    _write_json(out_dir / "smoke_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def command_export_dummy(args: argparse.Namespace) -> int:
    from .policies.actor_critic import DependencyError
    from .policies.export_onnx import export_dummy_policy_bundle

    config = default_worker_config()
    try:
        result = export_dummy_policy_bundle(args.out, validate=args.validate, config=config)
    except DependencyError as exc:
        print(f"export-dummy failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"export-dummy failed unexpectedly: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote dummy policy bundle to {result.bundle_dir}")
    print(f"  policy: {result.policy_path}")
    print(
        "  validation: "
        f"validated={result.validation_report.get('validated')} "
        f"passed={result.validation_report.get('passed')} "
        f"reason={result.validation_report.get('reason')}"
    )
    if args.validate and not result.validation_report.get("passed"):
        return 3
    return 0


def command_train_smoke(args: argparse.Namespace) -> int:
    from .policies.actor_critic import DependencyError
    from .trainer import run_train_smoke

    try:
        report = run_train_smoke(include_mujoco=args.mujoco)
    except DependencyError as exc:
        print(f"train-smoke failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"train-smoke failed unexpectedly: {exc}", file=sys.stderr)
        return 1

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(out_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


def command_train(args: argparse.Namespace) -> int:
    from .policies.actor_critic import DependencyError
    from .trainer import AcceptanceGateConfig, train_locomotion

    try:
        config = _worker_config_from_train_args(args)
        movement_v2_stability = bool(
            getattr(args, "movement_v2_stability", False)
            or getattr(args, "command", None) == "train-movement-v2-stability"
        )
        min_episode_length_mean = getattr(args, "acceptance_min_episode_length", None)
        max_terminal_fall_rate = getattr(args, "acceptance_max_terminal_fall_rate", None)
        if movement_v2_stability:
            min_episode_length_mean = 240.0 if min_episode_length_mean is None else min_episode_length_mean
            max_terminal_fall_rate = 0.60 if max_terminal_fall_rate is None else max_terminal_fall_rate
        gate = AcceptanceGateConfig(
            enabled=bool(args.acceptance_gate),
            min_updates=max(1, int(args.acceptance_min_updates)),
            max_approx_kl=float(args.acceptance_max_approx_kl),
            max_clip_fraction=float(args.acceptance_max_clip_fraction),
            max_grad_norm=float(args.acceptance_max_grad_norm),
            max_fall_rate=float(args.acceptance_max_fall_rate),
            min_episode_length_mean=min_episode_length_mean,
            max_terminal_fall_rate=max_terminal_fall_rate,
            min_return_trend=args.acceptance_min_return_trend,
        )
        report = train_locomotion(
            run_dir=args.run_dir,
            config=config,
            total_steps=args.total_steps,
            rollout_steps=args.rollout_steps,
            seed=args.seed,
            device_preference=args.device,
            require_mps=not args.allow_cpu,
            allow_cpu=args.allow_cpu,
            export_at_end=args.export_at_end,
            stream_frames=not args.no_stream_frames,
            frame_sample_interval=args.frame_sample_interval,
            status_interval_steps=args.status_interval_steps,
            control_poll_interval_steps=args.control_poll_interval_steps,
            checkpoint_interval_updates=args.checkpoint_interval_updates,
            acceptance_gate=gate,
            eval_stages_at_end=bool(args.eval_stages_at_end),
            eval_episodes_per_stage=int(args.eval_episodes_per_stage),
            resume_from=getattr(args, "resume_from", None),
        )
    except DependencyError as exc:
        print(f"train failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"train failed unexpectedly: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


def command_resume(args: argparse.Namespace) -> int:
    from .policies.actor_critic import DependencyError
    from .trainer import resume_locomotion

    try:
        report = resume_locomotion(
            run_dir=args.run_dir,
            additional_steps=args.additional_steps,
            allow_cpu=args.allow_cpu,
            require_mps=not args.allow_cpu,
        )
    except DependencyError as exc:
        print(f"resume failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"resume failed unexpectedly: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


def command_eval(args: argparse.Namespace) -> int:
    from .trainer import evaluate_policy

    try:
        report = evaluate_policy(
            checkpoint_path=args.checkpoint,
            episodes=args.episodes,
            allow_cpu=True,
        )
    except Exception as exc:
        print(f"eval failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


def command_eval_stages(args: argparse.Namespace) -> int:
    from .trainer import evaluate_policy_by_stage

    stages = None
    if args.stages:
        stages = [int(part.strip()) for part in args.stages.split(",") if part.strip()]
    try:
        report = evaluate_policy_by_stage(
            checkpoint_path=args.checkpoint,
            episodes_per_stage=args.episodes_per_stage,
            stages=stages,
            allow_cpu=True,
            movement_v2=bool(args.movement_v2),
        )
    except Exception as exc:
        print(f"eval-stages failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


def command_promote_stage_checkpoint(args: argparse.Namespace) -> int:
    from .trainer import promote_stage_checkpoint

    stages = None
    if args.stages:
        stages = [int(part.strip()) for part in args.stages.split(",") if part.strip()]
    try:
        report = promote_stage_checkpoint(
            run_dir=args.run_dir,
            episodes_per_stage=args.episodes_per_stage,
            stages=stages,
            candidate_limit=args.candidate_limit,
            allow_cpu=True,
        )
    except Exception as exc:
        print(f"promote-stage-checkpoint failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("promoted_passed") else 1


def command_export(args: argparse.Namespace) -> int:
    from .policies.actor_critic import DependencyError
    from .trainer import export_policy_from_run

    try:
        result = export_policy_from_run(
            run_dir=args.run_dir,
            out_dir=args.out,
            checkpoint_path=args.checkpoint,
            validate=args.validate,
        )
    except DependencyError as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"export failed unexpectedly: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote trained policy bundle to {result.bundle_dir}")
    print(f"  policy: {result.policy_path}")
    print(
        "  validation: "
        f"validated={result.validation_report.get('validated')} "
        f"passed={result.validation_report.get('passed')} "
        f"reason={result.validation_report.get('reason')}"
    )
    if args.validate and not result.validation_report.get("passed"):
        return 3
    return 0


def command_validate_export(args: argparse.Namespace) -> int:
    from .policies.export_onnx import validate_policy_onnx
    from .policies.actor_critic import build_actor_critic, require_torch
    from .checkpointing import load_training_checkpoint

    config = default_worker_config()
    if not args.checkpoint:
        report_path = Path(args.bundle_dir) / "validation_report.json"
        if not report_path.exists():
            print("validate-export failed: --checkpoint is required when no validation_report.json exists", file=sys.stderr)
            return 2
        report = json.loads(report_path.read_text(encoding="utf-8"))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report.get("passed") else 3
    torch_module = require_torch()
    model = build_actor_critic(
        input_dim=config.training.input_dim,
        output_dim=config.training.output_dim,
        hidden_dim=config.training.hidden_dim,
        actor_layers=tuple(config.training.actor_layers),
        critic_layers=tuple(config.training.critic_layers),
    )
    load_training_checkpoint(args.checkpoint, torch_module=torch_module, model=model, optimizer=None, map_location="cpu")
    model.eval()
    dummy = torch_module.linspace(-0.5, 0.5, steps=4 * config.training.input_dim, dtype=torch_module.float32).reshape(4, config.training.input_dim)
    with torch_module.no_grad():
        pytorch_output = model.actor_module()(dummy)
    report = validate_policy_onnx(Path(args.bundle_dir) / "policy.onnx", pytorch_output, dummy, config)
    _write_json(Path(args.bundle_dir) / "validation_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 3


def command_train_status(args: argparse.Namespace) -> int:
    from .trainer import train_status

    report = _enrich_train_status(train_status(args.run_dir), args.run_dir)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("exists") else 2


def command_train_control(args: argparse.Namespace) -> int:
    from .ipc.server import write_training_control

    try:
        report = write_training_control(args.run_dir, args.command, payload=_train_control_payload(args))
    except Exception as exc:
        print(f"train-control failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def command_frame_smoke(args: argparse.Namespace) -> int:
    from .ipc.server import make_visualizer_frame_smoke

    try:
        report = make_visualizer_frame_smoke()
    except Exception as exc:
        print(f"frame-smoke failed: {exc}", file=sys.stderr)
        return 2
    if not args.include_frame:
        report = {key: value for key, value in report.items() if key != "frame"}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


def command_stream_frames(args: argparse.Namespace) -> int:
    from .ipc.server import VisualizerStreamConfig, run_visualizer_frame_stream

    try:
        report = run_visualizer_frame_stream(
            VisualizerStreamConfig(
                host=args.host,
                port=args.port,
                hz=args.hz,
                max_frames=args.max_frames,
            )
        )
    except Exception as exc:
        print(f"stream-frames failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def command_stream_run_frames(args: argparse.Namespace) -> int:
    from .ipc.server import TrainingRunFrameStreamConfig, run_training_run_frame_stream

    try:
        report = run_training_run_frame_stream(
            TrainingRunFrameStreamConfig(
                run_dir=args.run_dir,
                host=args.host,
                port=args.port,
                poll_seconds=args.poll_seconds,
                max_frames=args.max_frames,
                send_latest_first=not args.no_latest_first,
                tail_existing=args.tail_live,
            )
        )
    except Exception as exc:
        print(f"stream-run-frames failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.evo_motion_trainer.worker.main",
        description="Neural Biped Trainer headless training/export worker.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Report local worker dependency status.")
    doctor.add_argument("--require-mps", action="store_true", help="Fail unless PyTorch MPS is available.")
    doctor.set_defaults(func=command_doctor)

    schemas = sub.add_parser("write-schemas", help="Write observation/action schema JSON files.")
    schemas.add_argument("--out", required=True, help="Output directory.")
    schemas.set_defaults(func=command_write_schemas)

    campaign = sub.add_parser("campaign-plan", help="Print the staged neural biped movement training campaign.")
    campaign.add_argument("--format", choices=["json", "markdown"], default="json", help="Output format.")
    campaign.set_defaults(func=command_campaign_plan)

    benchmark = sub.add_parser("m5-benchmark", help="Write a non-promoting local M5 throughput probe.")
    benchmark.add_argument("--out", default="runs/neural_biped/benchmarks", help="Output benchmark report directory.")
    benchmark.add_argument("--iterations", type=int, default=5, help="Number of timing samples per probe.")
    benchmark.add_argument("--batch-size", type=int, default=4, help="Tiny policy-probe batch size.")
    benchmark.add_argument("--env-steps", type=int, default=8, help="MuJoCo env steps per env-step timing sample.")
    benchmark.add_argument("--no-mujoco", action="store_true", help="Skip live MuJoCo env-step timing.")
    benchmark.add_argument("--hardware-profile", default=None, help="Override detected Apple Silicon profile, e.g. m5_mbp.")
    benchmark.add_argument("--hardware-preset", default=None, help="Override benchmark preset, e.g. m5_throughput.")
    benchmark.set_defaults(func=command_m5_benchmark)

    app_profile = sub.add_parser("app-profile", help="Write the Neural Biped Trainer app-readable perf profile JSON.")
    app_profile.add_argument("--run-dir", required=True, help="Run artifact directory to summarize.")
    app_profile.add_argument("--out", default="runs/neural_biped/profiles", help="Output profile summary directory.")
    app_profile.add_argument("--benchmark", action="store_true", help="Also capture a non-promoting Apple Silicon benchmark.")
    app_profile.add_argument("--iterations", type=int, default=3, help="Benchmark timing samples when --benchmark is set.")
    app_profile.add_argument("--batch-size", type=int, default=8, help="Benchmark policy batch size when --benchmark is set.")
    app_profile.add_argument("--env-steps", type=int, default=4, help="MuJoCo env steps per env-step timing sample.")
    app_profile.add_argument("--no-mujoco", action="store_true", help="Skip live MuJoCo env-step timing.")
    app_profile.add_argument("--hardware-profile", default=None, help="Override detected Apple Silicon profile, e.g. m5_mbp.")
    app_profile.add_argument("--hardware-preset", default=None, help="Override benchmark preset, e.g. m5_throughput.")
    app_profile.set_defaults(func=command_app_profile)

    jax_smoke = sub.add_parser("jax-rollout-smoke", help="Run the dependency-light JAX/MJX rollout seam smoke.")
    jax_smoke.add_argument("--parallel-envs", type=int, default=2, help="Parallel rollout env count for the seam smoke.")
    jax_smoke.add_argument("--rollout-length", type=int, default=4, help="Rollout length for the seam smoke.")
    jax_smoke.set_defaults(func=command_jax_rollout_smoke)

    export = sub.add_parser("export-dummy", help="Export a dummy actor-only ONNX policy bundle.")
    export.add_argument("--out", required=True, help="Output bundle directory.")
    export.add_argument("--validate", action="store_true", help="Validate ONNX output against PyTorch.")
    export.set_defaults(func=command_export_dummy)

    train_smoke = sub.add_parser("train-smoke", help="Run one tiny actor-critic optimization step.")
    train_smoke.add_argument("--out", help="Optional JSON report path.")
    train_smoke.add_argument("--mujoco", action="store_true", help="Also require and step the MuJoCo smoke env.")
    train_smoke.set_defaults(func=command_train_smoke)

    train = sub.add_parser("train", help="Run real PPO locomotion training.")
    train.add_argument("--run-dir", required=True, help="Run artifact directory.")
    train.add_argument("--workbench-config", help="JSON settings exported by Neural Biped Trainer.")
    train.add_argument("--total-steps", type=int, default=8192, help="Total environment steps to train.")
    train.add_argument("--rollout-steps", type=int, default=None, help="Override rollout steps per PPO update.")
    train.add_argument("--seed", type=int, default=None, help="Override training seed.")
    train.add_argument("--learning-rate", type=float, default=None, help="Override PPO optimizer learning rate.")
    train.add_argument("--clip-epsilon", type=float, default=None, help="Override PPO clipping epsilon.")
    train.add_argument("--entropy-coef", type=float, default=None, help="Override PPO entropy coefficient.")
    train.add_argument("--minibatch-size", type=int, default=None, help="Override PPO minibatch size.")
    train.add_argument("--rollout-policy-mode", choices=["auto", "cpu_rollout_policy", "mps_per_step"], default=None, help="Policy placement hint for rollout inference.")
    train.add_argument("--parallel-envs", type=int, default=None, help="Planned parallel rollout env count for metadata/experimental backends.")
    train.add_argument("--rollout-env-instances", type=int, default=None, help="Real MuJoCo env instances to step per PPO rollout tick.")
    train.add_argument("--rollout-step-workers", type=int, default=None, help="Thread workers for stepping real MuJoCo rollout env instances.")
    train.add_argument("--reward-velocity-tracking", type=float, default=None, help="Workbench velocity reward weight.")
    train.add_argument("--reward-upright-balance", type=float, default=None, help="Workbench upright reward weight.")
    train.add_argument("--reward-foot-slip-penalty", type=float, default=None, help="Workbench foot-slip penalty magnitude.")
    train.add_argument("--reward-energy-penalty", type=float, default=None, help="Workbench energy penalty magnitude.")
    train.add_argument("--reward-combat-constraint", type=float, default=None, help="Workbench combat constraint reward weight.")
    train.add_argument("--curriculum-level", type=int, default=None, help="Workbench curriculum level.")
    train.add_argument("--episode-seconds", type=float, default=None, help="Workbench rollout episode seconds target.")
    train.add_argument("--promotion-threshold", type=float, default=None, help="Workbench curriculum promotion threshold.")
    train.add_argument("--auto-promote", action=argparse.BooleanOptionalAction, default=None, help="Enable or disable curriculum auto-promotion.")
    train.add_argument("--gamepad-speed", choices=["idle", "walk", "jog", "sprint"], default=None, help="Workbench gamepad speed tier.")
    train.add_argument("--commanded-speed", type=float, default=None, help="Workbench commanded speed in m/s.")
    train.add_argument("--crouch-amount", type=float, default=None, help="Workbench crouch conditioning amount.")
    train.add_argument("--recovery-bias", type=float, default=None, help="Workbench recovery curriculum bias.")
    train.add_argument("--fixed-curriculum-stage", type=int, default=None, help="Force training episodes to one curriculum stage, for corrective isolation runs.")
    train.add_argument("--disable-get-up-recovery", action="store_true", help="Disable get-up recovery curriculum stages.")
    train.add_argument("--disable-backpedal", action="store_true", help="Disable backpedal commands in workbench curriculum metadata.")
    train.add_argument("--disable-strafe", action="store_true", help="Disable strafe commands in workbench curriculum metadata.")
    train.add_argument("--terrain-profile", default=None, help="Outdoor terrain profile: flat, slopes, rubble, outdoor_mixed, obstacle_course.")
    train.add_argument("--terrain-slope", type=float, default=None, help="Workbench terrain slope intensity.")
    train.add_argument("--terrain-roughness", type=float, default=None, help="Workbench terrain roughness intensity.")
    train.add_argument("--terrain-obstacle-density", type=float, default=None, help="Workbench small step/ledge density.")
    train.add_argument("--terrain-compliance", type=float, default=None, help="Workbench terrain/contact compliance hint.")
    train.add_argument("--outdoor-terrain-weight", type=float, default=None, help="Weight for outdoor terrain sampling in Movement v2.")
    train.add_argument("--randomization", action=argparse.BooleanOptionalAction, default=None, help="Enable or disable domain randomization metadata.")
    train.add_argument("--randomization-seed", type=int, default=None, help="Workbench domain-randomization seed.")
    train.add_argument("--mass-jitter", type=float, default=None, help="Workbench mass jitter fraction.")
    train.add_argument("--friction-jitter", type=float, default=None, help="Workbench friction jitter fraction.")
    train.add_argument("--impulse-interval", type=float, default=None, help="Workbench impulse interval in seconds.")
    train.add_argument("--device", default=None, choices=["mps", "cpu", "auto", "mps_if_available_else_cpu"], help="Torch device preference.")
    train.add_argument("--allow-cpu", action="store_true", help="Allow slow CPU training if MPS is unavailable.")
    train.add_argument("--export-at-end", action="store_true", help="Export and validate ONNX after training completes.")
    train.add_argument("--no-stream-frames", action="store_true", help="Disable rollout frame JSONL/latest-frame artifacts.")
    train.add_argument("--frame-sample-interval", type=int, default=4, help="Write every Nth PPO rollout frame.")
    train.add_argument("--status-interval-steps", type=int, default=16, help="Refresh status.json every N environment steps.")
    train.add_argument("--control-poll-interval-steps", type=int, default=1, help="Poll control.json every N environment steps.")
    train.add_argument("--checkpoint-interval-updates", type=int, default=1, help="Write routine checkpoints every N PPO updates; best/snapshot/final checkpoints still write immediately.")
    train.add_argument("--acceptance-gate", action="store_true", help="Enable medium-run PPO acceptance checks.")
    train.add_argument("--acceptance-min-updates", type=int, default=2, help="Minimum PPO updates before acceptance is evaluated.")
    train.add_argument("--acceptance-max-approx-kl", type=float, default=0.25, help="Maximum accepted PPO approximate KL.")
    train.add_argument("--acceptance-max-clip-fraction", type=float, default=0.80, help="Maximum accepted PPO clipping fraction.")
    train.add_argument("--acceptance-max-grad-norm", type=float, default=100.0, help="Maximum accepted gradient norm.")
    train.add_argument("--acceptance-max-fall-rate", type=float, default=1.0, help="Maximum accepted rollout fall rate.")
    train.add_argument("--acceptance-min-episode-length", type=float, default=None, help="Optional minimum accepted mean episode length.")
    train.add_argument("--acceptance-max-terminal-fall-rate", type=float, default=None, help="Optional maximum accepted terminal-fall rate among completed rollout episodes.")
    train.add_argument("--acceptance-min-return-trend", type=float, default=None, help="Optional minimum return trend across the run.")
    train.add_argument("--movement-v2", action="store_true", help="Use the BipedMovementPolicy_v002 modular movement campaign preset.")
    train.add_argument("--movement-v2-stability", action="store_true", help="Use the corrective Movement v2 stages 0-3 stability preset.")
    train.add_argument("--resume-from", help="Warm-start training from an existing checkpoint.")
    train.add_argument("--eval-stages-at-end", action="store_true", help="Run deterministic per-stage eval after training.")
    train.add_argument("--eval-episodes-per-stage", type=int, default=2, help="Episodes per stage for --eval-stages-at-end.")
    train.set_defaults(func=command_train)

    movement_v2 = sub.add_parser(
        "train-movement-v2",
        aliases=["train-movement-v2-stability"],
        help="Run the modular BipedMovementPolicy_v002 movement campaign.",
    )
    movement_v2.add_argument("--run-dir", required=True, help="Run artifact directory.")
    movement_v2.add_argument("--workbench-config", help="JSON settings exported by Neural Biped Trainer.")
    movement_v2.add_argument("--total-steps", type=int, default=65_536, help="Total environment steps to train.")
    movement_v2.add_argument("--rollout-steps", type=int, default=None, help="Override rollout steps per PPO update.")
    movement_v2.add_argument("--seed", type=int, default=None, help="Override training seed.")
    movement_v2.add_argument("--resume-from", help="Warm-start Movement v2 from an existing checkpoint.")
    movement_v2.add_argument("--learning-rate", type=float, default=None, help="Override PPO optimizer learning rate.")
    movement_v2.add_argument("--clip-epsilon", type=float, default=None, help="Override PPO clipping epsilon.")
    movement_v2.add_argument("--entropy-coef", type=float, default=None, help="Override PPO entropy coefficient.")
    movement_v2.add_argument("--minibatch-size", type=int, default=None, help="Override PPO minibatch size.")
    movement_v2.add_argument("--rollout-policy-mode", choices=["auto", "cpu_rollout_policy", "mps_per_step"], default=None, help="Policy placement hint for rollout inference.")
    movement_v2.add_argument("--parallel-envs", type=int, default=None, help="Planned parallel rollout env count for metadata/experimental backends.")
    movement_v2.add_argument("--rollout-env-instances", type=int, default=None, help="Real MuJoCo env instances to step per PPO rollout tick.")
    movement_v2.add_argument("--rollout-step-workers", type=int, default=None, help="Thread workers for stepping real MuJoCo rollout env instances.")
    movement_v2.add_argument("--reward-velocity-tracking", type=float, default=None, help="Workbench velocity reward weight.")
    movement_v2.add_argument("--reward-upright-balance", type=float, default=None, help="Workbench upright reward weight.")
    movement_v2.add_argument("--reward-foot-slip-penalty", type=float, default=None, help="Workbench foot-slip penalty magnitude.")
    movement_v2.add_argument("--reward-energy-penalty", type=float, default=None, help="Workbench energy penalty magnitude.")
    movement_v2.add_argument("--reward-combat-constraint", type=float, default=None, help="Workbench combat constraint reward weight.")
    movement_v2.add_argument("--curriculum-level", type=int, default=None, help="Highest enabled movement curriculum stage.")
    movement_v2.add_argument("--episode-seconds", type=float, default=None, help="Workbench rollout episode seconds target.")
    movement_v2.add_argument("--promotion-threshold", type=float, default=None, help="Workbench curriculum promotion threshold.")
    movement_v2.add_argument("--auto-promote", action=argparse.BooleanOptionalAction, default=None, help="Enable or disable curriculum auto-promotion.")
    movement_v2.add_argument("--gamepad-speed", choices=["idle", "walk", "jog", "sprint"], default=None, help="Workbench gamepad speed tier.")
    movement_v2.add_argument("--commanded-speed", type=float, default=None, help="Workbench commanded speed in m/s.")
    movement_v2.add_argument("--crouch-amount", type=float, default=None, help="Workbench crouch conditioning amount.")
    movement_v2.add_argument("--recovery-bias", type=float, default=None, help="Workbench recovery curriculum bias.")
    movement_v2.add_argument("--fixed-curriculum-stage", type=int, default=None, help="Force Movement v2 training episodes to one curriculum stage, for corrective isolation runs.")
    movement_v2.add_argument("--disable-get-up-recovery", action="store_true", help="Disable get-up recovery curriculum stages.")
    movement_v2.add_argument("--disable-backpedal", action="store_true", help="Disable backpedal commands in workbench curriculum metadata.")
    movement_v2.add_argument("--disable-strafe", action="store_true", help="Disable strafe commands in workbench curriculum metadata.")
    movement_v2.add_argument("--terrain-profile", default=None, help="Outdoor terrain profile.")
    movement_v2.add_argument("--terrain-slope", type=float, default=None, help="Terrain slope intensity.")
    movement_v2.add_argument("--terrain-roughness", type=float, default=None, help="Terrain roughness intensity.")
    movement_v2.add_argument("--terrain-obstacle-density", type=float, default=None, help="Small step/ledge density.")
    movement_v2.add_argument("--terrain-compliance", type=float, default=None, help="Terrain/contact compliance hint.")
    movement_v2.add_argument("--outdoor-terrain-weight", type=float, default=None, help="Outdoor terrain sampling weight.")
    movement_v2.add_argument("--randomization", action=argparse.BooleanOptionalAction, default=None, help="Enable or disable domain randomization metadata.")
    movement_v2.add_argument("--randomization-seed", type=int, default=None, help="Workbench domain-randomization seed.")
    movement_v2.add_argument("--mass-jitter", type=float, default=None, help="Workbench mass jitter fraction.")
    movement_v2.add_argument("--friction-jitter", type=float, default=None, help="Workbench friction jitter fraction.")
    movement_v2.add_argument("--impulse-interval", type=float, default=None, help="Workbench impulse interval in seconds.")
    movement_v2.add_argument("--device", default=None, choices=["mps", "cpu", "auto", "mps_if_available_else_cpu"], help="Torch device preference.")
    movement_v2.add_argument("--allow-cpu", action="store_true", help="Allow slow CPU training if MPS is unavailable.")
    movement_v2.add_argument("--export-at-end", action=argparse.BooleanOptionalAction, default=True, help="Export and validate ONNX after training completes.")
    movement_v2.add_argument("--no-stream-frames", action="store_true", help="Disable rollout frame JSONL/latest-frame artifacts.")
    movement_v2.add_argument("--frame-sample-interval", type=int, default=4, help="Write every Nth PPO rollout frame.")
    movement_v2.add_argument("--status-interval-steps", type=int, default=16, help="Refresh status.json every N environment steps.")
    movement_v2.add_argument("--control-poll-interval-steps", type=int, default=1, help="Poll control.json every N environment steps.")
    movement_v2.add_argument("--checkpoint-interval-updates", type=int, default=1, help="Write routine checkpoints every N PPO updates; best/snapshot/final checkpoints still write immediately.")
    movement_v2.add_argument("--acceptance-gate", action=argparse.BooleanOptionalAction, default=True, help="Enable medium-run PPO acceptance checks.")
    movement_v2.add_argument("--acceptance-min-updates", type=int, default=2, help="Minimum PPO updates before acceptance is evaluated.")
    movement_v2.add_argument("--acceptance-max-approx-kl", type=float, default=0.35, help="Maximum accepted PPO approximate KL.")
    movement_v2.add_argument("--acceptance-max-clip-fraction", type=float, default=0.90, help="Maximum accepted PPO clipping fraction.")
    movement_v2.add_argument("--acceptance-max-grad-norm", type=float, default=400.0, help="Maximum accepted gradient norm.")
    movement_v2.add_argument("--acceptance-max-fall-rate", type=float, default=1.0, help="Maximum accepted rollout fall rate.")
    movement_v2.add_argument("--acceptance-min-episode-length", type=float, default=None, help="Optional minimum accepted mean episode length.")
    movement_v2.add_argument("--acceptance-max-terminal-fall-rate", type=float, default=None, help="Optional maximum accepted terminal-fall rate among completed rollout episodes.")
    movement_v2.add_argument("--acceptance-min-return-trend", type=float, default=None, help="Optional minimum return trend across the run.")
    movement_v2.add_argument("--movement-v2-stability", action="store_true", help=argparse.SUPPRESS)
    movement_v2.add_argument("--eval-stages-at-end", action=argparse.BooleanOptionalAction, default=True, help="Run deterministic per-stage eval after training.")
    movement_v2.add_argument("--eval-episodes-per-stage", type=int, default=2, help="Episodes per stage for --eval-stages-at-end.")
    movement_v2.set_defaults(func=command_train, movement_v2=True)

    resume = sub.add_parser("resume", help="Resume PPO locomotion training from latest checkpoint.")
    resume.add_argument("--run-dir", required=True, help="Existing run artifact directory.")
    resume.add_argument("--additional-steps", type=int, default=8192, help="Additional environment steps.")
    resume.add_argument("--allow-cpu", action="store_true", help="Allow CPU resume if MPS is unavailable.")
    resume.set_defaults(func=command_resume)

    eval_cmd = sub.add_parser("eval", help="Evaluate a trained checkpoint deterministically.")
    eval_cmd.add_argument("--checkpoint", required=True, help="Checkpoint .pt path.")
    eval_cmd.add_argument("--episodes", type=int, default=3, help="Evaluation episodes.")
    eval_cmd.set_defaults(func=command_eval)

    eval_stages = sub.add_parser("eval-stages", help="Evaluate a checkpoint by movement curriculum stage.")
    eval_stages.add_argument("--checkpoint", required=True, help="Checkpoint .pt path.")
    eval_stages.add_argument("--episodes-per-stage", type=int, default=2, help="Evaluation episodes per stage.")
    eval_stages.add_argument("--stages", help="Comma-separated stage indices; defaults to 0-9.")
    eval_stages.add_argument("--movement-v2", action="store_true", help="Use Movement v2 export/curriculum config.")
    eval_stages.set_defaults(func=command_eval_stages)

    promote_stage = sub.add_parser("promote-stage-checkpoint", help="Promote the most stable deterministic checkpoint for export/resume.")
    promote_stage.add_argument("--run-dir", required=True, help="Run artifact directory.")
    promote_stage.add_argument("--episodes-per-stage", type=int, default=2, help="Evaluation episodes per stage.")
    promote_stage.add_argument("--stages", help="Comma-separated stage indices; defaults to enabled stages from the run config.")
    promote_stage.add_argument("--candidate-limit", type=int, default=12, help="Maximum ranked checkpoint_step candidates to sweep.")
    promote_stage.set_defaults(func=command_promote_stage_checkpoint)

    export_trained = sub.add_parser("export", help="Export actor-only ONNX from a trained run.")
    export_trained.add_argument("--run-dir", required=True, help="Run artifact directory.")
    export_trained.add_argument("--out", required=True, help="Output bundle directory.")
    export_trained.add_argument("--checkpoint", help="Optional checkpoint .pt path; defaults to best/latest.")
    export_trained.add_argument("--validate", action="store_true", help="Validate ONNX output against PyTorch actor.")
    export_trained.set_defaults(func=command_export)

    validate_export = sub.add_parser("validate-export", help="Validate an existing exported bundle.")
    validate_export.add_argument("--bundle-dir", required=True, help="Policy bundle directory.")
    validate_export.add_argument("--checkpoint", help="Optional matching checkpoint .pt path for PyTorch comparison.")
    validate_export.set_defaults(func=command_validate_export)

    status = sub.add_parser("train-status", help="Report latest metrics/checkpoints for a run.")
    status.add_argument("--run-dir", required=True, help="Run artifact directory.")
    status.set_defaults(func=command_train_status)

    control = sub.add_parser("train-control", help="Write a file-backed control command for a run.")
    control.add_argument("--run-dir", required=True, help="Run artifact directory.")
    control.add_argument(
        "command",
        choices=["pause", "resume", "stop", "snapshot", "save-checkpoint", "impulse", "reset", "label", "reward", "none"],
        help="Control command.",
    )
    control.add_argument("--x", type=float, default=None, help="Impulse/reset vector x component.")
    control.add_argument("--y", type=float, default=None, help="Impulse/reset vector y component.")
    control.add_argument("--z", type=float, default=None, help="Impulse/reset vector z component.")
    control.add_argument("--magnitude", type=float, default=None, help="Impulse magnitude.")
    control.add_argument("--label", help="Human label for label commands or command metadata.")
    control.add_argument("--note", help="Human note for labels or command metadata.")
    control.add_argument("--reward-velocity-tracking", type=float, default=None, help="Live velocity reward weight.")
    control.add_argument("--reward-upright-balance", type=float, default=None, help="Live upright reward weight.")
    control.add_argument("--reward-foot-slip-penalty", type=float, default=None, help="Live foot-slip penalty magnitude.")
    control.add_argument("--reward-energy-penalty", type=float, default=None, help="Live energy penalty magnitude.")
    control.add_argument("--reward-combat-constraint", type=float, default=None, help="Live combat constraint reward weight.")
    control.add_argument("--payload-json", help="Extra JSON object payload to merge into the control command.")
    control.add_argument("--payload-file", help="Path to an extra JSON object payload to merge into the control command.")
    control.set_defaults(func=command_train_control)

    frame_smoke = sub.add_parser("frame-smoke", help="Build one full-humanoid visualizer frame.")
    frame_smoke.add_argument("--include-frame", action="store_true", help="Print the full frame payload.")
    frame_smoke.set_defaults(func=command_frame_smoke)

    stream_frames = sub.add_parser("stream-frames", help="Serve live full-humanoid visualizer frames over TCP.")
    stream_frames.add_argument("--host", default="127.0.0.1", help="TCP host to bind.")
    stream_frames.add_argument("--port", type=int, default=49251, help="TCP port to bind; use 0 for an ephemeral port.")
    stream_frames.add_argument("--hz", type=float, default=30.0, help="Frame stream frequency.")
    stream_frames.add_argument("--max-frames", type=int, default=None, help="Optional frame limit for tests.")
    stream_frames.set_defaults(func=command_stream_frames)

    stream_run_frames = sub.add_parser("stream-run-frames", help="Serve frames emitted by a real PPO training run.")
    stream_run_frames.add_argument("--run-dir", required=True, help="Run artifact directory.")
    stream_run_frames.add_argument("--host", default="127.0.0.1", help="TCP host to bind.")
    stream_run_frames.add_argument("--port", type=int, default=49252, help="TCP port to bind; use 0 for an ephemeral port.")
    stream_run_frames.add_argument("--poll-seconds", type=float, default=0.1, help="Poll interval while tailing rollout_frames.jsonl.")
    stream_run_frames.add_argument("--max-frames", type=int, default=None, help="Optional frame limit for tests.")
    stream_run_frames.add_argument("--no-latest-first", action="store_true", help="Do not send latest_frame.json before tailing.")
    stream_run_frames.add_argument("--tail-live", action="store_true", help="Send the latest frame, then skip existing JSONL backlog and tail new frames.")
    stream_run_frames.set_defaults(func=command_stream_run_frames)

    biped_config = sub.add_parser("write-biped-config", help="Write the canonical biped config JSON.")
    biped_config.add_argument("--out", required=True, help="Output JSON path.")
    biped_config.add_argument("--source", help="Optional generated bridge JSON source; defaults to checked-in bridge.")
    biped_config.set_defaults(func=command_write_biped_config)

    model = sub.add_parser("write-mujoco-model", help="Write the canonical biped MuJoCo XML model.")
    model.add_argument("--out", required=True, help="Output XML path.")
    model.add_argument("--biped-config", help="Optional generated canonical biped JSON.")
    model.set_defaults(func=command_write_mujoco_model)

    mujoco_smoke = sub.add_parser("mujoco-smoke", help="Instantiate and step the canonical biped MuJoCo model.")
    mujoco_smoke.add_argument("--require", action="store_true", help="Fail if MuJoCo is unavailable.")
    mujoco_smoke.set_defaults(func=command_mujoco_smoke)

    smoke = sub.add_parser("smoke", help="Run dependency-light worker smoke checks.")
    smoke.add_argument("--out", required=True, help="Output directory for smoke artifacts.")
    smoke.add_argument("--require-mujoco", action="store_true", help="Fail if the MuJoCo smoke path is unavailable.")
    smoke.add_argument("--export-dummy", action="store_true", help="Also export a dummy policy bundle.")
    smoke.add_argument("--validate-export", action="store_true", help="Validate exported ONNX with ONNX Runtime.")
    smoke.set_defaults(func=command_smoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
