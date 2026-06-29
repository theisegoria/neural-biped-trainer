from __future__ import annotations

import copy
import json
import math
import os
import shutil
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checkpointing import load_training_checkpoint, save_training_checkpoint
from .config import (
    CurriculumConfig,
    DomainRandomizationConfig,
    PolicyExportConfig,
    CurriculumStageConfig,
    RewardConfig,
    RewardTermConfig,
    RandomizationRange,
    TerrainTrainingConfig,
    TrainingConfig,
    WorkerConfig,
    default_worker_config,
    movement_v2_worker_config,
    to_jsonable,
)
from .envs.biped_env import BipedEnvConfig, BipedMuJoCoEnv, VectorizedBipedMuJoCoEnv, run_minimal_mujoco_smoke
from .envs.mujoco_model_builder import MuJoCoModelBuilder
from .canonical_biped_config import (
    CANONICAL_BIPED_HASH_SIDECAR,
    CANONICAL_BIPED_SIDECAR,
    LEGACY_CANONICAL_BIPED_SIDECAR,
    CanonicalBipedBridge,
    load_canonical_biped_bridge,
    write_canonical_biped_bridge,
)
from .policies.actor_critic import DependencyError, build_actor_critic, require_torch
from .policies.export_onnx import ExportResult, export_policy_bundle
from .ppo import PPOConfig, PPOTrainer, select_torch_device
from .schemas import ACTION_OUTPUT_DIM, OBS_INPUT_DIM


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp_path.write_text(payload, encoding="utf-8")
    temp_path.replace(path)


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _read_latest_jsonl_dict(path: Path, *, max_bytes: int = 256 * 1024) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            end = handle.tell()
            handle.seek(max(0, end - max_bytes))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(text.splitlines()):
        clean = line.strip()
        if not clean:
            continue
        try:
            value = json.loads(clean)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _point_latest_run(run_path: Path) -> None:
    latest_path = run_path.parent / "latest"
    try:
        if latest_path.resolve() == run_path.resolve():
            return
    except FileNotFoundError:
        pass
    try:
        if latest_path.is_symlink() or latest_path.exists():
            latest_path.unlink()
        latest_path.symlink_to(run_path.resolve(), target_is_directory=True)
    except OSError:
        # The training run itself is more important than a convenience pointer.
        return


@dataclass
class RunStreamConfig:
    stream_frames: bool = True
    frame_sample_interval: int = 4
    status_interval_steps: int = 16
    control_poll_interval_steps: int = 1
    pause_sleep_seconds: float = 0.25


@dataclass(frozen=True)
class AcceptanceGateConfig:
    enabled: bool = False
    min_updates: int = 2
    max_approx_kl: float = 0.25
    max_clip_fraction: float = 0.80
    max_grad_norm: float = 100.0
    max_fall_rate: float = 1.0
    min_episode_length_mean: float | None = None
    max_terminal_fall_rate: float | None = None
    min_return_trend: float | None = None


class TrainingRunController:
    """File-backed training control/status surface for the macOS workbench."""

    def __init__(
        self,
        run_dir: Path,
        *,
        total_steps: int,
        stream_config: RunStreamConfig | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.total_steps = int(total_steps)
        self.stream_config = stream_config or RunStreamConfig()
        self.status_path = run_dir / "status.json"
        self.command_path = run_dir / "control.json"
        self.events_path = run_dir / "training_events.jsonl"
        self.frames_dir = run_dir / "frames"
        self.frames_path = self.frames_dir / "rollout_frames.jsonl"
        self.latest_frame_path = self.frames_dir / "latest_frame.json"
        self.state = "initializing"
        self.stop_requested = False
        self.snapshot_requested = False
        self.pause_count = 0
        self._last_command_id: str | None = None
        self._last_status_step = -1
        self._policy_bundle_name = "BipedMovementPolicy_v002"
        self._last_frame_summary: dict[str, Any] | None = None

    def initialize(self, run_config: dict[str, Any]) -> None:
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._policy_bundle_name = str(run_config.get("policy_bundle") or self._policy_bundle_name)
        _write_json(self.run_dir / "run_config.json", run_config)
        _write_json(
            self.command_path,
            {
                "schema_id": "evo_motion_train_control_v001",
                "command": "none",
                "command_id": "initial",
                "updated_at": _utc_now(),
            },
        )
        self.event("run_initialized", {"run_config_path": str(self.run_dir / "run_config.json")})

    def event(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        _append_jsonl(
            self.events_path,
            {
                "schema_id": "evo_motion_training_event_v001",
                "time": _utc_now(),
                "event": event_type,
                **(payload or {}),
            },
        )

    def write_status(
        self,
        *,
        global_step: int,
        update_index: int,
        latest_metric: dict[str, Any] | None = None,
        force: bool = False,
    ) -> None:
        interval = max(1, int(self.stream_config.status_interval_steps))
        if not force and global_step == self._last_status_step:
            return
        if not force and global_step % interval != 0:
            return
        self._last_status_step = int(global_step)
        latest_checkpoint = _latest_checkpoint(self.run_dir)
        best_checkpoint = _best_checkpoint(self.run_dir)
        reward_best_checkpoint = _reward_best_checkpoint(self.run_dir)
        best_survival_checkpoint = _best_survival_checkpoint(self.run_dir)
        best_stage_eval_checkpoint = _best_stage_eval_checkpoint(self.run_dir)
        checkpoint_dir = self.run_dir / "checkpoints"
        checkpoint_count = len(list(checkpoint_dir.glob("*.pt"))) if checkpoint_dir.exists() else 0
        _write_json(
            self.status_path,
            {
                "schema_id": "evo_motion_train_status_v002",
                "run_dir": str(self.run_dir),
                "state": self.state,
                "pid": os.getpid(),
                "global_step": int(global_step),
                "total_steps": self.total_steps,
                "progress": float(global_step / max(1, self.total_steps)),
                "update_index": int(update_index),
                "stop_requested": bool(self.stop_requested),
                "snapshot_requested": bool(self.snapshot_requested),
                "pause_count": int(self.pause_count),
                "latest_metric": latest_metric,
                "latest_frame": str(self.latest_frame_path) if self.latest_frame_path.exists() else None,
                "latest_frame_summary": self._last_frame_summary,
                "frames_jsonl": str(self.frames_path),
                "checkpoint_count": checkpoint_count,
                "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint else None,
                "best_checkpoint": str(best_checkpoint) if best_checkpoint else None,
                "reward_best_checkpoint": str(reward_best_checkpoint) if reward_best_checkpoint else None,
                "best_survival_checkpoint": str(best_survival_checkpoint) if best_survival_checkpoint else None,
                "best_stage_eval_checkpoint": str(best_stage_eval_checkpoint) if best_stage_eval_checkpoint else None,
                "export_bundle": str(self.run_dir / self._policy_bundle_name),
                "control_file": str(self.command_path),
                "updated_at": _utc_now(),
            },
        )

    def emit_frame(self, env: Any, frame_info: dict[str, Any]) -> None:
        if not self.stream_config.stream_frames:
            return
        global_step = int(frame_info["global_step"])
        interval = max(1, int(self.stream_config.frame_sample_interval))
        if global_step % interval != 0 and not bool(frame_info.get("done")):
            return
        reward = float(frame_info.get("reward", 0.0))
        info = dict(frame_info.get("info", {}))
        if hasattr(env, "visualizer_frame"):
            frame = env.visualizer_frame(reward=reward, info=info)
        else:
            frame = {"schema_id": "evo_motion_visualizer_frame_v001"}
        frame.update(
            {
                "schema_id": "evo_motion_training_rollout_frame_v001",
                "source_frame_schema_id": "evo_motion_visualizer_frame_v001",
                "run_dir": str(self.run_dir),
                "global_step": global_step,
                "rollout_step": int(frame_info.get("rollout_step", 0)),
                "update_index": int(frame_info.get("update_index", 0)),
                "reward": reward,
                "done": bool(frame_info.get("done", False)),
                "episode_return": float(frame_info.get("episode_return", 0.0)),
                "episode_length": int(frame_info.get("episode_length", 0)),
                "action_l2": _l2_norm(frame_info.get("action", [])),
                "training_state": self.state,
                "emitted_at": _utc_now(),
            }
        )
        _append_jsonl(self.frames_path, frame)
        _write_json(self.latest_frame_path, frame)
        self._last_frame_summary = {
            "schema_id": frame.get("schema_id"),
            "global_step": frame.get("global_step"),
            "update_index": frame.get("update_index"),
            "reward": frame.get("reward"),
            "done": frame.get("done"),
            "body_count": len(frame.get("body_transforms", [])),
            "contact_count": len(frame.get("contact_points", [])),
            "emitted_at": frame.get("emitted_at"),
        }

    def handle_control(
        self,
        *,
        global_step: int,
        update_index: int,
        latest_metric: dict[str, Any] | None = None,
        env: Any | None = None,
    ) -> str | None:
        command = self._read_new_command()
        if command is None:
            return "stop" if self.stop_requested else None

        name = str(command.get("command", "none")).lower()
        if name == "pause":
            self.pause_count += 1
            self.state = "paused"
            self.event("pause_requested", {"global_step": int(global_step)})
            self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
            while True:
                time.sleep(max(0.05, float(self.stream_config.pause_sleep_seconds)))
                next_command = self._read_new_command()
                if next_command is None:
                    self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
                    continue
                next_name = str(next_command.get("command", "none")).lower()
                if next_name == "resume":
                    self.state = "running"
                    self.event("resume_requested", {"global_step": int(global_step)})
                    self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
                    return None
                if next_name == "stop":
                    self.stop_requested = True
                    self.state = "stopping"
                    self.event("stop_requested", {"global_step": int(global_step), "while_paused": True})
                    self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
                    return "stop"
                if next_name == "snapshot":
                    self.snapshot_requested = True
                    self.event("snapshot_requested", {"global_step": int(global_step), "while_paused": True})
                    self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
                if next_name == "impulse":
                    payload = dict(next_command.get("payload", {}))
                    applied: dict[str, Any] = {}
                    if env is not None and hasattr(env, "inject_impulse"):
                        applied = env.inject_impulse(payload.get("vector"), payload.get("magnitude"))
                    self.event("impulse_requested", {"global_step": int(global_step), "while_paused": True, "payload": payload, "applied": applied})
                    self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
                if next_name == "reward":
                    payload = dict(next_command.get("payload", {}))
                    weights = payload.get("weights") if isinstance(payload.get("weights"), dict) else payload
                    applied: dict[str, Any] = {}
                    if env is not None and hasattr(env, "set_reward_weights"):
                        applied = env.set_reward_weights(weights)
                    self.event("reward_weights_updated", {"global_step": int(global_step), "while_paused": True, "weights": weights, "applied": applied})
                    self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
                if next_name == "reset":
                    self.event("reset_requested", {"global_step": int(global_step), "while_paused": True, "payload": dict(next_command.get("payload", {}))})
                    self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
                    return "reset"
        if name == "resume":
            self.state = "running"
            self.event("resume_requested", {"global_step": int(global_step)})
            return None
        if name == "stop":
            self.stop_requested = True
            self.state = "stopping"
            self.event("stop_requested", {"global_step": int(global_step)})
            self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
            return "stop"
        if name == "snapshot":
            self.snapshot_requested = True
            self.event("snapshot_requested", {"global_step": int(global_step)})
            self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
            return None
        if name == "impulse":
            payload = dict(command.get("payload", {}))
            applied: dict[str, Any] = {}
            if env is not None and hasattr(env, "inject_impulse"):
                applied = env.inject_impulse(payload.get("vector"), payload.get("magnitude"))
            self.event("impulse_requested", {"global_step": int(global_step), "payload": payload, "applied": applied})
            self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
            return None
        if name == "reset":
            self.event("reset_requested", {"global_step": int(global_step), "payload": dict(command.get("payload", {}))})
            self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
            return "reset"
        if name == "reward":
            payload = dict(command.get("payload", {}))
            weights = payload.get("weights") if isinstance(payload.get("weights"), dict) else payload
            applied: dict[str, Any] = {}
            if env is not None and hasattr(env, "set_reward_weights"):
                applied = env.set_reward_weights(weights)
            self.event("reward_weights_updated", {"global_step": int(global_step), "weights": weights, "applied": applied})
            self.write_status(global_step=global_step, update_index=update_index, latest_metric=latest_metric, force=True)
            return None
        return None

    def _read_new_command(self) -> dict[str, Any] | None:
        if not self.command_path.exists():
            return None
        try:
            command = json.loads(self.command_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.event("control_read_failed", {"reason": str(exc)})
            return None
        command_id = str(command.get("command_id") or command.get("updated_at") or "")
        if not command_id or command_id == self._last_command_id:
            return None
        self._last_command_id = command_id
        return command


def _l2_norm(values: Any) -> float:
    try:
        return float(math.sqrt(sum(float(value) * float(value) for value in values)))
    except Exception:
        return 0.0


def _coerce_acceptance_gate(value: bool | AcceptanceGateConfig | None) -> AcceptanceGateConfig:
    if isinstance(value, AcceptanceGateConfig):
        return value
    return AcceptanceGateConfig(enabled=bool(value))


def _finite_metric(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def _learning_trend_metrics(return_history: list[float], fall_rate_history: list[float]) -> dict[str, float]:
    if return_history:
        return_first = float(return_history[0])
        return_latest = float(return_history[-1])
        return_best = float(max(return_history))
        return_trend = return_latest - return_first
    else:
        return_first = 0.0
        return_latest = 0.0
        return_best = 0.0
        return_trend = 0.0

    return_slope = 0.0
    if len(return_history) > 1:
        x_mean = (len(return_history) - 1) * 0.5
        y_mean = sum(return_history) / len(return_history)
        denominator = sum((float(index) - x_mean) ** 2 for index in range(len(return_history)))
        if denominator > 0.0:
            return_slope = sum(
                (float(index) - x_mean) * (float(value) - y_mean)
                for index, value in enumerate(return_history)
            ) / denominator

    fall_latest = float(fall_rate_history[-1]) if fall_rate_history else 0.0
    fall_mean = float(sum(fall_rate_history) / len(fall_rate_history)) if fall_rate_history else 0.0
    fall_max = float(max(fall_rate_history)) if fall_rate_history else 0.0
    return {
        "return_first": return_first,
        "return_latest": return_latest,
        "return_best": return_best,
        "return_trend": float(return_trend),
        "return_slope": float(return_slope),
        "fall_rate_latest": fall_latest,
        "fall_rate_mean": fall_mean,
        "fall_rate_max": fall_max,
    }


def _curriculum_stage_cap_for_update(config: WorkerConfig, update_number: int, total_updates: int) -> int:
    target = max(0, min(9, int(config.curriculum.level)))
    if target <= 0 or not bool(config.curriculum.auto_promote):
        return target

    progress = max(0.0, min(1.0, float(update_number) / float(max(1, total_updates))))
    # Movement v2 should learn balance and low-speed locomotion before it sees
    # recovery/dive/jump chaos. This is a deterministic schedule for now; the
    # workbench promotion threshold remains metadata until live eval promotion
    # lands.
    schedule = (
        (0.10, 0),
        (0.24, 1),
        (0.38, 2),
        (0.52, 3),
        (0.64, 4),
        (0.74, 5),
        (0.83, 6),
        (0.91, 7),
        (0.97, 8),
        (1.01, 9),
    )
    for threshold, stage in schedule:
        if progress <= threshold:
            return min(target, stage)
    return target


def _acceptance_gate_report(
    metrics: dict[str, float],
    config: AcceptanceGateConfig,
    *,
    updates_seen: int,
) -> dict[str, Any]:
    evaluated = bool(config.enabled and updates_seen >= max(1, config.min_updates))
    checks: dict[str, dict[str, Any]] = {}

    def add_check(name: str, value: float, passed: bool, threshold: str) -> None:
        checks[name] = {
            "passed": bool(passed),
            "value": float(value),
            "threshold": threshold,
        }

    approx_kl = float(metrics.get("approx_kl", 0.0))
    clip_fraction = float(metrics.get("clip_fraction", 0.0))
    grad_norm = float(metrics.get("grad_norm_max", metrics.get("grad_norm", 0.0)))
    fall_rate = float(metrics.get("fall_rate_latest", metrics.get("rollout_fall_rate", 0.0)))
    episode_length_mean = float(metrics.get("episode_length_mean", 0.0))
    rollout_done_count = max(1.0, float(metrics.get("rollout_done_count", 0.0)))
    terminal_fall_rate = float(metrics.get("rollout_terminal_fall_count", 0.0)) / rollout_done_count
    return_trend = float(metrics.get("return_trend", 0.0))

    add_check("kl_finite", approx_kl, _finite_metric(approx_kl), "finite")
    add_check("kl_max", approx_kl, _finite_metric(approx_kl) and approx_kl <= config.max_approx_kl, f"<= {config.max_approx_kl}")
    add_check("clip_fraction_finite", clip_fraction, _finite_metric(clip_fraction), "finite")
    add_check(
        "clip_fraction_max",
        clip_fraction,
        _finite_metric(clip_fraction) and clip_fraction <= config.max_clip_fraction,
        f"<= {config.max_clip_fraction}",
    )
    add_check("grad_norm_finite", grad_norm, _finite_metric(grad_norm), "finite")
    add_check(
        "grad_norm_max",
        grad_norm,
        _finite_metric(grad_norm) and grad_norm <= config.max_grad_norm,
        f"<= {config.max_grad_norm}",
    )
    add_check(
        "fall_rate_max",
        fall_rate,
        _finite_metric(fall_rate) and fall_rate <= config.max_fall_rate,
        f"<= {config.max_fall_rate}",
    )
    if config.min_episode_length_mean is not None:
        add_check(
            "episode_length_mean_min",
            episode_length_mean,
            _finite_metric(episode_length_mean) and episode_length_mean >= config.min_episode_length_mean,
            f">= {config.min_episode_length_mean}",
        )
    if config.max_terminal_fall_rate is not None:
        add_check(
            "terminal_fall_rate_max",
            terminal_fall_rate,
            _finite_metric(terminal_fall_rate) and terminal_fall_rate <= config.max_terminal_fall_rate,
            f"<= {config.max_terminal_fall_rate}",
        )
    if config.min_return_trend is not None:
        add_check(
            "return_trend_min",
            return_trend,
            _finite_metric(return_trend) and return_trend >= config.min_return_trend,
            f">= {config.min_return_trend}",
        )

    failed = [name for name, check in checks.items() if not bool(check["passed"])]
    passed = bool(evaluated and not failed)
    reason = "disabled"
    if config.enabled and not evaluated:
        reason = f"needs at least {max(1, config.min_updates)} updates"
    elif evaluated:
        reason = "ok" if passed else "failed checks: " + ", ".join(failed)

    return {
        "schema_id": "evo_motion_acceptance_gate_v001",
        "enabled": bool(config.enabled),
        "evaluated": evaluated,
        "passed": passed,
        "reason": reason,
        "updates_seen": int(updates_seen),
        "min_updates": int(max(1, config.min_updates)),
        "checks": checks,
    }


def _acceptance_gate_scalars(report: dict[str, Any]) -> dict[str, float]:
    return {
        "acceptance_gate_enabled": float(1 if report.get("enabled") else 0),
        "acceptance_gate_evaluated": float(1 if report.get("evaluated") else 0),
        "acceptance_gate_passed": float(1 if report.get("passed") else 0),
    }


def _acceptance_gate_with_stage_eval(
    rollout_report: dict[str, Any],
    config: AcceptanceGateConfig,
    stage_eval: dict[str, Any],
) -> dict[str, Any]:
    """Use deterministic eval episodes for full-episode survival checks."""
    if not bool(rollout_report.get("enabled")) or not bool(rollout_report.get("evaluated")):
        return rollout_report

    merged = json.loads(json.dumps(rollout_report))
    checks = merged.get("checks")
    if not isinstance(checks, dict):
        checks = {}
        merged["checks"] = checks

    stages = stage_eval.get("stages") if isinstance(stage_eval.get("stages"), list) else []
    valid_stages = [stage for stage in stages if isinstance(stage, dict)]
    stage_eval_passed = bool(stage_eval.get("passed")) and bool(valid_stages)
    total_episodes = sum(int(stage.get("episodes", 0) or 0) for stage in valid_stages)
    total_terminal_falls = sum(float(stage.get("terminal_fall_count", 0.0) or 0.0) for stage in valid_stages)
    terminal_fall_rate = total_terminal_falls / max(1.0, float(total_episodes))
    min_length_mean = min((float(stage.get("length_mean", 0.0) or 0.0) for stage in valid_stages), default=0.0)
    max_fall_rate = max((float(stage.get("fall_rate", 0.0) or 0.0) for stage in valid_stages), default=1.0)

    def replace_check(name: str, value: float, passed: bool, threshold: str) -> None:
        checks[name] = {
            "passed": bool(passed),
            "value": float(value),
            "threshold": threshold,
            "source": "deterministic_stage_eval",
        }

    replace_check("stage_eval_passed", float(1 if stage_eval_passed else 0), stage_eval_passed, "true")
    replace_check(
        "fall_rate_max",
        max_fall_rate,
        stage_eval_passed and _finite_metric(max_fall_rate) and max_fall_rate <= config.max_fall_rate,
        f"<= {config.max_fall_rate}",
    )
    if config.min_episode_length_mean is not None:
        replace_check(
            "episode_length_mean_min",
            min_length_mean,
            stage_eval_passed
            and _finite_metric(min_length_mean)
            and min_length_mean >= config.min_episode_length_mean,
            f">= {config.min_episode_length_mean}",
        )
    if config.max_terminal_fall_rate is not None:
        replace_check(
            "terminal_fall_rate_max",
            terminal_fall_rate,
            stage_eval_passed
            and _finite_metric(terminal_fall_rate)
            and terminal_fall_rate <= config.max_terminal_fall_rate,
            f"<= {config.max_terminal_fall_rate}",
        )

    failed = [name for name, check in checks.items() if isinstance(check, dict) and not bool(check.get("passed"))]
    passed = bool(not failed)
    merged["passed"] = passed
    merged["reason"] = "ok" if passed else "failed checks: " + ", ".join(failed)
    merged["source"] = "rollout_optimizer_metrics_plus_deterministic_stage_eval"
    merged["stage_eval_summary"] = {
        "passed": stage_eval_passed,
        "stage_count": len(valid_stages),
        "episodes": total_episodes,
        "min_length_mean": min_length_mean,
        "terminal_fall_rate": terminal_fall_rate,
        "max_fall_rate": max_fall_rate,
    }
    return merged


def write_training_command(run_dir: str | Path, command: str) -> dict[str, Any]:
    command = command.lower()
    if command not in {"pause", "resume", "stop", "snapshot", "none"}:
        raise ValueError(f"unknown training command: {command}")
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_id": "evo_motion_train_control_v001",
        "command": command,
        "command_id": f"{command}-{time.time_ns()}",
        "updated_at": _utc_now(),
    }
    _write_json(run_path / "control.json", payload)
    return payload


def _latest_checkpoint(run_dir: Path) -> Path | None:
    latest = run_dir / "checkpoints" / "latest.pt"
    if latest.exists():
        return latest
    candidates = sorted((run_dir / "checkpoints").glob("checkpoint_step_*.pt"))
    return candidates[-1] if candidates else None


def _checkpoint_alias(run_dir: Path, name: str) -> Path | None:
    checkpoint = run_dir / "checkpoints" / f"{name}.pt"
    return checkpoint if checkpoint.exists() else None


def _reward_best_checkpoint(run_dir: Path) -> Path | None:
    return _checkpoint_alias(run_dir, "best")


def _best_survival_checkpoint(run_dir: Path) -> Path | None:
    return _checkpoint_alias(run_dir, "best_survival")


def _best_stage_eval_checkpoint(run_dir: Path) -> Path | None:
    return _checkpoint_alias(run_dir, "best_stage_eval")


def _best_checkpoint(run_dir: Path) -> Path | None:
    return (
        _best_stage_eval_checkpoint(run_dir)
        or _best_survival_checkpoint(run_dir)
        or _reward_best_checkpoint(run_dir)
        or _latest_checkpoint(run_dir)
    )


def _copy_checkpoint_pair(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    sidecar = source.with_suffix(".json")
    if sidecar.exists():
        shutil.copyfile(sidecar, target.with_suffix(".json"))


def _checkpoint_manifest_metrics(checkpoint: Path | None) -> dict[str, float]:
    if checkpoint is None:
        return {}
    sidecar = checkpoint.with_suffix(".json")
    if not sidecar.exists():
        return {}
    payload = _read_json_file(sidecar)
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        return {}
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        try:
            clean[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return clean


def _rollout_terminal_fall_rate(metrics: dict[str, Any]) -> float:
    done_count = float(metrics.get("rollout_done_count", 0.0) or 0.0)
    terminal_falls = float(metrics.get("rollout_terminal_fall_count", 0.0) or 0.0)
    if done_count <= 0.0:
        return 0.0
    return max(0.0, terminal_falls / max(1.0, done_count))


def _survival_checkpoint_score(metrics: dict[str, Any]) -> float:
    if not metrics:
        return -float("inf")
    episode_length = float(metrics.get("episode_length_mean", 0.0) or 0.0)
    episode_return = float(metrics.get("episode_return_mean", 0.0) or 0.0)
    fall_rate = float(metrics.get("rollout_fall_rate", metrics.get("fall_rate_latest", 1.0)) or 0.0)
    terminal_fall_rate = float(metrics.get("rollout_terminal_fall_rate", _rollout_terminal_fall_rate(metrics)) or 0.0)
    # Long, non-terminal episodes are the useful locomotion signal. Return is a tiny tie-breaker only.
    return (
        episode_length
        - 1500.0 * terminal_fall_rate
        - 500.0 * fall_rate
        + max(-10000.0, min(10000.0, episode_return)) * 1.0e-4
    )


def _stage_eval_score(report: dict[str, Any]) -> tuple[float, float, float, float, float]:
    stages = report.get("stages") if isinstance(report.get("stages"), list) else []
    if not stages:
        return (0.0, -1.0e9, -1.0e9, 0.0, -1.0e9)
    passed = 1.0 if report.get("passed") else 0.0
    immediate = sum(float(stage.get("immediate_collapse_count", 0.0) or 0.0) for stage in stages if isinstance(stage, dict))
    terminal = sum(float(stage.get("terminal_fall_count", 0.0) or 0.0) for stage in stages if isinstance(stage, dict))
    lengths = [float(stage.get("length_mean", 0.0) or 0.0) for stage in stages if isinstance(stage, dict)]
    returns = [float(stage.get("return_mean", 0.0) or 0.0) for stage in stages if isinstance(stage, dict)]
    min_length = min(lengths) if lengths else 0.0
    mean_return = sum(returns) / len(returns) if returns else -1.0e9
    return (passed, -immediate, -terminal, min_length, mean_return)


def _candidate_checkpoints_for_stage_promotion(run_path: Path, limit: int) -> list[Path]:
    checkpoint_dir = run_path / "checkpoints"
    step_checkpoints = sorted(checkpoint_dir.glob("checkpoint_step_*.pt"))
    selected: dict[Path, Path] = {}

    def add(path: Path | None) -> None:
        if path is None or not path.exists():
            return
        selected[path.resolve()] = path

    add(_best_stage_eval_checkpoint(run_path))
    add(_best_survival_checkpoint(run_path))
    add(_reward_best_checkpoint(run_path))
    add(_latest_checkpoint(run_path))
    if limit <= 0 or len(step_checkpoints) <= limit:
        for checkpoint in step_checkpoints:
            add(checkpoint)
        return sorted(selected.values())

    ranked = sorted(
        step_checkpoints,
        key=lambda path: _survival_checkpoint_score(_checkpoint_manifest_metrics(path)),
        reverse=True,
    )
    for checkpoint in ranked[: max(1, limit)]:
        add(checkpoint)
    return sorted(selected.values())


def _build_model(config: WorkerConfig, device: Any) -> Any:
    model = build_actor_critic(
        input_dim=config.training.input_dim,
        output_dim=config.training.output_dim,
        hidden_dim=config.training.hidden_dim,
        actor_layers=tuple(config.training.actor_layers),
        critic_layers=tuple(config.training.critic_layers),
    )
    return model.to(device)


def _select_device(
    torch_module: Any,
    *,
    preference: str,
    require_mps: bool,
    allow_cpu: bool,
) -> Any:
    selection = select_torch_device(torch_module, preference)
    if require_mps and selection.selected != "mps" and not allow_cpu:
        raise DependencyError(
            "PyTorch MPS is required for real neural biped training but is unavailable. "
            f"device_selection={selection.__dict__}. "
            "Install/use the Python 3.11 Apple Silicon worker environment or pass --allow-cpu "
            "for an explicit slow debug run."
        )
    return selection


def _checkpoint_payload_config(config: WorkerConfig, run_config: dict[str, Any]) -> dict[str, Any]:
    return {
        "worker_config": to_jsonable(config),
        "run_config": run_config,
    }


def _reward_weights_from_config(config: WorkerConfig) -> dict[str, float]:
    return {
        str(term.name): float(term.weight)
        for term in config.reward.terms
        if bool(term.enabled)
    }


def run_train_smoke(
    *,
    config: WorkerConfig | None = None,
    include_mujoco: bool = False,
) -> dict[str, Any]:
    config = config or default_worker_config()
    torch = require_torch()
    torch.manual_seed(config.training.seed)

    model = build_actor_critic(
        input_dim=OBS_INPUT_DIM,
        output_dim=ACTION_OUTPUT_DIM,
        hidden_dim=config.training.hidden_dim,
        actor_layers=tuple(config.training.actor_layers),
        critic_layers=tuple(config.training.critic_layers),
    )
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

    observation = torch.zeros((8, OBS_INPUT_DIM), dtype=torch.float32)
    action, log_prob, value = model.act(observation)
    target_action = torch.zeros((8, ACTION_OUTPUT_DIM), dtype=torch.float32)
    target_value = torch.ones((8,), dtype=torch.float32) * 0.1
    policy_loss = torch.nn.functional.mse_loss(action, target_action)
    value_loss = torch.nn.functional.mse_loss(value, target_value)
    entropy_loss = -log_prob.mean() * 0.0
    loss = policy_loss + config.training.value_coef * value_loss + entropy_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)
    optimizer.step()

    report: dict[str, Any] = {
        "schema_id": "evo_motion_train_smoke_v001",
        "passed": True,
        "input_dim": OBS_INPUT_DIM,
        "output_dim": ACTION_OUTPUT_DIM,
        "batch_size": int(observation.shape[0]),
        "loss": float(loss.detach().cpu()),
        "policy_loss": float(policy_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "grad_norm": float(grad_norm.detach().cpu() if hasattr(grad_norm, "detach") else grad_norm),
        "optimizer": "Adam",
    }
    if include_mujoco:
        report["mujoco"] = run_minimal_mujoco_smoke(require_mujoco=True)
    return report


def train_locomotion(
    *,
    run_dir: str | Path,
    config: WorkerConfig | None = None,
    total_steps: int = 8192,
    rollout_steps: int | None = None,
    seed: int | None = None,
    device_preference: str | None = None,
    require_mps: bool = True,
    allow_cpu: bool = False,
    resume_from: str | Path | None = None,
    export_at_end: bool = False,
    stream_frames: bool = True,
    frame_sample_interval: int = 4,
    status_interval_steps: int = 16,
    control_poll_interval_steps: int = 1,
    checkpoint_interval_updates: int = 1,
    acceptance_gate: bool | AcceptanceGateConfig | None = None,
    eval_stages_at_end: bool = False,
    eval_episodes_per_stage: int = 2,
) -> dict[str, Any]:
    config = config or default_worker_config()
    acceptance_gate_config = _coerce_acceptance_gate(acceptance_gate)
    if seed is not None:
        config = replace(config, training=replace(config.training, seed=int(seed)))
    if rollout_steps is not None:
        config = replace(config, training=replace(config.training, rollout_steps=int(rollout_steps)))
    if device_preference is not None:
        config = replace(config, training=replace(config.training, device_preference=device_preference))

    torch = require_torch()
    torch.manual_seed(config.training.seed)
    selection = _select_device(
        torch,
        preference=config.training.device_preference,
        require_mps=require_mps,
        allow_cpu=allow_cpu,
    )
    device = torch.device(selection.selected)

    run_path = Path(run_dir)
    checkpoints_dir = run_path / "checkpoints"
    run_path.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    _point_latest_run(run_path)

    bridge = load_canonical_biped_bridge()
    builder = MuJoCoModelBuilder()
    model_xml = builder.build_biped_xml(bridge)
    mujoco_hash = builder.biped_hash(bridge)
    (run_path / "mujoco_model.xml").write_text(model_xml, encoding="utf-8")
    _write_json(run_path / "mujoco_model_hash.json", {"sha256": mujoco_hash})
    write_canonical_biped_bridge(run_path / CANONICAL_BIPED_SIDECAR, bridge)
    _write_json(
        run_path / CANONICAL_BIPED_HASH_SIDECAR,
        {
            "schema_id": "neural_biped_training_manifest_hash_v001",
            "sha256": bridge.sha256,
            "asset_uri": bridge.asset_uri,
            "skeleton_id": bridge.skeleton_id,
            "training_manifest_hash": bridge.training_manifest_hash,
        },
    )

    env_config = BipedEnvConfig(
        model_xml=model_xml,
        canonical_biped_bridge=bridge,
        require_mujoco=True,
        random_seed=int(config.training.seed),
        curriculum_stage=max(0, int(config.curriculum.level)),
        fixed_curriculum_stage=config.curriculum.fixed_stage,
        crouch_amount=float(config.curriculum.crouch_amount),
        max_episode_steps=max(16, int(round(config.curriculum.episode_seconds * config.training.action_hz))),
        reward_weights=_reward_weights_from_config(config),
        terrain_friction=max(0.05, 1.0 - float(config.domain_randomization.friction_jitter)),
        commanded_speed_mps=float(config.curriculum.commanded_speed_mps),
        allow_backpedal=bool(config.curriculum.allow_backpedal),
        allow_strafe=bool(config.curriculum.allow_strafe),
        domain_randomization=config.domain_randomization,
        terrain=config.terrain,
    )
    rollout_env_instances = max(1, min(int(config.training.rollout_env_instances), int(config.training.parallel_envs)))
    if rollout_env_instances > 1:
        env = VectorizedBipedMuJoCoEnv(
            env_config,
            env_count=rollout_env_instances,
            step_workers=max(1, int(config.training.rollout_step_workers)),
        )
    else:
        env = BipedMuJoCoEnv(env_config)
    model = _build_model(config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    start_step = 0
    best_return = -float("inf")
    best_survival_score = _survival_checkpoint_score(
        _checkpoint_manifest_metrics(_best_survival_checkpoint(run_path))
    )
    if resume_from is not None:
        payload = load_training_checkpoint(resume_from, torch_module=torch, model=model, optimizer=optimizer, map_location="cpu")
        start_step = int(payload.get("step", 0))
        resume_metrics = dict(payload.get("metrics", {}))
        best_return = float(resume_metrics.get("best_episode_return_mean", best_return))
        best_survival_score = max(best_survival_score, _survival_checkpoint_score(resume_metrics))
    rollout_device = device
    rollout_model = None
    if config.training.rollout_policy_mode == "cpu_rollout_policy" and selection.selected != "cpu":
        rollout_device = torch.device("cpu")
        rollout_model = copy.deepcopy(model).to(rollout_device)
        rollout_model.eval()

    ppo_config = PPOConfig.from_training_config(config.training)
    trainer = PPOTrainer(ppo_config)
    from .hardware import detect_training_hardware_profile

    hardware_profile = detect_training_hardware_profile().to_dict()
    checkpoint_interval_updates = max(1, int(checkpoint_interval_updates))
    run_config = {
        "schema_id": "evo_motion_train_run_config_v001",
        "policy_type": config.export.policy_type,
        "policy_bundle": config.export.bundle_dir_name,
        "policy_router": "rule_based_phase1",
        "total_steps": int(total_steps),
        "rollout_steps": int(ppo_config.rollout_steps),
        "minibatch_size": int(ppo_config.minibatch_size),
        "seed": int(config.training.seed),
        "device": selection.__dict__,
        "rollout_policy_mode": config.training.rollout_policy_mode,
        "rollout_inference_device": str(rollout_device),
        "optimizer_device": selection.selected,
        "parallel_envs": int(config.training.parallel_envs),
        "rollout_env_instances": int(rollout_env_instances),
        "rollout_step_workers": int(config.training.rollout_step_workers),
        "effective_rollout_frames_per_update": int(ppo_config.rollout_steps * rollout_env_instances),
        "checkpoint_interval_updates": int(checkpoint_interval_updates),
        "hardware_profile": hardware_profile,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "mujoco_model_hash": mujoco_hash,
        "canonical_biped_asset_uri": bridge.asset_uri,
        "canonical_biped_skeleton_id": bridge.skeleton_id,
        "canonical_biped_config_hash": bridge.sha256,
        "canonical_biped_training_manifest_hash": bridge.training_manifest_hash,
        "streaming": {
            "enabled": bool(stream_frames),
            "frame_sample_interval": int(frame_sample_interval),
            "status_interval_steps": int(status_interval_steps),
            "control_poll_interval_steps": int(control_poll_interval_steps),
            "frames_jsonl": str(run_path / "frames" / "rollout_frames.jsonl"),
            "latest_frame": str(run_path / "frames" / "latest_frame.json"),
            "status_json": str(run_path / "status.json"),
            "control_json": str(run_path / "control.json"),
        },
        "acceptance_gate": to_jsonable(acceptance_gate_config),
        "terrain": to_jsonable(config.terrain),
    }
    controller = TrainingRunController(
        run_path,
        total_steps=total_steps,
        stream_config=RunStreamConfig(
            stream_frames=stream_frames,
            frame_sample_interval=frame_sample_interval,
            status_interval_steps=status_interval_steps,
            control_poll_interval_steps=control_poll_interval_steps,
        ),
    )
    controller.initialize(run_config)
    _write_json(run_path / "training_config.json", _checkpoint_payload_config(config, run_config))

    observation = env.reset()
    global_step = start_step
    effective_rollout_frames_per_update = max(1, ppo_config.rollout_steps * rollout_env_instances)
    updates = max(1, math.ceil(max(1, total_steps - start_step) / effective_rollout_frames_per_update))
    final_metrics: dict[str, float] = {}
    return_history: list[float] = []
    fall_rate_history: list[float] = []
    latest_acceptance_gate = _acceptance_gate_report(
        final_metrics,
        acceptance_gate_config,
        updates_seen=0,
    )
    controller.state = "running"
    controller.write_status(global_step=global_step, update_index=0, latest_metric=None, force=True)

    for update_index in range(updates):
        update_number = update_index + 1
        active_stage_cap = _curriculum_stage_cap_for_update(config, update_number, updates)
        env.set_curriculum_stage_cap(active_stage_cap)

        def on_rollout_frame(frame_info: dict[str, Any]) -> str | None:
            controller.emit_frame(env, frame_info)
            poll_interval = max(1, int(control_poll_interval_steps))
            should_poll = int(frame_info["global_step"]) % poll_interval == 0 or bool(frame_info.get("done"))
            if should_poll:
                result = controller.handle_control(
                    global_step=int(frame_info["global_step"]),
                    update_index=update_number,
                    latest_metric=final_metrics or None,
                    env=env,
                )
                if result == "stop":
                    return "stop"
                if result == "reset":
                    return "reset"
            controller.write_status(
                global_step=int(frame_info["global_step"]),
                update_index=update_number,
                latest_metric=final_metrics or None,
            )
            return None

        rollout_policy_sync_ms = 0.0
        if rollout_model is not None:
            sync_start = time.perf_counter()
            with torch.no_grad():
                cpu_state = {
                    name: tensor.detach().cpu()
                    for name, tensor in model.state_dict().items()
                }
            rollout_model.load_state_dict(cpu_state)
            rollout_model.eval()
            rollout_policy_sync_ms = (time.perf_counter() - sync_start) * 1000.0

        batch, observation, rollout_metrics = trainer.collect_rollout(
            env,
            model,
            torch,
            device,
            observation,
            rollout_model=rollout_model,
            rollout_device=rollout_device,
            frame_callback=on_rollout_frame,
            global_step_start=global_step,
            update_index=update_number,
        )
        update_metrics = trainer.update(model, optimizer, torch, batch)
        global_step += int(batch.rewards.numel())
        episode_return = float(rollout_metrics["episode_return_mean"])
        is_reward_best = bool(episode_return >= best_return)
        best_return = max(best_return, episode_return)
        return_history.append(episode_return)
        fall_rate_history.append(float(rollout_metrics.get("rollout_fall_rate", 0.0)))
        trend_metrics = _learning_trend_metrics(return_history, fall_rate_history)
        base_metrics = {
            "global_step": float(global_step),
            "update_index": float(update_number),
            "active_curriculum_stage_cap": float(active_stage_cap),
            "best_episode_return_mean": float(best_return),
            "rollout_terminal_fall_rate": float(_rollout_terminal_fall_rate(rollout_metrics)),
            "rollout_policy_sync_ms": float(rollout_policy_sync_ms),
            **rollout_metrics,
            **update_metrics,
            **trend_metrics,
        }
        base_metrics["survival_score"] = float(_survival_checkpoint_score(base_metrics))
        latest_acceptance_gate = _acceptance_gate_report(
            base_metrics,
            acceptance_gate_config,
            updates_seen=update_number,
        )
        final_metrics = {
            **base_metrics,
            **_acceptance_gate_scalars(latest_acceptance_gate),
        }
        metrics_record = {
            "schema_id": "evo_motion_training_metrics_v001",
            "time": datetime.now(timezone.utc).isoformat(),
            **final_metrics,
            "device": selection.selected,
            "acceptance_gate": latest_acceptance_gate,
        }
        _append_jsonl(run_path / "training_metrics.jsonl", metrics_record)
        survival_score = float(final_metrics.get("survival_score", -float("inf")))
        is_survival_best = bool(survival_score >= best_survival_score)
        should_checkpoint = bool(
            update_number == 1
            or update_number % checkpoint_interval_updates == 0
            or global_step >= total_steps
            or controller.stop_requested
            or controller.snapshot_requested
            or is_reward_best
            or is_survival_best
        )
        checkpoint: Path | None = None
        if should_checkpoint:
            checkpoint = save_training_checkpoint(
                checkpoints_dir / f"checkpoint_step_{global_step:09d}.pt",
                torch_module=torch,
                model=model,
                optimizer=optimizer,
                step=global_step,
                config=_checkpoint_payload_config(config, run_config),
                metrics=final_metrics,
                device=selection.__dict__,
            )
            latest = checkpoints_dir / "latest.pt"
            _copy_checkpoint_pair(checkpoint, latest)
        if checkpoint is not None and is_reward_best:
            best = checkpoints_dir / "best.pt"
            _copy_checkpoint_pair(checkpoint, best)
        if checkpoint is not None and is_survival_best:
            best_survival_score = survival_score
            best_survival = checkpoints_dir / "best_survival.pt"
            _copy_checkpoint_pair(checkpoint, best_survival)
            controller.event(
                "best_survival_checkpoint_promoted",
                {
                    "global_step": int(global_step),
                    "checkpoint": str(best_survival),
                    "source_checkpoint": str(checkpoint),
                    "survival_score": float(survival_score),
                    "episode_length_mean": float(final_metrics.get("episode_length_mean", 0.0)),
                    "rollout_terminal_fall_rate": float(final_metrics.get("rollout_terminal_fall_rate", 0.0)),
                },
            )
        if controller.snapshot_requested and checkpoint is not None:
            snapshot = checkpoints_dir / f"snapshot_step_{global_step:09d}.pt"
            _copy_checkpoint_pair(checkpoint, snapshot)
            controller.snapshot_requested = False
            controller.event("snapshot_written", {"global_step": int(global_step), "checkpoint": str(snapshot)})
        controller.write_status(
            global_step=global_step,
            update_index=update_number,
            latest_metric=metrics_record,
            force=True,
        )
        if controller.stop_requested:
            controller.event("stop_completed_after_checkpoint", {"global_step": int(global_step), "checkpoint": str(checkpoint or _latest_checkpoint(run_path))})
            break
        if global_step >= total_steps:
            break
    controller.state = "stopped" if controller.stop_requested else "completed"

    report: dict[str, Any] = {
        "schema_id": "evo_motion_train_report_v002",
        "passed": bool(not acceptance_gate_config.enabled or latest_acceptance_gate.get("passed")),
        "run_dir": str(run_path),
        "global_step": int(global_step),
        "state": controller.state,
        "device": selection.__dict__,
        "best_checkpoint": str(_best_checkpoint(run_path)) if _best_checkpoint(run_path) else None,
        "reward_best_checkpoint": str(_reward_best_checkpoint(run_path)) if _reward_best_checkpoint(run_path) else None,
        "best_survival_checkpoint": str(_best_survival_checkpoint(run_path)) if _best_survival_checkpoint(run_path) else None,
        "best_stage_eval_checkpoint": str(_best_stage_eval_checkpoint(run_path)) if _best_stage_eval_checkpoint(run_path) else None,
        "latest_checkpoint": str(_latest_checkpoint(run_path)) if _latest_checkpoint(run_path) else None,
        "metrics": final_metrics,
        "acceptance_gate": latest_acceptance_gate,
        "streaming": run_config["streaming"],
        "canonical_biped": {
            "asset_uri": bridge.asset_uri,
            "skeleton_id": bridge.skeleton_id,
            "config_sha256": bridge.sha256,
            "training_manifest_hash": bridge.training_manifest_hash,
        },
    }
    if eval_stages_at_end and _latest_checkpoint(run_path) is not None:
        stage_eval = evaluate_policy_by_stage(
            checkpoint_path=_best_checkpoint(run_path) or _latest_checkpoint(run_path),
            episodes_per_stage=max(1, int(eval_episodes_per_stage)),
            config=config,
            allow_cpu=True,
        )
        _write_json(run_path / "stage_eval_report.json", stage_eval)
        report["stage_eval"] = stage_eval
        latest_acceptance_gate = _acceptance_gate_with_stage_eval(
            latest_acceptance_gate,
            acceptance_gate_config,
            stage_eval,
        )
        report["acceptance_gate"] = latest_acceptance_gate
        if final_metrics:
            final_metrics = {
                **final_metrics,
                **_acceptance_gate_scalars(latest_acceptance_gate),
                "stage_eval_passed": float(1 if stage_eval.get("passed") else 0),
            }
            report["metrics"] = final_metrics
        report["passed"] = bool(
            (not acceptance_gate_config.enabled or latest_acceptance_gate.get("passed"))
            and stage_eval.get("passed")
        )
    if export_at_end:
        export_dir = run_path / config.export.bundle_dir_name
        result = export_policy_from_run(run_dir=run_path, out_dir=export_dir, validate=True, config=config)
        report["export"] = {
            "bundle_dir": str(result.bundle_dir),
            "policy_path": str(result.policy_path),
            "validation": result.validation_report,
        }
    _write_json(run_path / "train_report.json", report)
    controller.write_status(
        global_step=global_step,
        update_index=int(final_metrics.get("update_index", 0.0)) if final_metrics else 0,
        latest_metric=final_metrics or None,
        force=True,
    )
    controller.event("run_finished", {"state": controller.state, "global_step": int(global_step)})
    return report


def resume_locomotion(
    *,
    run_dir: str | Path,
    additional_steps: int = 8192,
    allow_cpu: bool = False,
    require_mps: bool = True,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    checkpoint = _latest_checkpoint(run_path)
    if checkpoint is None:
        raise FileNotFoundError(f"no checkpoint found in {run_path}")
    payload = load_training_checkpoint(checkpoint, torch_module=require_torch(), map_location="cpu")
    current_step = int(payload.get("step", 0))
    config = _config_from_run_metadata(run_path, default_worker_config())
    return train_locomotion(
        run_dir=run_path,
        config=config,
        total_steps=current_step + int(additional_steps),
        resume_from=checkpoint,
        allow_cpu=allow_cpu,
        require_mps=require_mps,
    )


def evaluate_policy(
    *,
    checkpoint_path: str | Path,
    episodes: int = 3,
    allow_cpu: bool = True,
    config: WorkerConfig | None = None,
) -> dict[str, Any]:
    config = config or default_worker_config()
    torch = require_torch()
    selection = _select_device(
        torch,
        preference=config.training.device_preference,
        require_mps=False,
        allow_cpu=allow_cpu,
    )
    device = torch.device(selection.selected)
    model = _build_model(config, device)
    load_training_checkpoint(checkpoint_path, torch_module=torch, model=model, map_location="cpu")
    model.eval()
    bridge = load_canonical_biped_bridge()
    env = BipedMuJoCoEnv(BipedEnvConfig(
        canonical_biped_bridge=bridge,
        require_mujoco=True,
        curriculum_stage=max(0, int(config.curriculum.level)),
        fixed_curriculum_stage=config.curriculum.fixed_stage,
        crouch_amount=float(config.curriculum.crouch_amount),
        max_episode_steps=max(16, int(round(config.curriculum.episode_seconds * config.training.action_hz))),
        reward_weights=_reward_weights_from_config(config),
        commanded_speed_mps=float(config.curriculum.commanded_speed_mps),
        allow_backpedal=bool(config.curriculum.allow_backpedal),
        allow_strafe=bool(config.curriculum.allow_strafe),
        domain_randomization=config.domain_randomization,
        terrain=config.terrain,
    ))

    returns: list[float] = []
    lengths: list[int] = []
    for _ in range(max(1, int(episodes))):
        obs = env.reset()
        done = False
        total = 0.0
        length = 0
        while not done:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = model.act(obs_tensor, deterministic=True)
            obs, reward, done, _ = env.step(action.squeeze(0).detach().cpu().tolist())
            total += float(reward)
            length += 1
        returns.append(total)
        lengths.append(length)

    report = {
        "schema_id": "evo_motion_eval_report_v001",
        "checkpoint": str(checkpoint_path),
        "episodes": len(returns),
        "return_mean": float(sum(returns) / len(returns)),
        "length_mean": float(sum(lengths) / len(lengths)),
        "device": selection.__dict__,
        "passed": bool(returns),
    }
    return report


def evaluate_policy_by_stage(
    *,
    checkpoint_path: str | Path,
    episodes_per_stage: int = 2,
    stages: list[int] | None = None,
    allow_cpu: bool = True,
    config: WorkerConfig | None = None,
    movement_v2: bool = False,
) -> dict[str, Any]:
    config = config or (movement_v2_worker_config() if movement_v2 else default_worker_config())
    torch = require_torch()
    selection = _select_device(
        torch,
        preference=config.training.device_preference,
        require_mps=False,
        allow_cpu=allow_cpu,
    )
    device = torch.device(selection.selected)
    model = _build_model(config, device)
    load_training_checkpoint(checkpoint_path, torch_module=torch, model=model, map_location="cpu")
    model.eval()
    bridge = load_canonical_biped_bridge()
    stage_indices = stages if stages is not None else list(range(0, min(9, int(config.curriculum.level)) + 1))
    per_stage: list[dict[str, Any]] = []
    for stage in stage_indices:
        env = BipedMuJoCoEnv(BipedEnvConfig(
            canonical_biped_bridge=bridge,
            require_mujoco=True,
            curriculum_stage=max(0, int(config.curriculum.level)),
            fixed_curriculum_stage=max(0, min(9, int(stage))),
            crouch_amount=float(config.curriculum.crouch_amount),
            max_episode_steps=max(16, int(round(config.curriculum.episode_seconds * config.training.action_hz))),
            reward_weights=_reward_weights_from_config(config),
            commanded_speed_mps=float(config.curriculum.commanded_speed_mps),
            allow_backpedal=bool(config.curriculum.allow_backpedal),
            allow_strafe=bool(config.curriculum.allow_strafe),
            domain_randomization=config.domain_randomization,
            terrain=config.terrain,
        ))
        returns: list[float] = []
        lengths: list[int] = []
        fall_count = 0
        terminal_fall_count = 0
        stage_name = "unknown"
        terrain_profiles: dict[str, int] = {}
        for _ in range(max(1, int(episodes_per_stage))):
            obs = env.reset()
            stage_context = env.episode_context()
            stage_name = str(stage_context["curriculum_stage_name"])
            terrain_profile = str(stage_context.get("terrain", {}).get("profile", "flat"))
            terrain_profiles[terrain_profile] = terrain_profiles.get(terrain_profile, 0) + 1
            done = False
            total = 0.0
            length = 0
            while not done:
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    action, _, _ = model.act(obs_tensor, deterministic=True)
                obs, reward, done, info = env.step(action.squeeze(0).detach().cpu().tolist())
                info = dict(info)
                total += float(reward)
                length += 1
                fall_count += int(bool(info.get("fallen", False)))
                terminal_fall_count += int(bool(done and info.get("fallen", False)))
            returns.append(total)
            lengths.append(length)
        frame_count = max(1, sum(lengths))
        immediate_collapse_count = sum(
            1
            for length in lengths
            if length < max(12, int(0.20 * config.curriculum.episode_seconds * config.training.action_hz))
        )
        is_recovery_stage = int(stage) >= 8
        stage_passed = bool(returns and immediate_collapse_count == 0)
        if not is_recovery_stage:
            stage_passed = bool(stage_passed and terminal_fall_count == 0)
        stage_report = {
            "stage": int(stage),
            "stage_name": stage_name,
            "episodes": len(returns),
            "return_mean": float(sum(returns) / len(returns)),
            "return_min": float(min(returns)),
            "return_max": float(max(returns)),
            "length_mean": float(sum(lengths) / len(lengths)),
            "fall_rate": float(fall_count / frame_count),
            "terminal_fall_count": int(terminal_fall_count),
            "immediate_collapse_count": int(immediate_collapse_count),
            "terrain_profiles": terrain_profiles,
            "passed": stage_passed,
        }
        per_stage.append(stage_report)

    failed = [stage for stage in per_stage if not bool(stage["passed"])]
    return {
        "schema_id": "evo_motion_stage_eval_report_v001",
        "checkpoint": str(checkpoint_path),
        "episodes_per_stage": int(max(1, episodes_per_stage)),
        "policy_bundle": config.export.bundle_dir_name,
        "terrain_profile": config.terrain.profile,
        "stages": per_stage,
        "device": selection.__dict__,
        "passed": not failed,
        "failed_stages": [int(stage["stage"]) for stage in failed],
    }


def promote_stage_checkpoint(
    *,
    run_dir: str | Path,
    episodes_per_stage: int = 2,
    stages: list[int] | None = None,
    candidate_limit: int = 12,
    allow_cpu: bool = True,
    config: WorkerConfig | None = None,
) -> dict[str, Any]:
    """Evaluate promising checkpoints and promote the most stable deterministic policy.

    PPO rollout return is noisy for early humanoid balance. This pass gives the
    workbench and export path a deterministic, movement-facing checkpoint alias
    instead of relying only on reward-best.
    """

    run_path = Path(run_dir)
    if not run_path.exists():
        raise FileNotFoundError(f"run directory does not exist: {run_path}")
    config = _config_from_run_metadata(run_path, config or default_worker_config())
    existing_stage_eval = _read_json_file(run_path / "stage_eval_report.json")
    existing_checkpoint = Path(str(existing_stage_eval.get("checkpoint", "")))
    if existing_stage_eval.get("passed") and existing_checkpoint.exists():
        target = run_path / "checkpoints" / "best_stage_eval.pt"
        _copy_checkpoint_pair(existing_checkpoint, target)
        sweep_report = {
            "schema_id": "evo_motion_checkpoint_stage_sweep_v001",
            "run_dir": str(run_path),
            "candidate_count": 1,
            "candidate_limit": int(candidate_limit),
            "episodes_per_stage": int(max(1, episodes_per_stage)),
            "stages": [int(stage) for stage in stages] if stages is not None else None,
            "promoted_checkpoint": str(target),
            "source_checkpoint": str(existing_checkpoint),
            "promoted_passed": True,
            "promoted_score": list(_stage_eval_score(existing_stage_eval)),
            "stage_eval": existing_stage_eval,
            "evaluated": [
                {
                    "checkpoint": str(existing_checkpoint),
                    "score": list(_stage_eval_score(existing_stage_eval)),
                    "passed": True,
                    "stages": existing_stage_eval.get("stages", []),
                    "source": "existing_stage_eval_report",
                }
            ],
            "updated_at": _utc_now(),
        }
        _write_json(run_path / "checkpoint_sweep_report.json", sweep_report)
        status_path = run_path / "status.json"
        status = _read_json_file(status_path)
        if status:
            status["best_checkpoint"] = str(_best_checkpoint(run_path))
            status["best_stage_eval_checkpoint"] = str(target)
            status["checkpoint_sweep_report"] = str(run_path / "checkpoint_sweep_report.json")
            status["updated_at"] = _utc_now()
            _write_json(status_path, status)
        return sweep_report

    candidates = _candidate_checkpoints_for_stage_promotion(run_path, max(1, int(candidate_limit)))
    if not candidates:
        raise FileNotFoundError(f"no checkpoints found in {run_path / 'checkpoints'}")

    evaluated: list[dict[str, Any]] = []
    best_report: dict[str, Any] | None = None
    best_checkpoint: Path | None = None
    best_score: tuple[float, float, float, float, float] | None = None
    seen: set[Path] = set()
    for checkpoint in candidates:
        resolved = checkpoint.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        report = evaluate_policy_by_stage(
            checkpoint_path=checkpoint,
            episodes_per_stage=max(1, int(episodes_per_stage)),
            stages=stages,
            allow_cpu=allow_cpu,
            config=config,
        )
        score = _stage_eval_score(report)
        per_stage = report.get("stages") if isinstance(report.get("stages"), list) else []
        evaluated.append(
            {
                "checkpoint": str(checkpoint),
                "score": list(score),
                "passed": bool(report.get("passed")),
                "stages": per_stage,
            }
        )
        if best_score is None or score > best_score:
            best_score = score
            best_report = report
            best_checkpoint = checkpoint

    if best_report is None or best_checkpoint is None:
        raise RuntimeError("checkpoint sweep produced no evaluation reports")

    target = run_path / "checkpoints" / "best_stage_eval.pt"
    _copy_checkpoint_pair(best_checkpoint, target)
    sweep_report = {
        "schema_id": "evo_motion_checkpoint_stage_sweep_v001",
        "run_dir": str(run_path),
        "candidate_count": len(evaluated),
        "candidate_limit": int(candidate_limit),
        "episodes_per_stage": int(max(1, episodes_per_stage)),
        "stages": [int(stage) for stage in stages] if stages is not None else None,
        "promoted_checkpoint": str(target),
        "source_checkpoint": str(best_checkpoint),
        "promoted_passed": bool(best_report.get("passed")),
        "promoted_score": list(best_score or ()),
        "stage_eval": best_report,
        "evaluated": evaluated,
        "updated_at": _utc_now(),
    }
    _write_json(run_path / "checkpoint_sweep_report.json", sweep_report)
    _write_json(run_path / "stage_eval_report.json", best_report)
    status_path = run_path / "status.json"
    status = _read_json_file(status_path)
    if status:
        status["best_checkpoint"] = str(_best_checkpoint(run_path))
        status["best_stage_eval_checkpoint"] = str(target)
        status["checkpoint_sweep_report"] = str(run_path / "checkpoint_sweep_report.json")
        status["updated_at"] = _utc_now()
        _write_json(status_path, status)
    return sweep_report


def export_policy_from_run(
    *,
    run_dir: str | Path,
    out_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    validate: bool = False,
    config: WorkerConfig | None = None,
) -> ExportResult:
    run_path = Path(run_dir)
    checkpoint = Path(checkpoint_path) if checkpoint_path else _best_checkpoint(run_path)
    if checkpoint is None:
        raise FileNotFoundError(f"no checkpoint found in {run_path}")
    config = _config_from_run_metadata(run_path, config or default_worker_config())
    return export_policy_bundle(
        out_dir,
        validate=validate,
        config=config,
        checkpoint_path=checkpoint,
        training_backend="python_pytorch_mujoco_ppo_locomotion",
        mujoco_model_hash=_read_model_hash(run_path),
        canonical_biped_bridge=_read_canonical_biped_bridge(run_path),
    )


def _config_from_run_metadata(run_path: Path, fallback: WorkerConfig) -> WorkerConfig:
    metadata = _read_json_file(run_path / "training_config.json")
    worker_config = metadata.get("worker_config") if isinstance(metadata.get("worker_config"), dict) else {}
    if not worker_config:
        return fallback

    def update_dataclass(instance: Any, cls: Any, payload: Any) -> Any:
        if not isinstance(payload, dict):
            return instance
        allowed = set(getattr(cls, "__dataclass_fields__", {}).keys())
        clean = {key: value for key, value in payload.items() if key in allowed}
        if cls is RewardConfig and isinstance(clean.get("terms"), list):
            clean["terms"] = [
                RewardTermConfig(**item) if isinstance(item, dict) else item
                for item in clean["terms"]
            ]
        if cls is CurriculumConfig and isinstance(clean.get("stages"), list):
            clean["stages"] = [
                CurriculumStageConfig(**item) if isinstance(item, dict) else item
                for item in clean["stages"]
            ]
        if cls is DomainRandomizationConfig and isinstance(clean.get("ranges"), list):
            clean["ranges"] = [
                RandomizationRange(**item) if isinstance(item, dict) else item
                for item in clean["ranges"]
            ]
        try:
            return replace(instance, **clean)
        except Exception:
            return instance

    return replace(
        fallback,
        training=update_dataclass(fallback.training, TrainingConfig, worker_config.get("training")),
        reward=update_dataclass(fallback.reward, RewardConfig, worker_config.get("reward")),
        curriculum=update_dataclass(fallback.curriculum, CurriculumConfig, worker_config.get("curriculum")),
        terrain=update_dataclass(fallback.terrain, TerrainTrainingConfig, worker_config.get("terrain")),
        domain_randomization=update_dataclass(
            fallback.domain_randomization,
            DomainRandomizationConfig,
            worker_config.get("domain_randomization"),
        ),
        export=update_dataclass(fallback.export, PolicyExportConfig, worker_config.get("export")),
    )


def train_status(run_dir: str | Path) -> dict[str, Any]:
    run_path = Path(run_dir)
    metrics_path = run_path / "training_metrics.jsonl"
    status_path = run_path / "status.json"
    run_config_path = run_path / "run_config.json"
    control_path = run_path / "control.json"
    latest_frame_path = run_path / "frames" / "latest_frame.json"
    latest_metric = _read_latest_jsonl_dict(metrics_path)
    status_json = _read_json_file(status_path) or None
    run_config = _read_json_file(run_config_path) or None
    control_json = _read_json_file(control_path) or None
    latest_frame_summary: dict[str, Any] | None = None
    latest_frame = _read_json_file(latest_frame_path)
    if latest_frame:
        latest_frame_summary = {
            "schema_id": latest_frame.get("schema_id"),
            "global_step": latest_frame.get("global_step"),
            "update_index": latest_frame.get("update_index"),
            "reward": latest_frame.get("reward"),
            "done": latest_frame.get("done"),
            "body_count": len(latest_frame.get("body_transforms", [])),
            "contact_count": len(latest_frame.get("contact_points", [])),
            "emitted_at": latest_frame.get("emitted_at"),
        }
    checkpoints = sorted((run_path / "checkpoints").glob("*.pt"))
    export_config = _config_from_run_metadata(run_path, default_worker_config()).export if run_path.exists() else default_worker_config().export
    report = {
        "schema_id": "evo_motion_train_status_v001",
        "run_dir": str(run_path),
        "exists": run_path.exists(),
        "status": status_json,
        "run_config": run_config,
        "control": control_json,
        "latest_metric": latest_metric,
        "latest_frame": latest_frame_summary,
        "checkpoint_count": len(checkpoints),
        "latest_checkpoint": str(_latest_checkpoint(run_path)) if _latest_checkpoint(run_path) else None,
        "best_checkpoint": str(_best_checkpoint(run_path)) if _best_checkpoint(run_path) else None,
        "reward_best_checkpoint": str(_reward_best_checkpoint(run_path)) if _reward_best_checkpoint(run_path) else None,
        "best_survival_checkpoint": str(_best_survival_checkpoint(run_path)) if _best_survival_checkpoint(run_path) else None,
        "best_stage_eval_checkpoint": str(_best_stage_eval_checkpoint(run_path)) if _best_stage_eval_checkpoint(run_path) else None,
        "status_path": str(status_path),
        "control_path": str(control_path),
        "frames_jsonl": str(run_path / "frames" / "rollout_frames.jsonl"),
        "export_bundle": str(run_path / export_config.bundle_dir_name),
    }
    return report


def _read_model_hash(run_dir: Path) -> str | None:
    path = run_dir / "mujoco_model_hash.json"
    if not path.exists():
        return None
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("sha256"))
    except Exception:
        return None


def _read_canonical_biped_bridge(run_dir: Path) -> CanonicalBipedBridge:
    path = run_dir / CANONICAL_BIPED_SIDECAR
    if path.exists():
        return load_canonical_biped_bridge(path)
    legacy_path = run_dir / LEGACY_CANONICAL_BIPED_SIDECAR
    if legacy_path.exists():
        return load_canonical_biped_bridge(legacy_path)
    return load_canonical_biped_bridge()
