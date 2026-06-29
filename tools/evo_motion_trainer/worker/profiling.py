from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .benchmarks import run_m5_benchmark


PROFILE_SCHEMA_ID = "evo_motion_app_profile_v001"


def capture_app_profile(
    *,
    run_dir: str | Path,
    out_dir: str | Path,
    run_benchmark: bool = False,
    benchmark_iterations: int = 3,
    benchmark_batch_size: int = 8,
    benchmark_env_steps: int = 4,
    include_mujoco: bool = True,
    hardware_profile: str | None = None,
    hardware_preset: str | None = None,
) -> dict[str, Any]:
    """Write an app-readable profile summary for concrete before/after checks."""

    run_path = Path(run_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    benchmark_report: dict[str, Any] | None = None
    if run_benchmark:
        benchmark_report = run_m5_benchmark(
            out_dir=out_path / "benchmarks",
            iterations=benchmark_iterations,
            batch_size=benchmark_batch_size,
            env_steps=benchmark_env_steps,
            include_mujoco=include_mujoco,
            hardware_profile=hardware_profile,
            hardware_preset=hardware_preset,
        )
    else:
        benchmark_report = _latest_benchmark(out_path / "benchmarks")

    status = _read_json(run_path / "status.json") or {}
    run_config = _read_json(run_path / "run_config.json") or {}
    metrics = _read_recent_jsonl(run_path / "training_metrics.jsonl", limit=8)
    latest_metric = metrics[-1] if metrics else {}
    previous_metric = metrics[-2] if len(metrics) >= 2 else {}
    latest_frame = _read_json(run_path / "frames" / "latest_frame.json") or {}

    live_throughput = _live_throughput(previous_metric, latest_metric)
    lock = _performance_lock(run_config, latest_metric, benchmark_report)
    frame_posture = _frame_posture(latest_frame)

    created_at = datetime.now(timezone.utc)
    report = {
        "schema_id": PROFILE_SCHEMA_ID,
        "created_at": created_at.isoformat(),
        "run_dir": str(run_path),
        "status_path": str(run_path / "status.json"),
        "metrics_path": str(run_path / "training_metrics.jsonl"),
        "frame_path": str(run_path / "frames" / "latest_frame.json"),
        "status": {
            "state": status.get("state"),
            "pid": status.get("pid"),
            "progress": status.get("progress"),
            "global_step": status.get("global_step"),
            "total_steps": status.get("total_steps"),
            "update_index": status.get("update_index"),
            "updated_at": status.get("updated_at"),
        },
        "run_config": {
            "hardware_profile": run_config.get("hardware_profile"),
            "rollout_steps": run_config.get("rollout_steps"),
            "rollout_env_instances": run_config.get("rollout_env_instances"),
            "rollout_step_workers": run_config.get("rollout_step_workers"),
            "effective_rollout_frames_per_update": run_config.get("effective_rollout_frames_per_update"),
            "parallel_envs": run_config.get("parallel_envs"),
            "minibatch_size": run_config.get("minibatch_size"),
            "optimizer_device": run_config.get("optimizer_device"),
            "rollout_inference_device": run_config.get("rollout_inference_device"),
            "device": run_config.get("device"),
        },
        "latest_metric": latest_metric,
        "previous_metric": previous_metric,
        "live_throughput": live_throughput,
        "frame_posture": frame_posture,
        "benchmark": _benchmark_summary(benchmark_report),
        "performance_lock": lock,
    }
    report_path = out_path / f"app_profile_{created_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    latest_path = out_path / "latest_app_profile.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    latest_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _read_recent_jsonl(path: Path, *, limit: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    items: list[dict[str, Any]] = []
    for line in reversed(lines):
        if len(items) >= limit:
            break
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except Exception:
            continue
        if isinstance(value, dict):
            items.append(value)
    return list(reversed(items))


def _latest_benchmark(directory: Path) -> dict[str, Any] | None:
    candidates = sorted(directory.glob("apple_silicon_benchmark_*.json"), key=lambda path: path.stat().st_mtime)
    for path in reversed(candidates):
        report = _read_json(path)
        if report:
            return report
    return None


def _live_throughput(previous_metric: dict[str, Any], latest_metric: dict[str, Any]) -> dict[str, Any]:
    previous_step = _float_or_none(previous_metric.get("global_step"))
    latest_step = _float_or_none(latest_metric.get("global_step"))
    previous_update = _float_or_none(previous_metric.get("update_index"))
    latest_update = _float_or_none(latest_metric.get("update_index"))
    previous_time = _parse_time(previous_metric.get("time"))
    latest_time = _parse_time(latest_metric.get("time"))
    seconds: float | None = None
    if previous_time and latest_time:
        seconds = max(0.0, (latest_time - previous_time).total_seconds())
    frames_per_second = None
    updates_per_minute = None
    if seconds and seconds > 0:
        if previous_step is not None and latest_step is not None:
            frames_per_second = (latest_step - previous_step) / seconds
        if previous_update is not None and latest_update is not None:
            updates_per_minute = (latest_update - previous_update) * 60.0 / seconds
    return {
        "window_seconds": seconds,
        "frames_per_second": frames_per_second,
        "updates_per_minute": updates_per_minute,
    }


def _performance_lock(
    run_config: dict[str, Any],
    latest_metric: dict[str, Any],
    benchmark_report: dict[str, Any] | None,
) -> dict[str, Any]:
    effective_envs = _float_or_none(latest_metric.get("effective_parallel_envs"))
    rollout_frames = _float_or_none(latest_metric.get("rollout_frames"))
    decision_steps = _float_or_none(latest_metric.get("rollout_decision_steps"))
    gain_vs_single = None
    if rollout_frames is not None and decision_steps and decision_steps > 0:
        gain_vs_single = rollout_frames / decision_steps
    if effective_envs is None:
        effective_envs = _float_or_none(run_config.get("rollout_env_instances"))
    selected_device = str(latest_metric.get("device") or run_config.get("optimizer_device") or "")
    benchmark = _benchmark_summary(benchmark_report)
    mps_available = bool(benchmark.get("mps_available")) if benchmark else None
    passed = (
        selected_device == "mps"
        and (effective_envs or 0.0) >= 2.0
        and (gain_vs_single or 0.0) >= 2.0
    )
    return {
        "passed": passed,
        "summary": _lock_summary(selected_device, effective_envs, gain_vs_single, rollout_frames, benchmark),
        "selected_device": selected_device or None,
        "effective_parallel_envs": effective_envs,
        "rollout_frames_per_update": rollout_frames,
        "rollout_decision_steps_per_update": decision_steps,
        "rollout_gain_vs_single_env": gain_vs_single,
        "mps_available": mps_available,
        "benchmark_report_path": benchmark.get("report_path") if benchmark else None,
    }


def _lock_summary(
    selected_device: str,
    effective_envs: float | None,
    gain_vs_single: float | None,
    rollout_frames: float | None,
    benchmark: dict[str, Any],
) -> str:
    device = selected_device or "unknown"
    envs = _format_number(effective_envs)
    gain = _format_number(gain_vs_single)
    frames = _format_number(rollout_frames)
    update_ms = _format_number(benchmark.get("mps_update_probe_ms_median") if benchmark else None)
    return f"{device} optimizer, {envs} effective envs, {gain}x rollout frames/update, {frames} frames/update, MPS update {update_ms} ms"


def _benchmark_summary(report: dict[str, Any] | None) -> dict[str, Any]:
    if not report:
        return {}
    measurements = report.get("measurements") if isinstance(report.get("measurements"), dict) else {}
    recommendation = report.get("recommendation") if isinstance(report.get("recommendation"), dict) else {}
    return {
        "schema_id": report.get("schema_id"),
        "created_at": report.get("created_at"),
        "report_path": report.get("report_path"),
        "cpu_env_step_ms_median": measurements.get("cpu_env_step_ms_median"),
        "observation_reward_vector_pack_ms_median": measurements.get("observation_reward_vector_pack_ms_median"),
        "cpu_policy_probe_ms_median": measurements.get("cpu_policy_probe_ms_median"),
        "mps_policy_probe_ms_median": measurements.get("mps_policy_probe_ms_median"),
        "mps_update_probe_ms_median": measurements.get("mps_update_probe_ms_median"),
        "mps_to_cpu_sync_probe_ms_median": measurements.get("mps_to_cpu_sync_probe_ms_median"),
        "torch_available": measurements.get("torch_available"),
        "mps_available": measurements.get("mps_available"),
        "mujoco_env_available": measurements.get("mujoco_env_available"),
        "recommended_rollout_env_instances": recommendation.get("recommended_rollout_env_instances"),
        "recommended_rollout_step_workers": recommendation.get("recommended_rollout_step_workers"),
        "recommended_parallel_envs": recommendation.get("recommended_parallel_envs"),
        "rollout_policy_mode": recommendation.get("rollout_policy_mode"),
    }


def _frame_posture(frame: dict[str, Any]) -> dict[str, Any]:
    transforms = frame.get("body_transforms") if isinstance(frame.get("body_transforms"), list) else []
    heights: list[float] = []
    for item in transforms:
        if not isinstance(item, dict):
            continue
        position = item.get("position")
        if isinstance(position, list) and len(position) >= 3:
            value = _float_or_none(position[2])
            if value is not None:
                heights.append(value)
    com = frame.get("center_of_mass") if isinstance(frame.get("center_of_mass"), list) else []
    com_z = _float_or_none(com[2]) if len(com) >= 3 else None
    z_min = min(heights) if heights else None
    z_max = max(heights) if heights else None
    terrain_z = None
    terrain = frame.get("terrain_grid") if isinstance(frame.get("terrain_grid"), list) else []
    if terrain and isinstance(terrain[0], list) and len(terrain[0]) >= 3:
        terrain_z = _float_or_none(terrain[0][2])
    upright = bool((z_max or 0.0) > 1.1 and (com_z or 0.0) > 0.75)
    return {
        "emitted_at": frame.get("emitted_at"),
        "global_step": frame.get("global_step"),
        "update_index": frame.get("update_index"),
        "body_count": len(transforms),
        "contact_count": len(frame.get("contact_points", []) if isinstance(frame.get("contact_points"), list) else []),
        "z_min": z_min,
        "z_max": z_max,
        "com_z": com_z,
        "terrain_z": terrain_z,
        "upright": upright,
        "stance": frame.get("stance"),
    }


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception:
        return None


def _float_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except Exception:
        return None
    return result if math.isfinite(result) else None


def _format_number(value: Any) -> str:
    number = _float_or_none(value)
    if number is None:
        return "n/a"
    if abs(number) >= 100:
        return f"{number:.0f}"
    if abs(number) >= 10:
        return f"{number:.1f}"
    return f"{number:.2f}"
