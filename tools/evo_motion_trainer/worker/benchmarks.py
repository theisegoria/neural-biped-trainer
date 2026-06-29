from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .hardware import detect_training_hardware_profile
from .schemas import ACTION_OUTPUT_DIM, OBS_INPUT_DIM


def parse_benchmark_report(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"benchmark report must be a JSON object: {path}")
    return value


def _median_ms(samples: list[float]) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _time_loop(iterations: int, work: Callable[[], None]) -> float:
    samples: list[float] = []
    for _ in range(max(1, int(iterations))):
        start = time.perf_counter()
        work()
        samples.append((time.perf_counter() - start) * 1000.0)
    return _median_ms(samples)


def run_m5_benchmark(
    *,
    out_dir: str | Path,
    iterations: int = 5,
    batch_size: int = 4,
    env_steps: int = 8,
    include_mujoco: bool = True,
    hardware_profile: str | None = None,
    hardware_preset: str | None = None,
) -> dict[str, Any]:
    """Write a non-promoting Apple Silicon throughput probe.

    The historical command name is kept for compatibility, but the report now
    measures the split that matters for M1-M5: CPU MuJoCo rollout, batched Torch
    policy inference, MPS update cost, MPS->CPU sync cost, and NumPy vector math
    used by observation/reward packing.
    """

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    profile = detect_training_hardware_profile(hardware_profile, hardware_preset)

    vector_pack_ms = _time_loop(
        iterations,
        lambda: _numpy_vector_pack_probe(max(1, int(batch_size))),
    )
    cpu_policy_ms: float | None = None
    mps_ms: float | None = None
    mps_update_ms: float | None = None
    mps_sync_ms: float | None = None
    torch_available = False
    mps_available = False
    try:
        import torch

        torch_available = True
        cpu_policy_ms = _policy_inference_probe(torch, "cpu", iterations=iterations, batch_size=batch_size)
        mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if mps_available:
            mps_ms = _policy_inference_probe(torch, "mps", iterations=iterations, batch_size=batch_size)
            mps_update_ms = _mps_update_probe(torch, iterations=iterations, batch_size=max(16, int(batch_size)))
            mps_sync_ms = _mps_sync_probe(torch, iterations=iterations, batch_size=max(16, int(batch_size)))
    except Exception:
        mps_ms = None

    mujoco_env_available = False
    mujoco_error: str | None = None
    cpu_env_step_ms: float | None = None
    if include_mujoco:
        try:
            cpu_env_step_ms = _mujoco_step_probe(iterations=iterations, env_steps=max(1, int(env_steps)))
            mujoco_env_available = True
        except Exception as exc:
            mujoco_error = str(exc)

    rollout_policy_mode = "cpu_rollout_policy"
    if (
        mps_ms is not None
        and mps_sync_ms is not None
        and cpu_policy_ms is not None
        and (mps_ms + mps_sync_ms) < cpu_policy_ms * 0.65
    ):
        rollout_policy_mode = "mps_per_step"

    target_env_instances = int(profile.recommended_rollout_env_instances)
    if cpu_env_step_ms is not None and cpu_env_step_ms > 6.0:
        target_env_instances = max(1, min(target_env_instances, 4))

    report = {
        "schema_id": "evo_motion_apple_silicon_benchmark_v002",
        "legacy_schema_id": "evo_motion_m5_benchmark_v001",
        "non_promoting": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "apple_silicon_native": platform.machine().lower() in {"arm64", "aarch64"},
        },
        "hardware_profile": profile.to_dict(),
        "inputs": {
            "iterations": int(max(1, iterations)),
            "batch_size": int(max(1, batch_size)),
            "env_steps": int(max(1, env_steps)),
            "include_mujoco": bool(include_mujoco),
        },
        "measurements": {
            "cpu_env_step_ms_median": cpu_env_step_ms,
            "observation_reward_vector_pack_ms_median": vector_pack_ms,
            "cpu_policy_probe_ms_median": cpu_policy_ms,
            "mps_policy_probe_ms_median": mps_ms,
            "mps_update_probe_ms_median": mps_update_ms,
            "mps_to_cpu_sync_probe_ms_median": mps_sync_ms,
            "torch_available": torch_available,
            "mps_available": mps_available,
            "mujoco_env_available": mujoco_env_available,
            "mujoco_error": mujoco_error,
        },
        "recommendation": {
            "rollout_backend": "batched_mujoco_cpu_rollout_plus_mps_update",
            "rollout_policy_mode": rollout_policy_mode,
            "recommended_rollout_steps": profile.recommended_rollout_steps,
            "recommended_minibatch_size": profile.recommended_minibatch_size,
            "recommended_parallel_envs": profile.recommended_parallel_envs,
            "recommended_rollout_env_instances": target_env_instances,
            "recommended_rollout_step_workers": profile.recommended_rollout_step_workers,
            "recommended_checkpoint_interval_updates": profile.recommended_checkpoint_interval_updates,
            "ane_role": profile.neural_engine_role,
        },
    }
    report_path = out_path / f"apple_silicon_benchmark_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _numpy_vector_pack_probe(batch_size: int) -> None:
    try:
        import numpy as np
    except Exception:
        sum(index * index for index in range(max(1, int(batch_size)) * 4096))
        return
    rows = max(1, int(batch_size))
    positions = np.arange(rows * 74 * 3, dtype=np.float32).reshape(rows, 74, 3)
    velocities = np.sin(positions * np.float32(0.001)).astype(np.float32, copy=False)
    heights = positions[:, :, 2]
    centered = positions - positions.mean(axis=1, keepdims=True)
    packed = np.concatenate(
        [
            centered[:, :16, :].reshape(rows, -1),
            velocities[:, :16, :].reshape(rows, -1),
            heights[:, :32],
        ],
        axis=1,
    )
    _ = float(np.linalg.norm(packed, axis=1).mean())


def _policy_inference_probe(torch_module: Any, device_name: str, *, iterations: int, batch_size: int) -> float:
    device = torch_module.device(device_name)
    model = torch_module.nn.Sequential(
        torch_module.nn.Linear(OBS_INPUT_DIM, 128),
        torch_module.nn.Tanh(),
        torch_module.nn.Linear(128, 128),
        torch_module.nn.Tanh(),
        torch_module.nn.Linear(128, ACTION_OUTPUT_DIM),
        torch_module.nn.Tanh(),
    ).to(device)
    inputs = torch_module.randn((max(1, int(batch_size)), OBS_INPUT_DIM), device=device)

    def work() -> None:
        with torch_module.inference_mode():
            output = model(inputs)
            if device_name == "mps" and hasattr(torch_module, "mps"):
                torch_module.mps.synchronize()
            _ = output

    return _time_loop(iterations, work)


def _mps_update_probe(torch_module: Any, *, iterations: int, batch_size: int) -> float:
    device = torch_module.device("mps")
    model = torch_module.nn.Sequential(
        torch_module.nn.Linear(OBS_INPUT_DIM, 128),
        torch_module.nn.Tanh(),
        torch_module.nn.Linear(128, ACTION_OUTPUT_DIM),
    ).to(device)
    optimizer = torch_module.optim.Adam(model.parameters(), lr=3.0e-4)
    inputs = torch_module.randn((max(1, int(batch_size)), OBS_INPUT_DIM), device=device)
    targets = torch_module.zeros((max(1, int(batch_size)), ACTION_OUTPUT_DIM), device=device)

    def work() -> None:
        optimizer.zero_grad(set_to_none=True)
        loss = torch_module.nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        if hasattr(torch_module, "mps"):
            torch_module.mps.synchronize()

    return _time_loop(iterations, work)


def _mps_sync_probe(torch_module: Any, *, iterations: int, batch_size: int) -> float:
    device = torch_module.device("mps")
    tensor = torch_module.randn((max(1, int(batch_size)), OBS_INPUT_DIM), device=device)

    def work() -> None:
        value = tensor.mean(dim=1)
        _ = value.detach().cpu()
        if hasattr(torch_module, "mps"):
            torch_module.mps.synchronize()

    return _time_loop(iterations, work)


def _mujoco_step_probe(*, iterations: int, env_steps: int) -> float:
    from .envs.biped_env import BipedEnvConfig, BipedMuJoCoEnv

    env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=True, max_episode_steps=max(16, env_steps + 2)))
    action = [0.0] * env.config.action_dim

    def work() -> None:
        env.reset()
        for _ in range(max(1, env_steps)):
            _, _, done, _ = env.step(action)
            if done:
                env.reset()

    total_ms = _time_loop(iterations, work)
    return total_ms / max(1, env_steps)
