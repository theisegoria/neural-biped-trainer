from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TrainingHardwareProfile:
    schema_id: str = "evo_motion_training_hardware_profile_v001"
    profile_id: str = "portable"
    preset_id: str = "portable"
    profile_version: int = 1
    backend: str = "single_env_mujoco_cpu"
    recommended_rollout_steps: int = 512
    recommended_minibatch_size: int = 512
    recommended_additional_steps: int = 1_048_576
    recommended_frame_sample_interval: int = 8
    recommended_status_interval_steps: int = 16
    recommended_control_poll_interval_steps: int = 4
    recommended_checkpoint_interval_updates: int = 1
    rollout_policy_mode: str = "auto"
    recommended_parallel_envs: int = 1
    recommended_rollout_env_instances: int = 1
    recommended_rollout_step_workers: int = 1
    neural_engine_role: str = "optional_runtime_inference_sidecar_not_pytorch_training"
    capabilities: dict[str, Any] = field(
        default_factory=lambda: {
            "arm64_native_required": True,
            "mps_training": False,
            "neon_simd": False,
            "accelerate_framework": False,
            "neural_engine_pytorch_training": False,
            "coreml_runtime_inference_sidecar": True,
        }
    )
    optimization_notes: tuple[str, ...] = (
        "PyTorch MPS is used for actor/critic optimization.",
        "MuJoCo rollout stays CPU-backed; batch real env instances conservatively.",
        "Core ML / ANE is a runtime inference sidecar after actor export, not a training backend.",
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "profile_id": self.profile_id,
            "preset_id": self.preset_id,
            "profile_version": self.profile_version,
            "backend": self.backend,
            "recommended_rollout_steps": self.recommended_rollout_steps,
            "recommended_minibatch_size": self.recommended_minibatch_size,
            "recommended_additional_steps": self.recommended_additional_steps,
            "recommended_frame_sample_interval": self.recommended_frame_sample_interval,
            "recommended_status_interval_steps": self.recommended_status_interval_steps,
            "recommended_control_poll_interval_steps": self.recommended_control_poll_interval_steps,
            "recommended_checkpoint_interval_updates": self.recommended_checkpoint_interval_updates,
            "rollout_policy_mode": self.rollout_policy_mode,
            "recommended_parallel_envs": self.recommended_parallel_envs,
            "recommended_rollout_env_instances": self.recommended_rollout_env_instances,
            "recommended_rollout_step_workers": self.recommended_rollout_step_workers,
            "neural_engine_role": self.neural_engine_role,
            "capabilities": dict(self.capabilities),
            "optimization_notes": list(self.optimization_notes),
        }


def _apple_capabilities(*, mps_training: bool) -> dict[str, Any]:
    return {
        "arm64_native_required": True,
        "mps_training": bool(mps_training),
        "neon_simd": True,
        "accelerate_framework": True,
        "neural_engine_pytorch_training": False,
        "coreml_runtime_inference_sidecar": True,
        "coreml_compute_units": ["cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all"],
    }


def _profile_alias(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized in {"m1", "m1_pro", "m1_max", "m1_ultra", "m2", "m2_pro", "m2_max", "m2_ultra"}:
        return "m1_m2_apple_silicon"
    if normalized in {"m3", "m3_pro", "m3_max", "m4", "m4_pro", "m4_max"}:
        return "m3_m4_apple_silicon"
    if normalized in {"m5", "m5_mbp", "m5_macbook_pro", "apple_m5"}:
        return "m5_mbp"
    if normalized in {"apple", "apple_silicon", "arm64"}:
        return "apple_silicon"
    return normalized


def _profile_from_brand_string(value: str) -> str | None:
    normalized = value.lower().replace("-", " ")
    if "apple m5" in normalized or " m5" in normalized:
        return "m5_mbp"
    if any(token in normalized for token in ("apple m4", " m4", "apple m3", " m3")):
        return "m3_m4_apple_silicon"
    if any(token in normalized for token in ("apple m2", " m2", "apple m1", " m1")):
        return "m1_m2_apple_silicon"
    return None


def _darwin_brand_string() -> str:
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=False,
            capture_output=True,
            text=True,
            timeout=0.25,
        )
    except Exception:
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def detect_training_hardware_profile(
    requested_profile_override: str | None = None,
    requested_preset_override: str | None = None,
) -> TrainingHardwareProfile:
    """Return stable training defaults for the local neural biped worker.

    PyTorch PPO training remains MPS/CPU-backed. The Apple Neural Engine is
    recorded only as a possible runtime inference sidecar so tool output cannot
    imply an unsupported PPO training backend.
    """

    requested_profile = _profile_alias(requested_profile_override or os.environ.get("EVO_MOTION_HARDWARE_PROFILE", ""))
    if requested_profile:
        profile_id = requested_profile
    else:
        machine = platform.machine().lower()
        processor = platform.processor().lower()
        version = platform.mac_ver()[0]
        apple_silicon = machine in {"arm64", "aarch64"} or "arm" in processor
        brand_profile = _profile_from_brand_string(_darwin_brand_string()) if apple_silicon else None
        profile_id = brand_profile or ("apple_silicon" if apple_silicon and version else "unsupported_non_apple_silicon")

    requested_preset = (requested_preset_override or os.environ.get("EVO_MOTION_HARDWARE_PRESET", "")).strip().lower().replace("-", "_")
    if requested_preset:
        preset_id = requested_preset
    elif profile_id == "m5_mbp":
        preset_id = "m5_balanced"
    elif profile_id == "m3_m4_apple_silicon":
        preset_id = "m3_m4_balanced"
    elif profile_id in {"m1_m2_apple_silicon", "apple_silicon"}:
        preset_id = "m1_m2_balanced"
    else:
        preset_id = "unsupported"

    if preset_id == "m5_throughput":
        return TrainingHardwareProfile(
            profile_id=profile_id,
            preset_id="m5_throughput",
            backend="batched_mujoco_cpu_rollout_plus_mps_update",
            recommended_rollout_steps=4096,
            recommended_minibatch_size=4096,
            recommended_additional_steps=1_048_576,
            recommended_frame_sample_interval=64,
            recommended_status_interval_steps=128,
            recommended_control_poll_interval_steps=4,
            recommended_checkpoint_interval_updates=4,
            rollout_policy_mode="cpu_rollout_policy",
            recommended_parallel_envs=1024,
            recommended_rollout_env_instances=8,
            recommended_rollout_step_workers=4,
            capabilities=_apple_capabilities(mps_training=True),
        )

    if preset_id == "m5_balanced" or profile_id == "m5_mbp":
        return TrainingHardwareProfile(
            profile_id=profile_id,
            preset_id="m5_balanced",
            backend="batched_mujoco_cpu_rollout_plus_mps_update",
            recommended_rollout_steps=2048,
            recommended_minibatch_size=2048,
            recommended_additional_steps=1_048_576,
            recommended_frame_sample_interval=32,
            recommended_status_interval_steps=64,
            recommended_control_poll_interval_steps=4,
            recommended_checkpoint_interval_updates=2,
            rollout_policy_mode="cpu_rollout_policy",
            recommended_parallel_envs=256,
            recommended_rollout_env_instances=4,
            recommended_rollout_step_workers=2,
            capabilities=_apple_capabilities(mps_training=True),
        )

    if preset_id == "m3_m4_balanced":
        return TrainingHardwareProfile(
            profile_id=profile_id,
            preset_id="m3_m4_balanced",
            backend="batched_mujoco_cpu_rollout_plus_mps_update",
            recommended_rollout_steps=2048,
            recommended_minibatch_size=2048,
            recommended_additional_steps=524_288,
            recommended_frame_sample_interval=32,
            recommended_status_interval_steps=64,
            recommended_control_poll_interval_steps=4,
            recommended_checkpoint_interval_updates=2,
            rollout_policy_mode="cpu_rollout_policy",
            recommended_parallel_envs=256,
            recommended_rollout_env_instances=3,
            recommended_rollout_step_workers=2,
            capabilities=_apple_capabilities(mps_training=True),
        )

    if preset_id == "m1_m2_balanced":
        return TrainingHardwareProfile(
            profile_id=profile_id,
            preset_id="m1_m2_balanced",
            backend="batched_mujoco_cpu_rollout_plus_mps_update",
            recommended_rollout_steps=1024,
            recommended_minibatch_size=1024,
            recommended_additional_steps=262_144,
            recommended_frame_sample_interval=24,
            recommended_status_interval_steps=48,
            recommended_control_poll_interval_steps=4,
            recommended_checkpoint_interval_updates=2,
            rollout_policy_mode="cpu_rollout_policy",
            recommended_parallel_envs=128,
            recommended_rollout_env_instances=2,
            recommended_rollout_step_workers=1,
            capabilities=_apple_capabilities(mps_training=True),
        )

    return TrainingHardwareProfile(
        profile_id=profile_id,
        preset_id="unsupported",
        backend="unsupported_non_apple_silicon",
        capabilities={
            "arm64_native_required": True,
            "mps_training": False,
            "neon_simd": False,
            "accelerate_framework": False,
            "neural_engine_pytorch_training": False,
            "coreml_runtime_inference_sidecar": False,
        },
        optimization_notes=(
            "Neural Biped Trainer is Apple Silicon native only.",
            "Install and run the tool on arm64 macOS with PyTorch MPS.",
        ),
    )
