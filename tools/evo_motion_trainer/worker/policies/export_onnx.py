from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .actor_critic import DependencyError, build_actor_critic, require_torch
from ..checkpointing import load_training_checkpoint
from ..config import WorkerConfig, default_worker_config, to_jsonable
from ..canonical_biped_config import (
    CANONICAL_BIPED_HASH_SIDECAR,
    CANONICAL_BIPED_SIDECAR,
    CanonicalBipedBridge,
    load_canonical_biped_bridge,
    source_joint_name,
    write_canonical_biped_bridge,
)
from ..schemas import ACTION_OUTPUT_DIM, OBS_INPUT_DIM, build_action_schema, build_observation_schema
from ..schemas.action_schema import CONTROLLED_JOINTS, GAIN_GROUPS
from ..schemas.obs_schema import CANONICAL_BIPED_JOINTS
from .policy_router import movement_policy_manifest


@dataclass(frozen=True)
class ExportResult:
    bundle_dir: Path
    policy_path: Path
    validation_report: dict[str, Any]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    commit = result.stdout.strip()
    return commit or None


def _device_name(torch_module: Any) -> str:
    if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
        return "mps"
    return "cpu"


def _make_dummy_batch(torch_module: Any, input_dim: int) -> Any:
    values = torch_module.linspace(-0.5, 0.5, steps=4 * input_dim, dtype=torch_module.float32)
    return values.reshape(4, input_dim)


def _build_policy_json(
    config: WorkerConfig,
    policy_hash: str,
    *,
    training_backend: str,
    mujoco_model_hash: str | None,
    canonical_biped_bridge: CanonicalBipedBridge,
    notes: str,
) -> dict[str, Any]:
    training = config.training
    export = config.export
    return {
        "policy_name": export.policy_name,
        "policy_version": export.policy_version,
        "policy_type": export.policy_type,
        "skeleton_id": canonical_biped_bridge.skeleton_id,
        "action_type": export.action_type,
        "runtime_policy_kind": export.runtime_policy_kind,
        "runtime_physics_authoring": export.runtime_physics_authoring,
        "recommended_policy_tick_hz": export.recommended_policy_tick_hz,
        "minimum_policy_tick_hz": export.minimum_policy_tick_hz,
        "max_runtime_bipeds_per_batch": export.max_runtime_bipeds_per_batch,
        "supports_batched_inference": export.supports_batched_inference,
        "supports_runtime_lod": export.supports_runtime_lod,
        "requires_full_body_physics_runtime": export.requires_full_body_physics_runtime,
        "observation_hz": training.observation_hz,
        "action_hz": training.action_hz,
        "expected_sim_timestep": training.expected_sim_timestep,
        "input_tensor_name": export.input_tensor_name,
        "output_tensor_name": export.output_tensor_name,
        "input_dim": training.input_dim,
        "output_dim": training.output_dim,
        "recurrent": training.recurrent,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "training_backend": training_backend,
        "mujoco_model_hash": mujoco_model_hash,
        "canonical_biped_config_schema_id": canonical_biped_bridge.schema_id,
        "canonical_biped_config_sha256": canonical_biped_bridge.sha256,
        "canonical_biped_asset_uri": canonical_biped_bridge.asset_uri,
        "canonical_biped_skeleton_id": canonical_biped_bridge.skeleton_id,
        "canonical_biped_training_manifest_hash": canonical_biped_bridge.training_manifest_hash,
        "policy_sha256": policy_hash,
        "obs_schema_id": config.training.observation_schema_id,
        "action_schema_id": config.training.action_schema_id,
        "notes": notes,
    }


def _normalization_stats() -> dict[str, Any]:
    return {
        "schema_id": "evo_motion_normalization_stats_v001",
        "input_dim": OBS_INPUT_DIM,
        "observation_mean": [0.0] * OBS_INPUT_DIM,
        "observation_std": [1.0] * OBS_INPUT_DIM,
        "clamp_min": [-5.0] * OBS_INPUT_DIM,
        "clamp_max": [5.0] * OBS_INPUT_DIM,
        "categorical_encoding": {
            "desired_stance_one_hot": ["stand", "crouch", "airborne", "recover"],
            "ragdoll_state_one_hot": ["none", "partial", "fallen"],
            "terrain_material_tags": ["water", "mud", "rock", "sand", "gravel"],
        },
    }


def _joint_map(canonical_biped_bridge: CanonicalBipedBridge) -> dict[str, Any]:
    runtime_mapping = {
        name: {"policy_joint": name, "required": True}
        for name in CONTROLLED_JOINTS
    }
    for control in canonical_biped_bridge.policy_control_map:
        source_joint = source_joint_name(control)
        runtime_mapping[str(control["policy_joint"])] = {
            "policy_joint": str(control["policy_joint"]),
            "source_joint": source_joint,
            "mujoco_joint": str(control["mujoco_joint"]),
            "action_index": int(control["action_index"]),
            "pd_kp": float(control["kp"]),
            "required": True,
        }
    full_control_map = list(canonical_biped_bridge.data.get("full_policy_control_map", []))
    dof_runtime_mapping = {
        f'{source_joint_name(control)}.{control["component"]}': {
            "policy_joint": str(control["policy_joint"]),
            "source_joint": source_joint_name(control),
            "component": str(control["component"]),
            "mujoco_joint": str(control["mujoco_joint"]),
            "action_index": int(control["action_index"]),
            "pd_kp": float(control["kp"]),
            "limit_rad": [float(control["limit_rad"][0]), float(control["limit_rad"][1])],
            "required": True,
        }
        for control in full_control_map
    }
    return {
        "schema_id": "evo_motion_joint_map_v001",
        "skeleton_id": canonical_biped_bridge.skeleton_id,
        "asset_uri": canonical_biped_bridge.asset_uri,
        "canonical_biped_config_schema_id": canonical_biped_bridge.schema_id,
        "canonical_biped_config_sha256": canonical_biped_bridge.sha256,
        "canonical_biped_training_manifest_hash": canonical_biped_bridge.training_manifest_hash,
        "canonical_joint_order": CANONICAL_BIPED_JOINTS,
        "controlled_joints": CONTROLLED_JOINTS,
        "canonical_training_dof_count": int(canonical_biped_bridge.data["training_manifest"]["training_dof_count"]),
        "full_policy_control_map": full_control_map,
        "gain_groups": GAIN_GROUPS,
        "runtime_mapping": runtime_mapping,
        "dof_runtime_mapping": dof_runtime_mapping,
    }


def validate_policy_onnx(
    policy_path: Path,
    pytorch_output: Any,
    dummy_batch: Any,
    config: WorkerConfig,
) -> dict[str, Any]:
    onnx_check: dict[str, Any] = {"available": False, "passed": False, "reason": "onnx package unavailable"}
    try:
        import onnx

        model = onnx.load(str(policy_path))
        onnx.checker.check_model(model)
        input_names = [item.name for item in model.graph.input]
        output_names = [item.name for item in model.graph.output]
        names_ok = (
            config.export.input_tensor_name in input_names
            and config.export.output_tensor_name in output_names
        )
        onnx_check = {
            "available": True,
            "passed": names_ok,
            "reason": "ok" if names_ok else "expected input/output tensor names not found",
            "input_names": input_names,
            "output_names": output_names,
        }
    except Exception as exc:
        onnx_check = {
            "available": False,
            "passed": False,
            "reason": f"ONNX graph check failed: {exc}",
        }

    try:
        import onnxruntime as ort
    except Exception as exc:
        return {
            "schema_id": "evo_motion_validation_report_v001",
            "validated": False,
            "passed": False,
            "skipped": True,
            "reason": f"ONNX Runtime unavailable: {exc}",
            "onnx_check": onnx_check,
            "max_absolute_error": None,
            "mean_absolute_error": None,
            "threshold": config.export.validation_threshold,
        }

    import numpy as np

    session = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    onnx_output = session.run(
        [config.export.output_tensor_name],
        {config.export.input_tensor_name: dummy_batch.detach().cpu().numpy()},
    )[0]
    expected = pytorch_output.detach().cpu().numpy()
    diff = np.abs(expected - onnx_output)
    max_error = float(diff.max())
    mean_error = float(diff.mean())
    error_ok = max_error <= config.export.validation_threshold
    passed = error_ok and bool(onnx_check["passed"])
    return {
        "schema_id": "evo_motion_validation_report_v001",
        "validated": True,
        "passed": passed,
        "skipped": False,
        "reason": "ok" if passed else "ONNX graph check or max absolute error exceeded threshold",
        "onnx_check": onnx_check,
        "max_absolute_error": max_error,
        "mean_absolute_error": mean_error,
        "threshold": config.export.validation_threshold,
        "output_shape": [int(value) for value in onnx_output.shape],
        "providers": session.get_providers(),
    }


def validate_coreml_runtime_sidecar(
    policy_path: Path,
    *,
    config: WorkerConfig | None = None,
) -> dict[str, Any]:
    """Report optional Core ML readiness without implying a PPO training path."""

    resolved_config = config or default_worker_config()
    policy_exists = Path(policy_path).exists()
    coremltools_available = False
    coremltools_version: str | None = None
    coreml_runtime_available = False
    coreml_reason = "coremltools not installed; runtime sidecar remains metadata-only"
    try:
        import coremltools as ct  # type: ignore

        coremltools_available = True
        coremltools_version = str(getattr(ct, "__version__", "unknown"))
        coreml_runtime_available = True
        coreml_reason = "Core ML conversion tooling is importable; use computeUnits=all or cpuAndNeuralEngine for accepted actor inference validation."
    except Exception as exc:
        coreml_reason = f"coremltools unavailable: {exc}"
    return {
        "schema_id": "evo_motion_coreml_runtime_report_v001",
        "policy_path": str(policy_path),
        "policy_exists": policy_exists,
        "available": bool(coreml_runtime_available and policy_exists),
        "validated": False,
        "passed": True,
        "skipped": True,
        "provider_role": "optional_runtime_inference_sidecar_not_training",
        "training_backend": resolved_config.training.python_backend,
        "coremltools_available": coremltools_available,
        "coremltools_version": coremltools_version,
        "recommended_compute_units": ["all", "cpuAndNeuralEngine", "cpuAndGPU", "cpuOnly"],
        "neural_engine_pytorch_training": False,
        "sidecar_targets": {
            "mlpackage": str(Path(policy_path).with_suffix(".mlpackage")),
            "validation_report": str(Path(policy_path).with_suffix(".coreml_runtime.json")),
        },
        "reason": (
            coreml_reason
            if policy_exists
            else "policy file missing; Core ML sidecar validation skipped"
        ),
    }


def _export_actor_to_onnx(
    torch_module: Any,
    actor: Any,
    dummy_batch: Any,
    policy_path: Path,
    config: WorkerConfig,
) -> None:
    kwargs: dict[str, Any] = {
        "input_names": [config.export.input_tensor_name],
        "output_names": [config.export.output_tensor_name],
        "dynamic_axes": {
            config.export.input_tensor_name: {0: "batch"},
            config.export.output_tensor_name: {0: "batch"},
        },
        "opset_version": 18,
    }
    signature = inspect.signature(torch_module.onnx.export)
    if "dynamo" in signature.parameters:
        kwargs["dynamo"] = False
    torch_module.onnx.export(actor, dummy_batch, policy_path, **kwargs)


def export_dummy_policy_bundle(
    out_dir: str | Path,
    *,
    validate: bool = False,
    config: WorkerConfig | None = None,
) -> ExportResult:
    return export_policy_bundle(
        out_dir,
        validate=validate,
        config=config,
        checkpoint_path=None,
        training_backend="python_pytorch_mujoco_phase1_dummy",
        mujoco_model_hash=None,
        notes="Dummy actor export. Critic is training-only and is not included in policy.onnx.",
    )


def export_policy_bundle(
    out_dir: str | Path,
    *,
    validate: bool = False,
    config: WorkerConfig | None = None,
    checkpoint_path: str | Path | None = None,
    training_backend: str = "python_pytorch_mujoco_ppo_locomotion",
    mujoco_model_hash: str | None = None,
    canonical_biped_bridge: CanonicalBipedBridge | None = None,
    notes: str = "Actor export from PPO checkpoint. Critic is training-only and is not included in policy.onnx.",
) -> ExportResult:
    config = config or default_worker_config()
    canonical_biped_bridge = canonical_biped_bridge or load_canonical_biped_bridge()
    torch_module = require_torch()

    if config.training.input_dim != OBS_INPUT_DIM:
        raise ValueError("training input_dim does not match observation schema")
    if config.training.output_dim != ACTION_OUTPUT_DIM:
        raise ValueError("training output_dim does not match action schema")

    torch_module.manual_seed(config.training.seed)
    # Keep ONNX export on CPU for maximum exporter/provider compatibility.
    # PPO training can still prefer MPS later when rollout/update loops exist.
    device = torch_module.device("cpu")
    model = build_actor_critic(
        input_dim=config.training.input_dim,
        output_dim=config.training.output_dim,
        hidden_dim=config.training.hidden_dim,
        actor_layers=tuple(config.training.actor_layers),
        critic_layers=tuple(config.training.critic_layers),
    ).to(device)
    if checkpoint_path is not None:
        load_training_checkpoint(
            checkpoint_path,
            torch_module=torch_module,
            model=model,
            optimizer=None,
            map_location="cpu",
        )
    model.eval()

    dummy_batch = _make_dummy_batch(torch_module, config.training.input_dim).to(device)
    actor = model.actor_module().to(device)
    actor.eval()
    with torch_module.no_grad():
        pytorch_output = actor(dummy_batch)

    bundle_dir = Path(out_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    policy_path = bundle_dir / "policy.onnx"

    try:
        _export_actor_to_onnx(torch_module, actor, dummy_batch, policy_path, config)
    except Exception as exc:
        raise DependencyError(
            "PyTorch ONNX export failed. Ensure the worker environment has the "
            f"required ONNX export dependencies installed. Original error: {exc}"
        ) from exc

    validation_report = (
        validate_policy_onnx(policy_path, pytorch_output, dummy_batch, config)
        if validate
        else {
            "schema_id": "evo_motion_validation_report_v001",
            "validated": False,
            "passed": False,
            "skipped": True,
            "reason": "validation not requested",
            "onnx_check": None,
            "max_absolute_error": None,
            "mean_absolute_error": None,
            "threshold": config.export.validation_threshold,
        }
    )

    policy_hash = _sha256_file(policy_path)
    _write_json(bundle_dir / "obs_schema.json", build_observation_schema())
    _write_json(bundle_dir / "action_schema.json", build_action_schema())
    _write_json(bundle_dir / "joint_map.json", _joint_map(canonical_biped_bridge))
    write_canonical_biped_bridge(bundle_dir / CANONICAL_BIPED_SIDECAR, canonical_biped_bridge)
    _write_json(
        bundle_dir / CANONICAL_BIPED_HASH_SIDECAR,
        {
            "schema_id": "neural_biped_training_manifest_hash_v001",
            "sha256": canonical_biped_bridge.sha256,
            "asset_uri": canonical_biped_bridge.asset_uri,
            "skeleton_id": canonical_biped_bridge.skeleton_id,
            "training_manifest_hash": canonical_biped_bridge.training_manifest_hash,
        },
    )
    _write_json(bundle_dir / "normalization_stats.json", _normalization_stats())
    _write_json(bundle_dir / "training_config.json", to_jsonable(config.training))
    _write_json(bundle_dir / "reward_config.json", to_jsonable(config.reward))
    _write_json(bundle_dir / "curriculum_config.json", to_jsonable(config.curriculum))
    _write_json(bundle_dir / "terrain_config.json", to_jsonable(config.terrain))
    _write_json(bundle_dir / "policy_router.json", movement_policy_manifest())
    _write_json(bundle_dir / "validation_report.json", validation_report)
    _write_json(bundle_dir / "coreml_runtime_report.json", validate_coreml_runtime_sidecar(policy_path, config=config))
    _write_json(
        bundle_dir / "policy.json",
        _build_policy_json(
            config,
            policy_hash,
            training_backend=training_backend,
            mujoco_model_hash=mujoco_model_hash,
            canonical_biped_bridge=canonical_biped_bridge,
            notes=notes,
        ),
    )

    return ExportResult(
        bundle_dir=bundle_dir,
        policy_path=policy_path,
        validation_report=validation_report,
    )
