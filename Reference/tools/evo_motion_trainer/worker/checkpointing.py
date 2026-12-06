from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class CheckpointManifest:
    schema_id: str = "evo_motion_checkpoint_manifest_v001"
    step: int = 0
    policy_name: str = "BipedLocomotionPolicy"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    files: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)


def save_checkpoint_manifest(path: str | Path, manifest: CheckpointManifest) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest.__dict__, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_checkpoint_manifest(path: str | Path) -> CheckpointManifest:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return CheckpointManifest(
        step=int(data.get("step", 0)),
        policy_name=str(data.get("policy_name", "BipedLocomotionPolicy")),
        created_at=str(data.get("created_at", "")),
        files=dict(data.get("files", {})),
        metrics={str(k): float(v) for k, v in dict(data.get("metrics", {})).items()},
    )


def save_training_checkpoint(
    checkpoint_path: str | Path,
    *,
    torch_module: Any,
    model: Any,
    optimizer: Any,
    step: int,
    config: dict[str, Any],
    metrics: dict[str, float],
    device: dict[str, Any],
) -> Path:
    target = Path(checkpoint_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_id": "evo_motion_training_checkpoint_v001",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "step": int(step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "metrics": metrics,
        "device": device,
    }
    torch_module.save(payload, target)
    manifest = CheckpointManifest(
        step=int(step),
        files={"checkpoint": target.name},
        metrics=metrics,
    )
    save_checkpoint_manifest(target.with_suffix(".json"), manifest)
    return target


def load_training_checkpoint(
    checkpoint_path: str | Path,
    *,
    torch_module: Any,
    model: Any | None = None,
    optimizer: Any | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    payload = torch_module.load(Path(checkpoint_path), map_location=map_location)
    if str(payload.get("schema_id", "")) != "evo_motion_training_checkpoint_v001":
        raise ValueError("unsupported neural biped checkpoint schema")
    model_device = None
    if model is not None:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = None
    if model is not None:
        model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if model_device is not None:
            for state in optimizer.state.values():
                for key, value in list(state.items()):
                    if hasattr(value, "to"):
                        state[key] = value.to(model_device)
    return payload
