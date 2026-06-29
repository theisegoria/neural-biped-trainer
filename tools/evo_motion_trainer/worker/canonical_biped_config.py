from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CANONICAL_BIPED_BRIDGE_SCHEMA_ID = "neural_biped_training_manifest_v001"
DEFAULT_CANONICAL_BIPED_BRIDGE = (
    Path(__file__).resolve().parents[1] / "canonical_biped" / "canonical_human_biped_v2.json"
)
CANONICAL_BIPED_SIDECAR = "canonical_biped_config.json"
CANONICAL_BIPED_HASH_SIDECAR = "canonical_biped_config_hash.json"
LEGACY_CANONICAL_BIPED_SIDECAR = "game" + "_biped_config.json"


@dataclass(frozen=True)
class CanonicalBipedBridge:
    data: dict[str, Any]
    path: Path | None = None

    @property
    def asset_uri(self) -> str:
        return str(self.data["asset_uri"])

    @property
    def skeleton_id(self) -> str:
        return str(self.data["skeleton_id"])

    @property
    def schema_id(self) -> str:
        return str(self.data["schema_id"])

    @property
    def policy_control_map(self) -> list[dict[str, Any]]:
        return list(self.data["policy_control_map"])

    @property
    def full_policy_control_map(self) -> list[dict[str, Any]]:
        return list(self.data.get("full_policy_control_map", []))

    @property
    def hashes(self) -> dict[str, str]:
        return dict(self.data["hashes"])

    @property
    def training_manifest_hash(self) -> str:
        return self.hashes["training_manifest_hash"]

    @property
    def sha256(self) -> str:
        encoded = json.dumps(self.data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def joint_by_name(self, source_joint: str) -> dict[str, Any]:
        for joint in self.data["joints"]:
            if joint["name"] == source_joint:
                return dict(joint)
        raise KeyError(f"unknown canonical biped joint '{source_joint}'")

    def segment_by_label(self, label: str) -> dict[str, Any]:
        for segment in self.data["segments"]:
            if segment["ml_label"] == label or segment["name"] == label:
                return dict(segment)
        raise KeyError(f"unknown canonical biped segment '{label}'")

    def to_json_dict(self) -> dict[str, Any]:
        return dict(self.data)


def load_canonical_biped_bridge(path: str | Path | None = None) -> CanonicalBipedBridge:
    bridge_path = Path(path) if path is not None else DEFAULT_CANONICAL_BIPED_BRIDGE
    data = json.loads(bridge_path.read_text(encoding="utf-8"))
    bridge = CanonicalBipedBridge(data=data, path=bridge_path)
    validate_canonical_biped_bridge(bridge)
    return bridge


def canonical_to_mujoco_position(position_m: list[float]) -> tuple[float, float, float]:
    # Runtime canonical biped uses y-up; MuJoCo uses z-up.
    return (float(position_m[0]), float(position_m[2]), float(position_m[1]))


def source_joint_name(control: dict[str, Any]) -> str:
    legacy_key = "game" + "_joint"
    return str(control.get("source_joint", control.get(legacy_key, "")))


def write_canonical_biped_bridge(path: str | Path, bridge: CanonicalBipedBridge | None = None) -> Path:
    bridge = bridge or load_canonical_biped_bridge()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bridge.to_json_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def validate_canonical_biped_bridge(bridge: CanonicalBipedBridge) -> None:
    data = bridge.data
    if data.get("schema_id") != CANONICAL_BIPED_BRIDGE_SCHEMA_ID:
        raise ValueError(f"unexpected canonical biped schema: {data.get('schema_id')}")
    for key in ("asset_uri", "skeleton_id", "runtime_source", "hashes", "joints", "segments", "policy_control_map"):
        if key not in data:
            raise ValueError(f"canonical biped config missing {key}")
    joints = {str(item["name"]) for item in data["joints"]}
    for required in ("pelvis", "spine_lower", "l_upper_leg", "l_lower_leg", "l_foot", "r_upper_leg", "r_lower_leg", "r_foot"):
        if required not in joints:
            raise ValueError(f"canonical biped config missing required runtime joint {required}")
    seen_actions: set[int] = set()
    for control in data["policy_control_map"]:
        action_index = int(control["action_index"])
        if action_index in seen_actions:
            raise ValueError(f"duplicate policy action index {action_index}")
        seen_actions.add(action_index)
        source_joint = source_joint_name(control)
        if source_joint not in joints:
            raise ValueError(f"control references unknown canonical joint {source_joint}")
    full_map = data.get("full_policy_control_map", [])
    if full_map:
        manifest_dofs = int(data.get("training_manifest", {}).get("training_dof_count", 0))
        if len(full_map) != manifest_dofs:
            raise ValueError(f"full control map has {len(full_map)} entries, expected {manifest_dofs}")
        seen_full_actions: set[int] = set()
        for control in full_map:
            action_index = int(control["action_index"])
            if action_index in seen_full_actions:
                raise ValueError(f"duplicate full policy action index {action_index}")
            seen_full_actions.add(action_index)
            source_joint = source_joint_name(control)
            if source_joint not in joints:
                raise ValueError(f"full control references unknown canonical joint {source_joint}")
