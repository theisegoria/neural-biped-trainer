from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ACTION_SCHEMA_ID = "evo_motion_biped_pd_action_v002"
CANONICAL_TRAINING_DOF_COUNT = 97

CONTROLLED_JOINTS = [
    "pelvis",
    "spine_lower",
    "spine_mid",
    "spine_upper",
    "neck",
    "head",
    "left_clavicle",
    "left_scapula",
    "left_upper_arm",
    "left_upper_arm_twist",
    "left_lower_arm",
    "left_lower_arm_twist",
    "left_hand",
    "right_clavicle",
    "right_scapula",
    "right_upper_arm",
    "right_upper_arm_twist",
    "right_lower_arm",
    "right_lower_arm_twist",
    "right_hand",
    "left_upper_leg",
    "left_upper_leg_twist",
    "left_lower_leg",
    "left_lower_leg_twist",
    "left_foot",
    "left_toe",
    "right_upper_leg",
    "right_upper_leg_twist",
    "right_lower_leg",
    "right_lower_leg_twist",
    "right_foot",
    "right_toe",
]

ACTION_TARGET_COMPONENTS = ["flexion", "abduction", "twist"]

POLICY_TO_SOURCE_JOINT = {
    "pelvis": "pelvis",
    "spine_lower": "spine_lower",
    "spine_mid": "spine_mid",
    "spine_upper": "spine_upper",
    "neck": "neck",
    "head": "head",
    "left_clavicle": "l_clavicle",
    "left_scapula": "l_scapula",
    "left_upper_arm": "l_upper_arm",
    "left_upper_arm_twist": "l_upper_arm_twist",
    "left_lower_arm": "l_lower_arm",
    "left_lower_arm_twist": "l_lower_arm_twist",
    "left_hand": "l_hand",
    "right_clavicle": "r_clavicle",
    "right_scapula": "r_scapula",
    "right_upper_arm": "r_upper_arm",
    "right_upper_arm_twist": "r_upper_arm_twist",
    "right_lower_arm": "r_lower_arm",
    "right_lower_arm_twist": "r_lower_arm_twist",
    "right_hand": "r_hand",
    "left_upper_leg": "l_upper_leg",
    "left_upper_leg_twist": "l_upper_leg_twist",
    "left_lower_leg": "l_lower_leg",
    "left_lower_leg_twist": "l_lower_leg_twist",
    "left_foot": "l_foot",
    "left_toe": "l_toe",
    "right_upper_leg": "r_upper_leg",
    "right_upper_leg_twist": "r_upper_leg_twist",
    "right_lower_leg": "r_lower_leg",
    "right_lower_leg_twist": "r_lower_leg_twist",
    "right_foot": "r_foot",
    "right_toe": "r_toe",
}

GAIN_GROUPS = [
    "spine",
    "head_neck",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_hip",
    "left_knee",
    "left_ankle_toe",
    "right_hip",
    "right_knee",
    "right_ankle_toe",
]

ACTION_OUTPUT_DIM = (
    CANONICAL_TRAINING_DOF_COUNT
    + len(GAIN_GROUPS)
    + len(GAIN_GROUPS)
    + 2
    + 6
    + 6
    + 6
)


@dataclass(frozen=True)
class ActionField:
    name: str
    index_start: int
    index_end_exclusive: int
    dimensionality: int
    units: str
    clamp_range: list[float]
    output_kind: str
    joint_mapping: Any
    description: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "index_range": [self.index_start, self.index_end_exclusive],
            "index_start": self.index_start,
            "index_end_exclusive": self.index_end_exclusive,
            "dimensionality": self.dimensionality,
            "units": self.units,
            "clamp_range": self.clamp_range,
            "output_kind": self.output_kind,
            "joint_mapping": self.joint_mapping,
            "description": self.description,
        }


def _append(
    fields: list[ActionField],
    cursor: int,
    name: str,
    dimensionality: int,
    units: str,
    clamp_range: list[float],
    output_kind: str,
    joint_mapping: Any,
    description: str,
) -> int:
    fields.append(
        ActionField(
            name=name,
            index_start=cursor,
            index_end_exclusive=cursor + dimensionality,
            dimensionality=dimensionality,
            units=units,
            clamp_range=clamp_range,
            output_kind=output_kind,
            joint_mapping=joint_mapping,
            description=description,
        )
    )
    return cursor + dimensionality


def build_action_fields() -> list[ActionField]:
    fields: list[ActionField] = []
    i = 0
    i = _append(
        fields,
        i,
        "target_joint_angle_offsets",
        CANONICAL_TRAINING_DOF_COUNT,
        "rad",
        [-1.0, 1.0],
        "angle_offset",
        {
            "control_map": "canonical_biped_config.full_policy_control_map",
            "canonical_training_dof_count": CANONICAL_TRAINING_DOF_COUNT,
            "component_order": ACTION_TARGET_COMPONENTS,
        },
        "Full-humanoid PD target local angle offsets for the canonical biped training DOFs.",
    )
    i = _append(
        fields,
        i,
        "stiffness_scales",
        len(GAIN_GROUPS),
        "scale",
        [0.25, 2.0],
        "stiffness_scale",
        {"groups": GAIN_GROUPS},
        "Multiplicative PD stiffness scale per body group.",
    )
    i = _append(
        fields,
        i,
        "damping_scales",
        len(GAIN_GROUPS),
        "scale",
        [0.25, 2.0],
        "damping_scale",
        {"groups": GAIN_GROUPS},
        "Multiplicative PD damping scale per body group.",
    )
    i = _append(
        fields,
        i,
        "pelvis_lean_target",
        2,
        "rad",
        [-0.45, 0.45],
        "auxiliary_control",
        {"components": ["pitch", "roll"]},
        "Pelvis lean target used by the PD/controller bridge.",
    )
    i = _append(
        fields,
        i,
        "foot_placement_bias",
        6,
        "m",
        [-0.45, 0.45],
        "auxiliary_control",
        {"components": ["left_x", "left_y", "left_z", "right_x", "right_y", "right_z"]},
        "Local 3D foot placement bias for each foot.",
    )
    i = _append(
        fields,
        i,
        "recovery_intent",
        6,
        "unitless",
        [0.0, 1.0],
        "auxiliary_control",
        {"components": ["brace", "roll_left", "roll_right", "hands_to_ground", "knees_under_body", "stand_up"]},
        "Recovery intent hints for fall and partial-ragdoll transitions.",
    )
    i = _append(
        fields,
        i,
        "partial_body_blend_weights",
        6,
        "unitless",
        [0.0, 1.0],
        "blend_weight",
        {"components": ["lower_body", "pelvis", "spine", "head_neck", "arms_counterweight", "procedural_overlay_allowance"]},
        "Blend weights between neural, shared torso, and procedural overlay control.",
    )
    if i != ACTION_OUTPUT_DIM:
        raise AssertionError(f"action schema dimension drifted to {i}, expected {ACTION_OUTPUT_DIM}")
    return fields


def build_action_schema() -> dict[str, Any]:
    fields = build_action_fields()
    return {
        "schema_id": ACTION_SCHEMA_ID,
        "schema_version": 2,
        "output_dim": ACTION_OUTPUT_DIM,
        "action_type": "pd_target_offsets",
        "index_convention": "index_range is [start, end_exclusive]",
        "canonical_training_dof_count": CANONICAL_TRAINING_DOF_COUNT,
        "controlled_joints": CONTROLLED_JOINTS,
        "gain_groups": GAIN_GROUPS,
        "fields": [field.to_json_dict() for field in fields],
    }


def validate_action_schema(schema: dict[str, Any] | None = None) -> None:
    schema = schema or build_action_schema()
    cursor = 0
    for field in schema["fields"]:
        start, end = field["index_range"]
        if start != cursor:
            raise AssertionError(f"gap or overlap before {field['name']}: {start} != {cursor}")
        if end - start != field["dimensionality"]:
            raise AssertionError(f"bad dimensionality for {field['name']}")
        cursor = end
    if cursor != ACTION_OUTPUT_DIM:
        raise AssertionError(f"schema ended at {cursor}, expected {ACTION_OUTPUT_DIM}")
