from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .action_schema import ACTION_OUTPUT_DIM, CANONICAL_TRAINING_DOF_COUNT, CONTROLLED_JOINTS

OBS_SCHEMA_ID = "evo_motion_biped_obs_v002"

CANONICAL_BIPED_JOINTS = list(CONTROLLED_JOINTS)
OBS_INPUT_DIM = 26 + CANONICAL_TRAINING_DOF_COUNT + CANONICAL_TRAINING_DOF_COUNT + ACTION_OUTPUT_DIM + 77


@dataclass(frozen=True)
class ObservationField:
    name: str
    index_start: int
    index_end_exclusive: int
    dimensionality: int
    units: str
    normalization: str
    coordinate_frame: str
    default_value: Any
    description: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "index_range": [self.index_start, self.index_end_exclusive],
            "index_start": self.index_start,
            "index_end_exclusive": self.index_end_exclusive,
            "dimensionality": self.dimensionality,
            "units": self.units,
            "normalization": self.normalization,
            "coordinate_frame": self.coordinate_frame,
            "default_value": self.default_value,
            "default_applies_to_each_element": not isinstance(self.default_value, list),
            "description": self.description,
        }


def _append(
    fields: list[ObservationField],
    cursor: int,
    name: str,
    dimensionality: int,
    units: str,
    normalization: str,
    coordinate_frame: str,
    default_value: Any,
    description: str,
) -> int:
    if dimensionality <= 0:
        raise ValueError(f"{name} must have positive dimensionality")
    fields.append(
        ObservationField(
            name=name,
            index_start=cursor,
            index_end_exclusive=cursor + dimensionality,
            dimensionality=dimensionality,
            units=units,
            normalization=normalization,
            coordinate_frame=coordinate_frame,
            default_value=default_value,
            description=description,
        )
    )
    return cursor + dimensionality


def build_observation_fields() -> list[ObservationField]:
    fields: list[ObservationField] = []
    i = 0

    i = _append(fields, i, "root_position_local", 3, "m", "divide_by:4.0", "character_local", 0.0, "Root/pelvis position relative to the character-local training frame.")
    i = _append(fields, i, "pelvis_orientation_basis", 6, "unitless", "unit_vectors", "character_local", 0.0, "Pelvis forward and up vectors, flattened as two normalized vec3 values.")
    i = _append(fields, i, "pelvis_linear_velocity_local", 3, "m/s", "divide_by:10.0", "character_local", 0.0, "Pelvis linear velocity in local space.")
    i = _append(fields, i, "pelvis_angular_velocity_local", 3, "rad/s", "divide_by:20.0", "character_local", 0.0, "Pelvis angular velocity in local space.")
    i = _append(fields, i, "center_of_mass_local", 3, "m", "divide_by:4.0", "character_local", 0.0, "Estimated whole-body center of mass.")
    i = _append(fields, i, "support_polygon_local_xz", 8, "m", "divide_by:2.0", "character_local_xz", 0.0, "Four support polygon corners as local x/z pairs.")
    i = _append(
        fields,
        i,
        "joint_angles_local",
        CANONICAL_TRAINING_DOF_COUNT,
        "rad",
        "divide_by:pi",
        "joint_local",
        0.0,
        "Local joint angle representation for each canonical humanoid training DOF.",
    )
    i = _append(
        fields,
        i,
        "joint_velocities_local",
        CANONICAL_TRAINING_DOF_COUNT,
        "rad/s",
        "divide_by:20.0",
        "joint_local",
        0.0,
        "Local angular velocities for each canonical humanoid training DOF.",
    )
    i = _append(
        fields,
        i,
        "previous_action",
        ACTION_OUTPUT_DIM,
        "mixed",
        "already_normalized",
        "policy_action",
        0.0,
        "Previous PD-target action vector using action schema evo_motion_biped_pd_action_v002.",
    )
    i = _append(fields, i, "foot_contact_states", 2, "bool", "0_or_1", "character_local", 0.0, "Left and right foot contact flags.")
    i = _append(fields, i, "foot_contact_normals_local", 6, "unitless", "unit_vectors", "character_local", 0.0, "Left and right contact normals as local vec3 values.")

    i = _append(fields, i, "desired_velocity_local", 3, "m/s", "divide_by:10.0", "character_local", 0.0, "Commanded local velocity from host state.")
    i = _append(fields, i, "desired_facing_local_xz", 2, "unitless", "unit_vector_xz", "character_local_xz", [0.0, -1.0], "Desired facing direction as local x/z.")
    i = _append(fields, i, "desired_speed_tier", 1, "enum", "map_idle_walk_jog_sprint_to_0_1", "policy", 0.0, "Speed tier requested by motion command layer.")
    i = _append(fields, i, "desired_stance_one_hot", 4, "bool", "one_hot", "policy", [1.0, 0.0, 0.0, 0.0], "Stand, crouch, airborne, recover.")
    i = _append(fields, i, "command_flags", 6, "bool", "0_or_1", "policy", 0.0, "Jump, dive, get_up, stop, lateral, reverse.")
    i = _append(fields, i, "motion_phase_hint", 2, "unitless", "sin_cos", "policy", [0.0, 1.0], "Optional phase hint as sin/cos.")

    i = _append(fields, i, "terrain_height_samples_local", 9, "m", "divide_by:2.0", "character_local_grid", 0.0, "3x3 height samples around root and feet.")
    i = _append(fields, i, "terrain_normal_local", 3, "unitless", "unit_vector", "character_local", [0.0, 1.0, 0.0], "Local terrain normal under support region.")
    i = _append(fields, i, "terrain_slope", 1, "rad", "divide_by:pi_over_2", "terrain", 0.0, "Terrain slope angle.")
    i = _append(fields, i, "terrain_friction", 1, "coefficient", "clamp_0_2_then_divide_by_2", "terrain", 0.5, "Estimated terrain/contact friction.")
    i = _append(fields, i, "terrain_material_tags", 5, "bool", "multi_hot", "terrain", 0.0, "Water, mud, rock, sand, gravel tags.")
    i = _append(fields, i, "upcoming_step_ledge_hints", 4, "m", "divide_by:2.0", "character_local", 0.0, "Forward step height, drop height, ledge distance, ledge confidence.")

    i = _append(fields, i, "recent_external_impulse_local", 3, "N*s", "divide_by:80.0", "character_local", 0.0, "Most recent external impulse vector.")
    i = _append(fields, i, "recent_external_impulse_magnitude", 1, "N*s", "divide_by:80.0", "policy", 0.0, "Most recent external impulse magnitude.")
    i = _append(fields, i, "time_since_impulse", 1, "s", "clamp_0_5_then_divide_by_5", "policy", 1.0, "Seconds since the latest impulse.")
    i = _append(fields, i, "impact_reaction_severity", 1, "unitless", "clamp_0_1", "policy", 0.0, "Impact/collision severity.")
    i = _append(fields, i, "ragdoll_state_one_hot", 3, "bool", "one_hot", "policy", [1.0, 0.0, 0.0], "None, partial ragdoll, full/fallen ragdoll.")

    i = _append(fields, i, "style_aggression", 1, "unitless", "clamp_minus1_1", "policy", 0.0, "Aggressive style conditioning.")
    i = _append(fields, i, "armor_bulk", 1, "unitless", "clamp_0_1", "policy", 0.0, "Heaviness or armor bulk scalar.")
    i = _append(fields, i, "injury_level", 1, "unitless", "clamp_0_1", "policy", 0.0, "Injury conditioning.")
    i = _append(fields, i, "fatigue_stamina", 1, "unitless", "clamp_0_1", "policy", 1.0, "Fatigue/stamina scalar, where 1 is fresh.")
    i = _append(fields, i, "carried_load", 1, "kg", "divide_by:30.0", "policy", 0.0, "Current carried load.")
    i = _append(fields, i, "overlay_readiness", 1, "unitless", "clamp_0_1", "policy", 0.0, "Readiness/engagement scalar from host integration.")
    i = _append(fields, i, "style_mode_values", 3, "unitless", "clamp_minus1_1", "policy", 0.0, "Cautious, retreating, and high-energy style values.")
    i = _append(fields, i, "upper_body_overlay_flags", 5, "bool", "0_or_1", "policy", 0.0, "Reaching, tool-use, load shifting, handoff, and contact.")
    i = _append(fields, i, "overlay_mass_shift_local", 3, "m", "divide_by:1.0", "character_local", 0.0, "Procedural overlay mass-shift/counterweight hint.")
    i = _append(fields, i, "overlay_pose_constraint_strength", 1, "unitless", "clamp_0_1", "policy", 0.0, "Strength of active upper-body pose constraints.")
    i = _append(fields, i, "schema_marker", 1, "unitless", "constant", "policy", 0.2601, "Nonzero marker to catch zeroed or mismatched observation buffers.")

    if i != OBS_INPUT_DIM:
        raise AssertionError(f"observation schema dimension drifted to {i}, expected {OBS_INPUT_DIM}")
    return fields


def build_observation_schema() -> dict[str, Any]:
    fields = build_observation_fields()
    return {
        "schema_id": OBS_SCHEMA_ID,
        "schema_version": 2,
        "input_dim": OBS_INPUT_DIM,
        "index_convention": "index_range is [start, end_exclusive]",
        "canonical_training_dof_count": CANONICAL_TRAINING_DOF_COUNT,
        "joint_count": len(CANONICAL_BIPED_JOINTS),
        "joint_order": CANONICAL_BIPED_JOINTS,
        "fields": [field.to_json_dict() for field in fields],
    }


def validate_observation_schema(schema: dict[str, Any] | None = None) -> None:
    schema = schema or build_observation_schema()
    cursor = 0
    for field in schema["fields"]:
        start, end = field["index_range"]
        if start != cursor:
            raise AssertionError(f"gap or overlap before {field['name']}: {start} != {cursor}")
        if end - start != field["dimensionality"]:
            raise AssertionError(f"bad dimensionality for {field['name']}")
        cursor = end
    if cursor != OBS_INPUT_DIM:
        raise AssertionError(f"schema ended at {cursor}, expected {OBS_INPUT_DIM}")
