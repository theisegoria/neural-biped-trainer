from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class MovementPolicySpec:
    policy_id: str
    policy_name: str
    stage_indices: tuple[int, ...]
    owns_stances: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class PolicyRoute:
    active_policy_id: str
    previous_policy_blend: float
    transition_kind: str
    transition_notes: str


MOVEMENT_POLICY_SPECS: tuple[MovementPolicySpec, ...] = (
    MovementPolicySpec(
        policy_id="locomotion_policy",
        policy_name="Locomotion",
        stage_indices=(0, 1, 2, 3, 7),
        owns_stances=("stand",),
        description="Stand, walk, jog, run, turn, strafe, backpedal, terrain, and mild impulse recovery.",
    ),
    MovementPolicySpec(
        policy_id="crouch_policy",
        policy_name="Crouch",
        stage_indices=(4,),
        owns_stances=("crouch",),
        description="Low posture locomotion over outdoor terrain at variable speeds.",
    ),
    MovementPolicySpec(
        policy_id="jump_land_policy",
        policy_name="Jump/Land",
        stage_indices=(5,),
        owns_stances=("airborne",),
        description="Jump takeoff, airborne stabilization, landing absorption, and return to locomotion.",
    ),
    MovementPolicySpec(
        policy_id="dive_roll_policy",
        policy_name="Dive/Roll",
        stage_indices=(6,),
        owns_stances=("airborne",),
        description="Combat dive, roll-through, and recovery to standing or crouch locomotion.",
    ),
    MovementPolicySpec(
        policy_id="recovery_policy",
        policy_name="Recovery",
        stage_indices=(8, 9),
        owns_stances=("recover",),
        description="Fall, prone/supine/side knockdown, partial-ragdoll recovery, and get-up intent.",
    ),
)


def route_policy(
    *,
    stage: int,
    stance: str,
    command_flags: tuple[float, ...] | list[float],
    impulse_magnitude: float = 0.0,
    previous_policy_id: str | None = None,
) -> PolicyRoute:
    """Rule-based phase-1 movement router.

    The router is intentionally deterministic and metadata-friendly. Training
    still uses one actor in this slice, but frames, eval, and exported metadata
    all speak in the same modular policy language expected by the runtime.
    """

    flags = tuple(float(value) for value in command_flags)
    if len(flags) >= 3 and flags[2] > 0.5:
        active = "recovery_policy"
    elif len(flags) >= 2 and flags[1] > 0.5:
        active = "dive_roll_policy"
    elif len(flags) >= 1 and flags[0] > 0.5:
        active = "jump_land_policy"
    elif stance == "recover" or stage >= 8 or impulse_magnitude >= 48.0:
        active = "recovery_policy"
    elif stance == "crouch" or stage == 4:
        active = "crouch_policy"
    elif stage == 6:
        active = "dive_roll_policy"
    elif stage == 5:
        active = "jump_land_policy"
    else:
        active = "locomotion_policy"

    blend = 0.0 if previous_policy_id in {None, active} else 0.35
    transition = "steady" if blend == 0.0 else "crossfade"
    return PolicyRoute(
        active_policy_id=active,
        previous_policy_blend=blend,
        transition_kind=transition,
        transition_notes="phase1_rule_based_router",
    )


def movement_policy_manifest() -> dict[str, Any]:
    return {
        "schema_id": "evo_motion_policy_router_v001",
        "router": "rule_based_phase1",
        "trained_router": False,
        "policies": [asdict(spec) for spec in MOVEMENT_POLICY_SPECS],
    }
