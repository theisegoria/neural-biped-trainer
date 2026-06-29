from __future__ import annotations

from dataclasses import dataclass
from math import exp, sqrt
from typing import Protocol


@dataclass(frozen=True)
class RewardMetric:
    name: str
    value: float
    enabled: bool = True


@dataclass(frozen=True)
class RewardTermResult:
    name: str
    raw_value: float
    weight: float
    weighted_value: float
    enabled: bool


class RewardTerm(Protocol):
    name: str
    weight: float
    enabled: bool

    def evaluate(self, metrics: dict[str, RewardMetric]) -> RewardTermResult:
        ...


@dataclass
class MetricRewardTerm:
    name: str
    metric_name: str
    weight: float
    enabled: bool = True

    def evaluate(self, metrics: dict[str, RewardMetric]) -> RewardTermResult:
        metric = metrics.get(self.metric_name, RewardMetric(self.metric_name, 0.0, False))
        raw = metric.value if self.enabled and metric.enabled else 0.0
        return RewardTermResult(
            name=self.name,
            raw_value=raw,
            weight=self.weight,
            weighted_value=raw * self.weight,
            enabled=self.enabled,
        )


@dataclass(frozen=True)
class MotionRewardInputs:
    commanded_forward_mps: float
    commanded_lateral_mps: float
    actual_forward_mps: float
    actual_lateral_mps: float
    facing_alignment: float
    uprightness: float
    pelvis_height: float
    desired_stance: str
    contact_count: int
    effort: float
    fallen: bool
    get_up_requested: bool
    recovery_grace_active: bool
    terrain_slope: float = 0.0


def evaluate_motion_reward(inputs: MotionRewardInputs) -> dict[str, float]:
    velocity_error = sqrt(
        (inputs.actual_forward_mps - inputs.commanded_forward_mps) ** 2
        + (inputs.actual_lateral_mps - inputs.commanded_lateral_mps) ** 2
    )
    command_tracking = exp(-0.8 * velocity_error)
    facing = max(0.0, min(1.0, inputs.facing_alignment))
    upright = max(0.0, min(1.0, inputs.uprightness))
    contacts = min(1.0, max(0, inputs.contact_count) / 2.0)
    stance = _stance_reward(inputs.desired_stance, inputs.pelvis_height, upright)
    terrain_margin = max(0.0, 1.0 - abs(inputs.terrain_slope) * 0.35)
    recovery = 0.0
    fall_penalty = 0.0
    if inputs.fallen:
        if inputs.get_up_requested or inputs.recovery_grace_active:
            recovery = 0.45
            fall_penalty = -0.15
        else:
            fall_penalty = -1.0
    elif inputs.get_up_requested:
        recovery = 0.75

    terms = {
        "commanded_velocity_tracking": command_tracking,
        "desired_facing_tracking": facing,
        "uprightness": upright,
        "successful_foot_contacts": contacts,
        "stance_match": stance,
        "terrain_adaptation": terrain_margin,
        "recovering_after_impulse": recovery,
        "getting_up_from_knockdown": recovery if inputs.get_up_requested else 0.0,
        "falling_penalty": fall_penalty,
        "excessive_energy": -max(0.0, inputs.effort),
    }
    terms["total"] = (
        1.2 * terms["commanded_velocity_tracking"]
        + 0.55 * terms["desired_facing_tracking"]
        + 0.8 * terms["uprightness"]
        + 0.35 * terms["successful_foot_contacts"]
        + 0.45 * terms["stance_match"]
        + 0.2 * terms["terrain_adaptation"]
        + 0.8 * terms["recovering_after_impulse"]
        + terms["falling_penalty"]
        + 0.02 * terms["excessive_energy"]
    )
    return terms


def _stance_reward(stance: str, pelvis_height: float, uprightness: float) -> float:
    if stance == "crouch":
        return max(0.0, 1.0 - abs(pelvis_height - 0.62) * 2.0) * max(0.25, uprightness)
    if stance == "recover":
        return max(0.0, min(1.0, pelvis_height / 0.75)) * max(0.25, uprightness)
    return max(0.0, 1.0 - abs(pelvis_height - 0.92)) * max(0.25, uprightness)
