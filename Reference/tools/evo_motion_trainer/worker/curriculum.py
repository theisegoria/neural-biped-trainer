from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin
from random import Random

from .config import CurriculumConfig, CurriculumStageConfig, default_curriculum_stages


@dataclass
class CurriculumState:
    active_stage: int = 0
    episode_count: int = 0


@dataclass(frozen=True)
class MotionCommandSample:
    task_name: str
    speed_label: str
    forward_mps: float
    lateral_mps: float
    turn_rad_s: float
    facing_x: float
    facing_z: float
    stance: str = "stand"
    jump: bool = False
    dive: bool = False
    get_up: bool = False
    stop: bool = False
    lateral: bool = False
    reverse: bool = False

    @property
    def speed_tier(self) -> float:
        tiers = {
            "idle": 0.0,
            "walk": 0.35,
            "jog": 0.65,
            "run": 1.0,
            "crouch": 0.25,
            "recover": 0.15,
        }
        return tiers.get(self.speed_label, 0.0)

    @property
    def is_recovery_task(self) -> bool:
        return self.get_up or self.stance == "recover" or "recover" in self.task_name or "getup" in self.task_name


def standing_command() -> MotionCommandSample:
    return MotionCommandSample(
        task_name="static_standing_balance",
        speed_label="idle",
        forward_mps=0.0,
        lateral_mps=0.0,
        turn_rad_s=0.0,
        facing_x=1.0,
        facing_z=0.0,
        stop=True,
    )


def sample_motion_command(stage_index: int, rng: Random | None = None) -> MotionCommandSample:
    rng = rng or Random(0)
    stage_index = max(0, stage_index)
    if stage_index <= 0:
        return standing_command()
    if stage_index == 1:
        return _sample_directed_locomotion(rng, ("walk",), "flat_ground_walking")
    if stage_index == 4:
        return _sample_directed_locomotion(rng, ("crouch",), "crouch_speed_task", stance="crouch")
    if stage_index == 5:
        command = _sample_directed_locomotion(rng, ("walk", "jog"), "jump_takeoff_landing", stance="airborne")
        return MotionCommandSample(
            task_name=command.task_name,
            speed_label=command.speed_label,
            forward_mps=command.forward_mps,
            lateral_mps=command.lateral_mps,
            turn_rad_s=command.turn_rad_s,
            facing_x=command.facing_x,
            facing_z=command.facing_z,
            stance="airborne",
            jump=True,
            lateral=command.lateral,
            reverse=command.reverse,
        )
    if stage_index == 6:
        command = _sample_directed_locomotion(rng, ("jog", "run"), "dive_and_roll", stance="airborne")
        return MotionCommandSample(
            task_name=command.task_name,
            speed_label=command.speed_label,
            forward_mps=max(0.8, command.forward_mps),
            lateral_mps=command.lateral_mps * 0.5,
            turn_rad_s=command.turn_rad_s,
            facing_x=command.facing_x,
            facing_z=command.facing_z,
            stance="airborne",
            dive=True,
            lateral=command.lateral,
            reverse=False,
        )
    if stage_index >= 9:
        return MotionCommandSample(
            task_name="knockdown_getup",
            speed_label="recover",
            forward_mps=0.0,
            lateral_mps=0.0,
            turn_rad_s=rng.uniform(-0.35, 0.35),
            facing_x=1.0,
            facing_z=0.0,
            stance="recover",
            get_up=True,
        )
    if stage_index >= 8:
        command = _sample_directed_locomotion(rng, ("walk", "jog"), "strong_impulse_fall_recovery")
        return MotionCommandSample(
            task_name=command.task_name,
            speed_label=command.speed_label,
            forward_mps=command.forward_mps,
            lateral_mps=command.lateral_mps,
            turn_rad_s=command.turn_rad_s,
            facing_x=command.facing_x,
            facing_z=command.facing_z,
            stance="recover",
            get_up=True,
        )
    if stage_index >= 7:
        return _sample_directed_locomotion(rng, ("walk", "jog", "run"), "mild_external_impulses")
    if stage_index >= 3:
        return _sample_directed_locomotion(rng, ("walk", "jog", "run"), "variable_terrain")
    return _sample_directed_locomotion(rng, ("walk", "jog", "run"), "accel_turn_lateral_reverse")


class CurriculumScheduler:
    def __init__(self, config: CurriculumConfig | None = None) -> None:
        self.config = config or CurriculumConfig()
        self.state = CurriculumState()

    @property
    def active(self) -> CurriculumStageConfig:
        stages = self.config.stages or default_curriculum_stages()
        index = max(0, min(self.state.active_stage, len(stages) - 1))
        return stages[index]

    def enabled_stages(self) -> list[CurriculumStageConfig]:
        return [stage for stage in self.config.stages if stage.enabled]

    def sample_command(self, rng: Random | None = None) -> MotionCommandSample:
        return sample_motion_command(self.active.index, rng)


def _sample_directed_locomotion(
    rng: Random,
    speed_labels: tuple[str, ...],
    task_name: str,
    *,
    stance: str = "stand",
) -> MotionCommandSample:
    speed_label = rng.choice(speed_labels)
    speed = _sample_speed(speed_label, rng)
    direction_kind = rng.choice(("forward", "forward", "lateral", "reverse", "turn"))
    forward = speed
    lateral = 0.0
    if direction_kind == "reverse":
        forward = -min(speed, rng.uniform(0.35, 1.55))
    elif direction_kind == "lateral":
        forward = rng.uniform(-0.25, 0.35)
        lateral = rng.choice((-1.0, 1.0)) * min(speed, rng.uniform(0.45, 2.1))
    elif direction_kind == "turn":
        forward = min(speed, rng.uniform(0.2, 1.2))

    turn = rng.uniform(-1.8, 1.8)
    if speed_label == "crouch":
        forward = max(-0.75, min(1.1, forward))
        lateral = max(-0.85, min(0.85, lateral))
        turn = rng.uniform(-1.1, 1.1)

    facing_angle = turn * 0.35
    return MotionCommandSample(
        task_name=task_name,
        speed_label=speed_label,
        forward_mps=forward,
        lateral_mps=lateral,
        turn_rad_s=turn,
        facing_x=cos(facing_angle),
        facing_z=sin(facing_angle),
        stance=stance,
        lateral=abs(lateral) > 0.05,
        reverse=forward < -0.05,
    )


def _sample_speed(label: str, rng: Random) -> float:
    if label == "walk":
        return rng.uniform(0.65, 1.35)
    if label == "jog":
        return rng.uniform(1.55, 2.55)
    if label == "run":
        return rng.uniform(2.8, 4.2)
    if label == "crouch":
        return rng.uniform(0.25, 1.05)
    return 0.0
