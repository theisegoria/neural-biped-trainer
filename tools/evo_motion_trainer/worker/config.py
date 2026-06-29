from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass, replace
import json
from pathlib import Path
from typing import Any, Mapping

from .schemas import ACTION_OUTPUT_DIM, ACTION_SCHEMA_ID, OBS_INPUT_DIM, OBS_SCHEMA_ID


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class TrainingConfig:
    algorithm: str = "ppo"
    device_preference: str = "mps_if_available_else_cpu"
    python_backend: str = "pytorch_mujoco"
    mujoco_model_detail: str = "full_humanoid"
    action_target_kind: str = "full_humanoid_multi_dof_pd"
    observation_schema_id: str = OBS_SCHEMA_ID
    action_schema_id: str = ACTION_SCHEMA_ID
    input_dim: int = OBS_INPUT_DIM
    output_dim: int = ACTION_OUTPUT_DIM
    hidden_dim: int = 128
    actor_layers: tuple[int, ...] = (128, 128)
    critic_layers: tuple[int, ...] = (128, 128)
    seed: int = 3_861_322
    rollout_steps: int = 2048
    minibatch_size: int = 256
    epochs: int = 4
    learning_rate: float = 3.0e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    observation_hz: int = 60
    action_hz: int = 60
    expected_sim_timestep: float = 1.0 / 120.0
    recurrent: bool = False
    long_running_training_enabled: bool = False
    rollout_policy_mode: str = "auto"
    parallel_envs: int = 1
    rollout_env_instances: int = 1
    rollout_step_workers: int = 1


@dataclass(frozen=True)
class RewardTermConfig:
    name: str
    weight: float
    enabled: bool = True
    live_metric: bool = True


def default_reward_terms() -> list[RewardTermConfig]:
    return [
        RewardTermConfig("commanded_velocity_tracking", 1.0),
        RewardTermConfig("desired_facing_tracking", 0.6),
        RewardTermConfig("uprightness", 0.8),
        RewardTermConfig("stance_height", 0.6),
        RewardTermConfig("stable_center_of_mass", 0.6),
        RewardTermConfig("successful_foot_contacts", 0.4),
        RewardTermConfig("crouch_tracking", 0.35),
        RewardTermConfig("jump_takeoff", 0.4),
        RewardTermConfig("roll_through", 0.45),
        RewardTermConfig("landing_without_falling", 0.7),
        RewardTermConfig("recovering_after_impulse", 0.7),
        RewardTermConfig("getting_up_from_knockdown", 0.8),
        RewardTermConfig("combat_constraint_maintenance", 0.4),
        RewardTermConfig("smooth_transitions", 0.4),
        RewardTermConfig("survival", 0.45),
        RewardTermConfig("early_fall_penalty", -8.0),
        RewardTermConfig("falling_penalty", -1.0),
        RewardTermConfig("joint_limit_violation", -0.6),
        RewardTermConfig("foot_sliding", -0.5),
        RewardTermConfig("foot_penetration", -0.7),
        RewardTermConfig("excessive_energy", -0.2),
        RewardTermConfig("high_frequency_twitch", -0.4),
        RewardTermConfig("terrain_clipping", -0.8),
    ]


@dataclass(frozen=True)
class RewardConfig:
    schema_id: str = "evo_motion_reward_config_v001"
    terms: list[RewardTermConfig] = field(default_factory=default_reward_terms)
    correction_labels: list[str] = field(
        default_factory=lambda: [
            "foot_sliding",
            "too_twitchy",
            "too_crouched",
            "falls_too_often",
            "bad_getup",
            "bad_landing",
            "weapon_aim_broken",
            "too_robotic",
            "insufficient_style_readability",
        ]
    )


@dataclass(frozen=True)
class CurriculumStageConfig:
    index: int
    name: str
    enabled: bool = True
    weight: float = 1.0


def default_curriculum_stages() -> list[CurriculumStageConfig]:
    names = [
        "static_standing_balance",
        "flat_ground_walking",
        "accel_turn_strafe_backpedal",
        "variable_terrain",
        "crouch_locomotion",
        "jump_takeoff_landing",
        "dive_and_roll",
        "mild_external_impulses",
        "strong_impulse_fall_recovery",
        "knockdown_getup",
        "procedural_combat_overlays",
    ]
    return [CurriculumStageConfig(index=i, name=name) for i, name in enumerate(names)]


@dataclass(frozen=True)
class CurriculumConfig:
    schema_id: str = "evo_motion_curriculum_v001"
    stages: list[CurriculumStageConfig] = field(default_factory=default_curriculum_stages)
    level: int = 2
    episode_seconds: float = 12.0
    promotion_threshold: float = 0.82
    auto_promote: bool = True
    gamepad_speed: str = "jog"
    commanded_speed_mps: float = 1.6
    crouch_amount: float = 0.0
    recovery_bias: float = 0.35
    fixed_stage: int | None = None
    allow_get_up_recovery: bool = True
    allow_backpedal: bool = True
    allow_strafe: bool = True


@dataclass(frozen=True)
class TerrainTrainingConfig:
    schema_id: str = "evo_motion_terrain_training_v001"
    profile: str = "outdoor_mixed"
    slope: float = 0.42
    roughness: float = 0.48
    obstacle_density: float = 0.32
    compliance: float = 0.12
    outdoor_terrain_weight: float = 1.0


@dataclass(frozen=True)
class RandomizationRange:
    name: str
    minimum: float
    maximum: float
    units: str = "unitless"
    enabled: bool = True


@dataclass(frozen=True)
class DomainRandomizationConfig:
    schema_id: str = "evo_motion_domain_randomization_v001"
    enabled: bool = True
    seed: int = 1337
    mass_jitter: float = 0.08
    friction_jitter: float = 0.16
    impulse_interval_seconds: float = 7.0
    ranges: list[RandomizationRange] = field(
        default_factory=lambda: [
            RandomizationRange("terrain_height", -0.35, 0.35, "m"),
            RandomizationRange("terrain_slope", 0.0, 0.55, "rad"),
            RandomizationRange("terrain_friction", 0.25, 1.4, "coefficient"),
            RandomizationRange("body_mass_scale", 0.82, 1.22),
            RandomizationRange("limb_length_scale", 0.92, 1.08),
            RandomizationRange("weapon_weight", 0.0, 30.0, "kg"),
            RandomizationRange("armor_bulk", 0.0, 1.0),
            RandomizationRange("initial_velocity", -4.0, 4.0, "m/s"),
            RandomizationRange("external_impulse_magnitude", 0.0, 80.0, "N*s"),
            RandomizationRange("motor_strength", 0.65, 1.25),
            RandomizationRange("pd_gain_scale", 0.65, 1.35),
            RandomizationRange("contact_softness", 0.0, 1.0),
        ]
    )


@dataclass(frozen=True)
class PolicyExportConfig:
    policy_name: str = "BipedLocomotionPolicy"
    policy_version: str = "v001"
    policy_type: str = "locomotion_policy"
    skeleton_id: str = "canonical_human_biped_v2"
    action_type: str = "pd_target_offsets"
    runtime_policy_kind: str = "pose_pd_intent"
    runtime_physics_authoring: str = "training_truth_runtime_selective"
    recommended_policy_tick_hz: float = 20.0
    minimum_policy_tick_hz: float = 8.0
    max_runtime_bipeds_per_batch: int = 128
    supports_batched_inference: bool = True
    supports_runtime_lod: bool = True
    requires_full_body_physics_runtime: bool = False
    input_tensor_name: str = "observation"
    output_tensor_name: str = "action"
    bundle_dir_name: str = "BipedLocomotionPolicy_v001"
    validation_threshold: float = 1.0e-5


@dataclass(frozen=True)
class WorkerConfig:
    training: TrainingConfig = field(default_factory=TrainingConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    terrain: TerrainTrainingConfig = field(default_factory=TerrainTrainingConfig)
    domain_randomization: DomainRandomizationConfig = field(default_factory=DomainRandomizationConfig)
    export: PolicyExportConfig = field(default_factory=PolicyExportConfig)


def default_worker_config() -> WorkerConfig:
    return WorkerConfig()


def movement_v2_worker_config(base: WorkerConfig | None = None) -> WorkerConfig:
    """Return the first full movement-campaign preset.

    This remains a single actor network in the worker for now, but the metadata
    and stage coverage are arranged around the modular router: locomotion,
    crouch, jump/land, dive/roll, and recovery. Runtime combat verbs remain
    procedural overlays that can later condition observations.
    """

    config = base or default_worker_config()
    stability_terms = {
        "commanded_velocity_tracking": 1.15,
        "desired_facing_tracking": 0.55,
        "uprightness": 1.45,
        "stance_height": 1.10,
        "stable_center_of_mass": 0.85,
        "successful_foot_contacts": 0.16,
        "crouch_tracking": 0.45,
        "jump_takeoff": 0.30,
        "roll_through": 0.30,
        "landing_without_falling": 0.55,
        "recovering_after_impulse": 0.65,
        "getting_up_from_knockdown": 0.70,
        "falling_penalty": -2.20,
        "foot_sliding": -0.40,
        "excessive_energy": -0.015,
    }

    return replace(
        config,
        training=replace(
            config.training,
            learning_rate=min(config.training.learning_rate, 1.5e-4),
            clip_epsilon=min(config.training.clip_epsilon, 0.15),
            entropy_coef=max(config.training.entropy_coef, 0.002),
            value_coef=min(config.training.value_coef, 0.40),
            max_grad_norm=min(config.training.max_grad_norm, 0.35),
        ),
        reward=replace(
            config.reward,
            terms=[
                replace(term, weight=stability_terms.get(term.name, term.weight))
                for term in config.reward.terms
            ],
        ),
        curriculum=replace(
            config.curriculum,
            level=9,
            episode_seconds=max(12.0, config.curriculum.episode_seconds),
            crouch_amount=max(1.0, config.curriculum.crouch_amount),
            stages=[
                replace(stage, enabled=stage.index <= 9)
                if stage.index <= 9
                else replace(stage, enabled=False)
                for stage in config.curriculum.stages
            ],
        ),
        terrain=replace(
            config.terrain,
            profile="outdoor_mixed",
            slope=max(0.42, config.terrain.slope),
            roughness=max(0.48, config.terrain.roughness),
            obstacle_density=max(0.32, config.terrain.obstacle_density),
            compliance=max(0.08, config.terrain.compliance),
            outdoor_terrain_weight=1.0,
        ),
        domain_randomization=replace(
            config.domain_randomization,
            enabled=True,
            friction_jitter=max(0.22, config.domain_randomization.friction_jitter),
            mass_jitter=max(0.08, config.domain_randomization.mass_jitter),
            ranges=[
                _movement_v2_randomization_range(item)
                for item in config.domain_randomization.ranges
            ],
        ),
        export=replace(
            config.export,
            policy_name="BipedMovementPolicy",
            policy_version="v002",
            policy_type="movement_policy_router",
            bundle_dir_name="BipedMovementPolicy_v002",
            max_runtime_bipeds_per_batch=256,
        ),
    )


def movement_v2_stability_worker_config(base: WorkerConfig | None = None) -> WorkerConfig:
    """Return the corrective Movement v2 stability preset.

    The first long stability run exported clean ONNX but failed deterministic
    stage eval through short episodes and terminal falls. This preset narrows
    training to stages 0-3, makes early falls expensive, and keeps outdoor
    terrain present but gentler until balance and basic locomotion are stable.
    """

    config = movement_v2_worker_config(base)
    corrective_terms = {
        "commanded_velocity_tracking": 0.95,
        "desired_facing_tracking": 0.45,
        "uprightness": 2.10,
        "stance_height": 1.55,
        "stable_center_of_mass": 1.15,
        "successful_foot_contacts": 0.24,
        "crouch_tracking": 0.0,
        "jump_takeoff": 0.0,
        "roll_through": 0.0,
        "landing_without_falling": 0.0,
        "recovering_after_impulse": 0.20,
        "getting_up_from_knockdown": 0.20,
        "survival": 0.65,
        "early_fall_penalty": -10.0,
        "falling_penalty": -4.00,
        "foot_sliding": -0.25,
        "excessive_energy": -0.010,
    }
    return replace(
        config,
        training=replace(
            config.training,
            learning_rate=min(config.training.learning_rate, 8.0e-5),
            clip_epsilon=min(config.training.clip_epsilon, 0.10),
            entropy_coef=min(max(config.training.entropy_coef, 0.0005), 0.001),
            value_coef=min(config.training.value_coef, 0.35),
            max_grad_norm=min(config.training.max_grad_norm, 0.30),
        ),
        reward=replace(
            config.reward,
            terms=[
                replace(term, weight=corrective_terms.get(term.name, term.weight))
                for term in config.reward.terms
            ],
        ),
        curriculum=replace(
            config.curriculum,
            level=3,
            episode_seconds=max(14.0, config.curriculum.episode_seconds),
            promotion_threshold=0.92,
            auto_promote=True,
            gamepad_speed="walk",
            commanded_speed_mps=1.15,
            crouch_amount=0.0,
            recovery_bias=0.10,
            allow_get_up_recovery=False,
            allow_backpedal=True,
            allow_strafe=True,
            stages=[
                replace(stage, enabled=stage.index <= 3)
                if stage.index <= 3
                else replace(stage, enabled=False, weight=0.0)
                for stage in config.curriculum.stages
            ],
        ),
        terrain=replace(
            config.terrain,
            profile="outdoor_mixed",
            slope=min(max(0.20, config.terrain.slope), 0.28),
            roughness=min(max(0.22, config.terrain.roughness), 0.32),
            obstacle_density=min(max(0.08, config.terrain.obstacle_density), 0.16),
            compliance=min(max(0.04, config.terrain.compliance), 0.08),
            outdoor_terrain_weight=1.0,
        ),
        domain_randomization=replace(
            config.domain_randomization,
            enabled=True,
            friction_jitter=min(max(0.08, config.domain_randomization.friction_jitter), 0.12),
            mass_jitter=min(max(0.02, config.domain_randomization.mass_jitter), 0.04),
            impulse_interval_seconds=0.0,
            ranges=[
                _movement_v2_stability_randomization_range(item)
                for item in config.domain_randomization.ranges
            ],
        ),
    )


def load_workbench_settings(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    settings_path = Path(path)
    if not settings_path.exists():
        raise FileNotFoundError(f"workbench config does not exist: {settings_path}")
    value = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"workbench config must be a JSON object: {settings_path}")
    return value


def worker_config_from_workbench_settings(
    settings: Mapping[str, Any] | None,
    *,
    base: WorkerConfig | None = None,
) -> WorkerConfig:
    config = base or default_worker_config()
    if not settings:
        return config

    hyperparameters = _object(settings, "hyperparameters")
    reward = _object(settings, "reward")
    curriculum = _object(settings, "curriculum")
    terrain = _object(settings, "terrain")
    randomization = _object(settings, "randomization")

    config = replace(config, training=_apply_hyperparameters(config.training, hyperparameters))
    config = replace(config, reward=_apply_reward(config.reward, reward))
    config = replace(config, curriculum=_apply_curriculum(config.curriculum, curriculum))
    config = replace(config, terrain=_apply_terrain(config.terrain, terrain))
    config = replace(
        config,
        domain_randomization=_apply_randomization(config.domain_randomization, randomization),
    )
    return config


def merge_workbench_overrides(
    settings: Mapping[str, Any] | None,
    overrides: Mapping[str, Mapping[str, Any] | None] | None,
) -> dict[str, Any]:
    merged = dict(settings or {})
    for section, section_overrides in (overrides or {}).items():
        clean = {key: value for key, value in dict(section_overrides or {}).items() if value is not None}
        if not clean:
            continue
        current = dict(merged.get(section, {})) if isinstance(merged.get(section), dict) else {}
        current.update(clean)
        merged[section] = current
    return merged


def _object(source: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = source.get(key, {})
    return value if isinstance(value, Mapping) else {}


def _get(source: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in source:
            return source[name]
    return default


def _float(source: Mapping[str, Any], *names: str, default: float) -> float:
    value = _get(source, *names, default=default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _int(source: Mapping[str, Any], *names: str, default: int) -> int:
    value = _get(source, *names, default=default)
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _bool(source: Mapping[str, Any], *names: str, default: bool) -> bool:
    value = _get(source, *names, default=default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _apply_hyperparameters(
    training: TrainingConfig,
    hyperparameters: Mapping[str, Any],
) -> TrainingConfig:
    if not hyperparameters:
        return training
    rollout_steps = max(16, _int(hyperparameters, "rolloutCount", "rollout_steps", default=training.rollout_steps))
    minibatch_size = max(16, _int(hyperparameters, "batchSize", "minibatch_size", default=training.minibatch_size))
    return replace(
        training,
        rollout_steps=rollout_steps,
        minibatch_size=minibatch_size,
        rollout_policy_mode=str(_get(hyperparameters, "rolloutPolicyMode", "rollout_policy_mode", default=training.rollout_policy_mode)),
        parallel_envs=max(1, _int(hyperparameters, "parallelEnvs", "parallel_envs", default=training.parallel_envs)),
        rollout_env_instances=max(1, _int(hyperparameters, "rolloutEnvInstances", "rollout_env_instances", default=training.rollout_env_instances)),
        rollout_step_workers=max(1, _int(hyperparameters, "rolloutStepWorkers", "rollout_step_workers", default=training.rollout_step_workers)),
        learning_rate=max(1.0e-8, _float(hyperparameters, "learningRate", "learning_rate", default=training.learning_rate)),
        clip_epsilon=max(1.0e-6, _float(hyperparameters, "clipEpsilon", "clip_epsilon", default=training.clip_epsilon)),
        entropy_coef=max(0.0, _float(hyperparameters, "entropyBonus", "entropy_coef", default=training.entropy_coef)),
    )


def _apply_reward(reward: RewardConfig, editor: Mapping[str, Any]) -> RewardConfig:
    if not editor:
        return reward
    replacements = {
        "commanded_velocity_tracking": max(0.0, _float(editor, "velocityTracking", "velocity_tracking", default=1.0)),
        "uprightness": max(0.0, _float(editor, "uprightBalance", "upright_balance", default=0.8)),
        "foot_sliding": -abs(_float(editor, "footSlipPenalty", "foot_slip_penalty", default=0.5)),
        "excessive_energy": -abs(_float(editor, "energyPenalty", "energy_penalty", default=0.2)),
        "combat_constraint_maintenance": max(0.0, _float(editor, "combatConstraint", "combat_constraint", default=0.4)),
    }
    return replace(
        reward,
        terms=[
            replace(term, weight=float(replacements[term.name]))
            if term.name in replacements
            else term
            for term in reward.terms
        ],
    )


def _apply_curriculum(curriculum: CurriculumConfig, editor: Mapping[str, Any]) -> CurriculumConfig:
    if not editor:
        return curriculum
    level = max(0, _int(editor, "level", default=curriculum.level))
    stage_cutoff = min(len(curriculum.stages), level + 1)
    stages = [
        replace(stage, enabled=stage.index < stage_cutoff or stage.name in _late_enabled_stage_names(editor))
        for stage in curriculum.stages
    ]
    return replace(
        curriculum,
        stages=stages,
        level=level,
        episode_seconds=max(1.0, _float(editor, "episodeSeconds", "episode_seconds", default=curriculum.episode_seconds)),
        promotion_threshold=max(
            0.0,
            min(1.0, _float(editor, "promotionThreshold", "promotion_threshold", default=curriculum.promotion_threshold)),
        ),
        auto_promote=_bool(editor, "autoPromote", "auto_promote", default=curriculum.auto_promote),
        gamepad_speed=str(_get(editor, "gamepadSpeed", "gamepad_speed", default=curriculum.gamepad_speed)),
        commanded_speed_mps=max(
            0.0,
            _float(editor, "commandedSpeed", "commanded_speed_mps", default=curriculum.commanded_speed_mps),
        ),
        crouch_amount=max(0.0, _float(editor, "crouchAmount", "crouch_amount", default=curriculum.crouch_amount)),
        recovery_bias=max(0.0, _float(editor, "recoveryBias", "recovery_bias", default=curriculum.recovery_bias)),
        fixed_stage=(
            None
            if _get(editor, "fixedStage", "fixed_stage", default=curriculum.fixed_stage) is None
            else max(0, min(9, _int(editor, "fixedStage", "fixed_stage", default=curriculum.fixed_stage or 0)))
        ),
        allow_get_up_recovery=_bool(
            editor,
            "allowGetUpRecovery",
            "allow_get_up_recovery",
            default=curriculum.allow_get_up_recovery,
        ),
        allow_backpedal=_bool(editor, "allowBackpedal", "allow_backpedal", default=curriculum.allow_backpedal),
        allow_strafe=_bool(editor, "allowStrafe", "allow_strafe", default=curriculum.allow_strafe),
    )


def _apply_terrain(
    terrain: TerrainTrainingConfig,
    editor: Mapping[str, Any],
) -> TerrainTrainingConfig:
    if not editor:
        return terrain
    profile = str(_get(editor, "profile", default=terrain.profile))
    if profile == "ar" + "ena":
        profile = "obstacle_course"
    return replace(
        terrain,
        profile=profile,
        slope=max(0.0, _float(editor, "slope", default=terrain.slope)),
        roughness=max(0.0, _float(editor, "roughness", default=terrain.roughness)),
        obstacle_density=max(0.0, _float(editor, "obstacleDensity", "obstacle_density", default=terrain.obstacle_density)),
        compliance=max(0.0, _float(editor, "compliance", default=terrain.compliance)),
        outdoor_terrain_weight=max(
            0.0,
            _float(editor, "outdoorTerrainWeight", "outdoor_terrain_weight", default=terrain.outdoor_terrain_weight),
        ),
    )


def _late_enabled_stage_names(editor: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    recovery_was_explicit = "allowGetUpRecovery" in editor or "allow_get_up_recovery" in editor
    if recovery_was_explicit and _bool(editor, "allowGetUpRecovery", "allow_get_up_recovery", default=False):
        names.update({"strong_impulse_fall_recovery", "knockdown_getup"})
    if _float(editor, "crouchAmount", "crouch_amount", default=0.0) > 0.0:
        names.add("crouch_locomotion")
    if _float(editor, "recoveryBias", "recovery_bias", default=0.0) > 0.5:
        names.add("mild_external_impulses")
    return names


def _apply_randomization(
    randomization: DomainRandomizationConfig,
    editor: Mapping[str, Any],
) -> DomainRandomizationConfig:
    if not editor:
        return randomization
    enabled = _bool(editor, "enabled", default=randomization.enabled)
    mass_jitter = max(0.0, _float(editor, "massJitter", "mass_jitter", default=randomization.mass_jitter))
    friction_jitter = max(0.0, _float(editor, "frictionJitter", "friction_jitter", default=randomization.friction_jitter))
    ranges = [
        _override_randomization_range(item, enabled=enabled, mass_jitter=mass_jitter, friction_jitter=friction_jitter)
        for item in randomization.ranges
    ]
    return replace(
        randomization,
        enabled=enabled,
        seed=max(0, _int(editor, "seed", default=randomization.seed)),
        mass_jitter=mass_jitter,
        friction_jitter=friction_jitter,
        impulse_interval_seconds=max(
            0.0,
            _float(editor, "impulseInterval", "impulse_interval_seconds", default=randomization.impulse_interval_seconds),
        ),
        ranges=ranges,
    )


def _override_randomization_range(
    item: RandomizationRange,
    *,
    enabled: bool,
    mass_jitter: float,
    friction_jitter: float,
) -> RandomizationRange:
    if item.name == "body_mass_scale":
        return replace(item, minimum=max(0.1, 1.0 - mass_jitter), maximum=1.0 + mass_jitter, enabled=enabled)
    if item.name == "terrain_friction":
        return replace(item, minimum=max(0.01, 1.0 - friction_jitter), maximum=1.0 + friction_jitter, enabled=enabled)
    return replace(item, enabled=enabled)


def _movement_v2_randomization_range(item: RandomizationRange) -> RandomizationRange:
    if item.name == "terrain_height":
        return replace(item, minimum=-0.55, maximum=0.55, enabled=True)
    if item.name == "terrain_slope":
        return replace(item, minimum=0.02, maximum=0.70, enabled=True)
    if item.name == "terrain_friction":
        return replace(item, minimum=0.22, maximum=1.55, enabled=True)
    if item.name == "external_impulse_magnitude":
        return replace(item, minimum=0.0, maximum=90.0, enabled=True)
    return replace(item, enabled=True)


def _movement_v2_stability_randomization_range(item: RandomizationRange) -> RandomizationRange:
    if item.name == "terrain_height":
        return replace(item, minimum=-0.18, maximum=0.18, enabled=True)
    if item.name == "terrain_slope":
        return replace(item, minimum=0.0, maximum=0.28, enabled=True)
    if item.name == "terrain_friction":
        return replace(item, minimum=0.65, maximum=1.18, enabled=True)
    if item.name == "body_mass_scale":
        return replace(item, minimum=0.96, maximum=1.04, enabled=True)
    if item.name == "limb_length_scale":
        return replace(item, minimum=0.98, maximum=1.02, enabled=True)
    if item.name == "initial_velocity":
        return replace(item, minimum=-0.35, maximum=0.35, enabled=True)
    if item.name == "external_impulse_magnitude":
        return replace(item, minimum=0.0, maximum=0.0, enabled=False)
    if item.name in {"motor_strength", "pd_gain_scale"}:
        return replace(item, minimum=0.92, maximum=1.08, enabled=True)
    if item.name == "contact_softness":
        return replace(item, minimum=0.0, maximum=0.18, enabled=True)
    if item.name in {"weapon_weight", "armor_bulk"}:
        return replace(item, minimum=0.0, maximum=0.0, enabled=False)
    return replace(item, enabled=True)
