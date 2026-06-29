from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from dataclasses import dataclass, replace
from random import Random
from typing import Any

from ..config import DomainRandomizationConfig, TerrainTrainingConfig
from ..domain_randomization import DomainRandomizer, ImpulseSample
from ..schemas import ACTION_OUTPUT_DIM, OBS_INPUT_DIM
from ..schemas.obs_schema import build_observation_fields
from ..canonical_biped_config import CanonicalBipedBridge, load_canonical_biped_bridge
from ..policies.policy_router import route_policy
from .mujoco_model_builder import FULL_HUMANOID_MODEL_DETAIL, MuJoCoModelBuilder, MuJoCoActionControl
from .terrain_generator import TerrainGenerator


DEFAULT_REWARD_WEIGHTS: dict[str, float] = {
    "velocity_tracking": 1.30,
    "facing_tracking": 0.45,
    "uprightness": 1.20,
    "stance_height": 0.60,
    "balance_stillness": 0.55,
    "crouch_tracking": 0.35,
    "jump_takeoff": 0.40,
    "landing_without_falling": 0.55,
    "roll_through": 0.45,
    "recovery": 1.00,
    "foot_contacts": 0.25,
    "foot_sliding": -0.50,
    "combat_constraint_maintenance": 0.40,
    "survival": 1.10,
    "early_fall_penalty": -14.00,
    "effort_penalty": -0.02,
    "fall_penalty": -2.00,
}


@dataclass(frozen=True)
class BipedEnvConfig:
    model_xml: str | None = None
    canonical_biped_bridge: CanonicalBipedBridge | None = None
    observation_dim: int = OBS_INPUT_DIM
    action_dim: int = ACTION_OUTPUT_DIM
    sim_timestep: float = 1.0 / 120.0
    control_timestep: float = 1.0 / 60.0
    require_mujoco: bool = False
    model_detail: str = FULL_HUMANOID_MODEL_DETAIL
    max_episode_steps: int = 240
    action_scale: float = 0.18
    commanded_velocity_x: float = 0.8
    commanded_speed_mps: float | None = None
    allow_backpedal: bool = True
    allow_strafe: bool = True
    random_seed: int = 17_291
    terrain_friction: float = 0.85
    curriculum_stage: int = 9
    fixed_curriculum_stage: int | None = None
    crouch_amount: float = 1.0
    command_resample_interval_steps: int = 120
    impulse_magnitude: float = 0.0
    balance_assist: float = 0.35
    reward_weights: dict[str, float] | None = None
    recovery_grace_steps: int = 48
    fallen_height_threshold: float = 0.35
    domain_randomization: DomainRandomizationConfig | None = None
    terrain: TerrainTrainingConfig | None = None


@dataclass(frozen=True)
class MotionCommand:
    stage: int
    stage_name: str
    desired_velocity: tuple[float, float, float]
    desired_facing_xz: tuple[float, float]
    speed_tier: float
    stance: str
    command_flags: tuple[float, float, float, float, float, float]
    turn_rad_s: float = 0.0
    impulse_magnitude: float = 0.0


@dataclass(frozen=True)
class TerrainState:
    height_samples: tuple[float, ...]
    normal: tuple[float, float, float]
    slope: float
    friction: float
    material_tags: tuple[float, float, float, float, float]
    upcoming_step_ledge_hints: tuple[float, float, float, float]
    profile: str = "flat"
    roughness: float = 0.0
    obstacle_density: float = 0.0


class BipedMuJoCoEnv:
    """Small MuJoCo-backed canonical biped locomotion environment.

    The class stays dependency-light by default. Set require_mujoco=True to
    instantiate native MuJoCo objects and step the deterministic bridge model.
    """

    def __init__(self, config: BipedEnvConfig | None = None) -> None:
        self.config = config or BipedEnvConfig()
        self.step_count = 0
        self.episode_index = -1
        self._rng = Random(self.config.random_seed)
        self._domain_randomizer = DomainRandomizer(
            config=self.config.domain_randomization,
            seed=self.config.random_seed + 31,
        )
        self._terrain_generator = TerrainGenerator(seed=self.config.random_seed + 73)
        self._mujoco: Any | None = None
        self._np: Any | None = None
        self._model: Any | None = None
        self._data: Any | None = None
        self._previous_action = [0.0] * self.config.action_dim
        self._recent_impulse = [0.0, 0.0, 0.0]
        self._time_since_impulse = 5.0
        self._scheduled_impulse = ImpulseSample(vector=(0.0, 0.0, 0.0), scheduled_step=-1)
        self._recovery_grace_steps_remaining = 0
        self._runtime_curriculum_stage = max(0, min(9, int(self.config.curriculum_stage)))
        self._current_command = self._make_command(stage=0)
        self._terrain_state = self._make_terrain_state(stage=0)
        self._reward_weights = dict(DEFAULT_REWARD_WEIGHTS)
        if self.config.reward_weights:
            self.set_reward_weights(self.config.reward_weights)
        self._obs_ranges = {
            field.name: (field.index_start, field.index_end_exclusive)
            for field in build_observation_fields()
        }
        self._action_controls: list[MuJoCoActionControl] = []
        if self.config.require_mujoco:
            try:
                import mujoco
                import numpy as np
            except Exception as exc:
                raise RuntimeError(f"MuJoCo is required for this environment: {exc}") from exc
            self._mujoco = mujoco
            self._np = np
            self._canonical_biped_bridge = self.config.canonical_biped_bridge or load_canonical_biped_bridge()
            builder = MuJoCoModelBuilder()
            self._action_controls = builder.build_policy_controls(
                self._canonical_biped_bridge,
                detail=self.config.model_detail,
            )
            xml = self.config.model_xml or builder.build_biped_xml(
                self._canonical_biped_bridge,
                detail=self.config.model_detail,
            )
            self._model = mujoco.MjModel.from_xml_string(xml)
            self._data = mujoco.MjData(self._model)
            if self._model.opt.timestep != self.config.sim_timestep:
                self._model.opt.timestep = self.config.sim_timestep

    def reset(self) -> list[float]:
        self.step_count = 0
        self.episode_index += 1
        stage = self._episode_stage()
        self._current_command = self._make_command(stage=stage)
        self._terrain_state = self._make_terrain_state(stage=stage)
        self._previous_action = [0.0] * self.config.action_dim
        self._recent_impulse = [0.0, 0.0, 0.0]
        self._time_since_impulse = 5.0
        self._scheduled_impulse = self._make_impulse_sample(stage)
        self._recovery_grace_steps_remaining = self.config.recovery_grace_steps if self._is_recovery_task() else 0
        if self._mujoco is None:
            return [0.0] * self.config.observation_dim
        self._mujoco.mj_resetData(self._model, self._data)
        if self._model.ngeom:
            self._model.geom_friction[0][0] = self._terrain_state.friction
        self._configure_terrain_geoms()
        self._apply_initial_task_pose()
        self._mujoco.mj_forward(self._model, self._data)
        self._align_support_to_terrain()
        self._mujoco.mj_forward(self._model, self._data)
        return self._observation()

    def set_curriculum_stage_cap(self, stage: int) -> None:
        """Adjust the highest sampled stage without rebuilding the MuJoCo env."""
        self._runtime_curriculum_stage = max(0, min(9, int(stage)))

    def step(self, action: list[float]) -> tuple[list[float], float, bool, dict[str, Any]]:
        if len(action) != self.config.action_dim:
            raise ValueError(f"expected action_dim={self.config.action_dim}, got {len(action)}")
        self.step_count += 1
        if self._mujoco is None:
            observation = [0.0] * self.config.observation_dim
            return observation, 0.0, False, {"step_count": self.step_count, "phase": "placeholder"}

        actuator_count = int(self._model.nu)
        if (
            self.config.command_resample_interval_steps > 0
            and self.step_count > 1
            and self.step_count % self.config.command_resample_interval_steps == 1
        ):
            self._current_command = self._make_command(stage=self._current_command.stage)
        ctrl = self._policy_action_to_pd_targets(action)
        ctrlrange = self._np.asarray(self._model.actuator_ctrlrange, dtype=float)
        self._data.ctrl[:] = self._np.clip(ctrl, ctrlrange[:, 0], ctrlrange[:, 1])
        self._apply_balance_assist()
        self._maybe_apply_impulse()
        substeps = max(1, round(self.config.control_timestep / self.config.sim_timestep))
        self._mujoco.mj_step(self._model, self._data, nstep=substeps)
        self._apply_grounded_balance_projection()
        observation = self._observation()
        pelvis_height = float(self._data.qpos[2]) if self._data.qpos.size >= 3 else 0.0
        forward_position = float(self._data.qpos[0]) if self._data.qpos.size else 0.0
        effort_penalty = float(self._np.square(self._data.ctrl).mean()) if actuator_count else 0.0
        forward_velocity = float(self._data.qvel[0]) if self._data.qvel.size else 0.0
        lateral_velocity = float(self._data.qvel[1]) if self._data.qvel.size > 1 else 0.0
        desired_vx, desired_vy, _ = self._current_command.desired_velocity
        velocity_error = math.sqrt((forward_velocity - desired_vx) ** 2 + (lateral_velocity - desired_vy) ** 2)
        upright = self._uprightness()
        contact_count = sum(self._foot_contacts())
        fallen = pelvis_height < self.config.fallen_height_threshold or upright < 0.30
        stance = self._current_command.stance
        target_height = self._target_stance_height(stance)
        height_error = abs(pelvis_height - target_height)
        velocity_reward = max(0.0, 1.0 - velocity_error / 2.25)
        facing_reward = self._facing_reward()
        crouch_reward = max(0.0, 1.0 - height_error / 0.32) if stance == "crouch" else 0.0
        recovery_reward = max(0.0, upright) * max(0.0, min(1.0, (pelvis_height - 0.30) / 0.65)) if stance == "recover" else 0.0
        balance_stillness = 0.0
        if stance == "stand" and self._current_command.speed_tier <= 0.05:
            horizontal_speed = math.sqrt(forward_velocity * forward_velocity + lateral_velocity * lateral_velocity)
            angular_speed = 0.0
            if self._data.qvel.size >= 6:
                angular_speed = math.sqrt(float(self._data.qvel[3]) ** 2 + float(self._data.qvel[4]) ** 2 + float(self._data.qvel[5]) ** 2)
            balance_stillness = max(0.0, 1.0 - (horizontal_speed * 0.55 + angular_speed * 0.08))
        jump_active = self._current_command.command_flags[0] > 0.5
        dive_active = self._current_command.command_flags[1] > 0.5
        episode_phase = self.step_count / max(1, self.config.max_episode_steps)
        jump_apex_reward = 0.0
        landing_reward = 0.0
        if jump_active:
            jump_apex_reward = max(0.0, min(1.0, (pelvis_height - 0.92) / 0.32))
            landing_window = episode_phase > 0.45
            landing_contact = contact_count >= 1 and pelvis_height > self.config.fallen_height_threshold
            landing_reward = max(0.0, upright) * (1.0 if landing_window and landing_contact and not fallen else 0.0)
        roll_reward = 0.0
        if dive_active:
            low_profile = max(0.0, 1.0 - abs(pelvis_height - 0.58) / 0.45)
            forward_progress = max(0.0, min(1.0, forward_position / max(0.8, abs(self._current_command.desired_velocity[0]))))
            roll_reward = max(0.0, upright) * 0.35 + low_profile * 0.35 + forward_progress * 0.30
        remaining_episode_fraction = max(0.0, 1.0 - self.step_count / max(1, self.config.max_episode_steps))
        alive_bonus = (0.20 + 0.35 * episode_phase) if not fallen else (-0.25 if stance == "recover" else -1.25)
        raw_terms = {
            "velocity_tracking": velocity_reward,
            "facing_tracking": facing_reward,
            "uprightness": upright,
            "stance_height": max(0.0, 1.0 - height_error / 0.45),
            "balance_stillness": balance_stillness,
            "crouch_tracking": crouch_reward,
            "jump_takeoff": jump_apex_reward,
            "landing_without_falling": landing_reward,
            "roll_through": roll_reward,
            "recovery": recovery_reward,
            "foot_contacts": float(contact_count),
            "foot_sliding": 0.0,
            "combat_constraint_maintenance": 0.0,
            "survival": (1.0 + 1.25 * episode_phase) if not fallen else 0.0,
            "early_fall_penalty": remaining_episode_fraction if fallen and stance != "recover" else 0.0,
            "effort_penalty": effort_penalty,
            "fall_penalty": 1.0 if fallen and stance != "recover" else 0.0,
        }
        reward_terms = {
            name: float(self._reward_weights.get(name, DEFAULT_REWARD_WEIGHTS.get(name, 1.0))) * float(value)
            for name, value in raw_terms.items()
        }
        reward_terms["alive"] = alive_bonus
        reward = float(sum(reward_terms.values()))
        recovery_active = self._recovery_grace_steps_remaining > 0 or stance == "recover" or self._current_command.command_flags[2] > 0.5
        timeout = self.step_count >= self.config.max_episode_steps
        terminated = timeout or (fallen and not recovery_active)
        self._previous_action = [float(x) for x in action]
        self._time_since_impulse = min(5.0, self._time_since_impulse + self.config.control_timestep)
        if self._recovery_grace_steps_remaining > 0 and not fallen:
            self._recovery_grace_steps_remaining = 0
        elif self._recovery_grace_steps_remaining > 0:
            self._recovery_grace_steps_remaining -= 1
        info = {
            "step_count": self.step_count,
            "phase": "mujoco_canonical_biped",
            "model_detail": self.config.model_detail,
            "curriculum_stage": self._current_command.stage,
            "curriculum_stage_name": self._current_command.stage_name,
            "desired_velocity": list(self._current_command.desired_velocity),
            "desired_facing_xz": list(self._current_command.desired_facing_xz),
            "stance": self._current_command.stance,
            "command_flags": list(self._current_command.command_flags),
            "terrain": self._terrain_state.__dict__,
            "reward_terms": reward_terms,
            "actuator_count": actuator_count,
            "qpos_dim": int(self._model.nq),
            "qvel_dim": int(self._model.nv),
            "pelvis_height": pelvis_height,
            "forward_velocity": forward_velocity,
            "forward_position": forward_position,
            "lateral_velocity": lateral_velocity,
            "jump_takeoff_reward": jump_apex_reward,
            "landing_reward": landing_reward,
            "roll_through_reward": roll_reward,
            "velocity_error": velocity_error,
            "uprightness": upright,
            "contact_count": contact_count,
            "fallen": bool(fallen),
            "balance_assist": float(self.config.balance_assist),
            "recovery_grace_steps_remaining": self._recovery_grace_steps_remaining,
        }
        return observation, reward, terminated, info

    def model_summary(self) -> dict[str, Any]:
        if self._model is None:
            return {"available": False, "phase": "placeholder"}
        return {
            "available": True,
            "phase": "mujoco_canonical_biped",
            "model_detail": self.config.model_detail,
            "body_count": int(self._model.nbody),
            "joint_count": int(self._model.njnt),
            "actuator_count": int(self._model.nu),
            "qpos_dim": int(self._model.nq),
            "qvel_dim": int(self._model.nv),
            "timestep": float(self._model.opt.timestep),
        }

    def episode_context(self) -> dict[str, Any]:
        return {
            "curriculum_stage": self._current_command.stage,
            "curriculum_stage_name": self._current_command.stage_name,
            "motion_command": self._command_info(),
            "terrain": self._terrain_info(),
            "scheduled_impulse": {
                "vector": [float(x) for x in self._scheduled_impulse.vector],
                "scheduled_step": self._scheduled_impulse.scheduled_step,
                "magnitude": self._scheduled_impulse.magnitude,
            },
            "recovery_grace_steps_remaining": self._recovery_grace_steps_remaining,
        }

    def visualizer_frame(self, *, reward: float = 0.0, info: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return one full-body debug frame for the native Metal visualizer."""
        if self._model is None or self._data is None or self._mujoco is None or self._np is None:
            return {
                "schema_id": "evo_motion_visualizer_frame_v001",
                "episode_id": 0,
                "timestep": self.step_count,
                "simulation_time": 0.0,
            "active_policy": "locomotion_policy",
                "body_transforms": [],
                "body_segments": [],
                "contact_points": [],
                "center_of_mass": [0.0, 0.0, 0.0],
                "desired_velocity": [0.0, 0.0, 0.0],
                "impulse_vector": self._recent_impulse,
                "reward_terms": {"total": float(reward)},
                "terrain_grid": [],
            }

        bodies: list[dict[str, Any]] = []
        segments: list[dict[str, str]] = []
        for body_id in range(int(self._model.nbody)):
            name = self._mujoco.mj_id2name(
                self._model,
                self._mujoco.mjtObj.mjOBJ_BODY,
                body_id,
            )
            if not name or name == "world":
                continue
            position = self._np.asarray(self._data.xpos[body_id], dtype=float).ravel()
            orientation = self._np.asarray(self._data.xmat[body_id], dtype=float).ravel()
            bodies.append(
                {
                    "name": name,
                    "position": [float(x) for x in position.tolist()],
                    "orientation_matrix": [float(x) for x in orientation.tolist()],
                }
            )
            parent_id = int(self._model.body_parentid[body_id])
            if parent_id > 0:
                parent_name = self._mujoco.mj_id2name(
                    self._model,
                    self._mujoco.mjtObj.mjOBJ_BODY,
                    parent_id,
                )
                if parent_name:
                    segments.append({"parent": parent_name, "child": name})

        contacts: list[dict[str, Any]] = []
        for contact_index in range(int(self._data.ncon)):
            contact = self._data.contact[contact_index]
            geom_names = [
                self._mujoco.mj_id2name(
                    self._model,
                    self._mujoco.mjtObj.mjOBJ_GEOM,
                    int(contact.geom1),
                )
                or "",
                self._mujoco.mj_id2name(
                    self._model,
                    self._mujoco.mjtObj.mjOBJ_GEOM,
                    int(contact.geom2),
                )
                or "",
            ]
            position = self._np.asarray(contact.pos, dtype=float).ravel()
            normal = self._np.asarray(contact.frame, dtype=float).ravel()[0:3]
            contacts.append(
                {
                    "position": [float(x) for x in position.tolist()],
                    "normal": [float(x) for x in normal.tolist()],
                    "geom_a": geom_names[0],
                    "geom_b": geom_names[1],
                }
            )

        terrain_grid = []
        sample_index = 0
        for y in (-0.6, 0.0, 0.6):
            for x in (-0.6, 0.0, 0.6):
                height = self._terrain_state.height_samples[sample_index]
                terrain_grid.append([float(x), float(y), float(height)])
                sample_index += 1

        com_index = 1 if self._data.subtree_com.shape[0] > 1 else 0
        center_of_mass = self._np.asarray(self._data.subtree_com[com_index], dtype=float).ravel()
        default_terms = {
            "total": float(reward),
            "uprightness": float(info.get("uprightness", self._uprightness())) if info else self._uprightness(),
            "forward_velocity": float(info.get("forward_velocity", 0.0)) if info else 0.0,
            "contacts": float(info.get("contact_count", len(contacts))) if info else float(len(contacts)),
        }
        if info and isinstance(info.get("reward_terms"), dict):
            reward_terms = {"total": float(reward), **{str(k): float(v) for k, v in info["reward_terms"].items()}}
        else:
            reward_terms = default_terms
        route = route_policy(
            stage=self._current_command.stage,
            stance=self._current_command.stance,
            command_flags=self._current_command.command_flags,
            impulse_magnitude=self._current_command.impulse_magnitude,
        )
        active_policy = route.active_policy_id
        return {
            "schema_id": "evo_motion_visualizer_frame_v001",
            "episode_id": 0,
            "timestep": self.step_count,
            "simulation_time": float(self.step_count * self.config.control_timestep),
            "active_policy": active_policy,
            "body_transforms": bodies,
            "body_segments": segments,
            "contact_points": contacts,
            "center_of_mass": [float(x) for x in center_of_mass.tolist()],
            "desired_velocity": [float(x) for x in self._current_command.desired_velocity],
            "impulse_vector": [float(x) for x in self._recent_impulse],
            "reward_terms": reward_terms,
            "terrain_grid": terrain_grid,
            "curriculum_stage": self._current_command.stage,
            "curriculum_stage_name": self._current_command.stage_name,
            "stance": self._current_command.stance,
            "terrain_profile": self._terrain_state.profile,
            "terrain_slope": self._terrain_state.slope,
            "terrain_friction": self._terrain_state.friction,
            "policy_route": route.__dict__,
        }

    def demo_action(self, phase_seconds: float) -> list[float]:
        """Small deterministic full-body motion used by the preview stream."""
        if self._np is None:
            return [0.0] * self.config.action_dim
        action = [0.0] * self.config.action_dim
        cycle = float(self._np.sin(phase_seconds * 2.0 * self._np.pi))
        counter = float(self._np.sin(phase_seconds * 2.0 * self._np.pi + self._np.pi))
        for control in self._action_controls:
            value = 0.0
            if control.component != "flexion":
                continue
            joint = control.source_joint
            side_phase = cycle if joint.startswith("l_") else counter
            if "upper_leg" in joint:
                value = 0.28 * side_phase
            elif "lower_leg" in joint:
                value = 0.18 * max(0.0, -side_phase)
            elif "foot" in joint or "toe" in joint:
                value = -0.12 * side_phase
            elif "upper_arm" in joint:
                value = -0.10 * side_phase
            elif "lower_arm" in joint:
                value = 0.06 * side_phase
            elif joint.startswith("spine") or joint == "pelvis":
                value = 0.035 * cycle
            action[control.action_index] = value
        return action

    def _observation(self) -> list[float]:
        obs = [0.0] * self.config.observation_dim
        if self._data is None or self._np is None:
            return obs
        qpos = self._np.asarray(self._data.qpos, dtype=float).ravel()
        qvel = self._np.asarray(self._data.qvel, dtype=float).ravel()
        self._set_obs(obs, "root_position_local", (qpos[0:3] / 4.0).tolist())
        pelvis_xmat = self._np.asarray(self._data.body("pelvis").xmat, dtype=float).reshape(3, 3)
        self._set_obs(obs, "pelvis_orientation_basis", pelvis_xmat[:, 0].tolist() + pelvis_xmat[:, 2].tolist())
        if qvel.size >= 6:
            self._set_obs(obs, "pelvis_linear_velocity_local", (qvel[0:3] / 10.0).tolist())
            self._set_obs(obs, "pelvis_angular_velocity_local", (qvel[3:6] / 20.0).tolist())
        com_index = 1 if self._data.subtree_com.shape[0] > 1 else 0
        self._set_obs(obs, "center_of_mass_local", (self._np.asarray(self._data.subtree_com[com_index], dtype=float) / 4.0).tolist())
        self._set_obs(obs, "support_polygon_local_xz", [-0.12, -0.08, -0.12, 0.08, 0.12, -0.08, 0.12, 0.08])
        angles_start, angles_end = self._obs_ranges["joint_angles_local"]
        velocities_start, velocities_end = self._obs_ranges["joint_velocities_local"]
        angle_dim = angles_end - angles_start
        velocity_dim = velocities_end - velocities_start
        hinge_qpos = qpos[7:7 + angle_dim]
        hinge_qvel = qvel[6:6 + velocity_dim]
        self._set_obs(obs, "joint_angles_local", (hinge_qpos / self._np.pi).tolist())
        self._set_obs(obs, "joint_velocities_local", (hinge_qvel / 20.0).tolist())
        self._set_obs(obs, "previous_action", self._previous_action)
        contacts = self._foot_contacts()
        self._set_obs(obs, "foot_contact_states", [float(contacts[0]), float(contacts[1])])
        nx, ny, nz = self._terrain_state.normal
        self._set_obs(obs, "foot_contact_normals_local", [nx, ny, nz, nx, ny, nz])
        self._set_obs(obs, "desired_velocity_local", [v / 10.0 for v in self._current_command.desired_velocity])
        self._set_obs(obs, "desired_facing_local_xz", list(self._current_command.desired_facing_xz))
        self._set_obs(obs, "desired_speed_tier", [self._current_command.speed_tier])
        self._set_obs(obs, "desired_stance_one_hot", self._stance_one_hot(self._current_command.stance))
        self._set_obs(obs, "command_flags", list(self._current_command.command_flags))
        phase = (self.step_count / max(1, self.config.max_episode_steps)) * 2.0 * self._np.pi
        self._set_obs(obs, "motion_phase_hint", [float(self._np.sin(phase)), float(self._np.cos(phase))])
        self._set_obs(obs, "terrain_height_samples_local", [h / 2.0 for h in self._terrain_state.height_samples])
        self._set_obs(obs, "terrain_normal_local", list(self._terrain_state.normal))
        self._set_obs(obs, "terrain_slope", [min(1.0, self._terrain_state.slope / (self._np.pi * 0.5))])
        self._set_obs(obs, "terrain_friction", [min(1.0, max(0.0, self._terrain_state.friction / 2.0))])
        self._set_obs(obs, "terrain_material_tags", list(self._terrain_state.material_tags))
        self._set_obs(obs, "upcoming_step_ledge_hints", list(self._terrain_state.upcoming_step_ledge_hints))
        self._set_obs(obs, "recent_external_impulse_local", [x / 80.0 for x in self._recent_impulse])
        impulse_mag = min(1.0, sum(x * x for x in self._recent_impulse) ** 0.5 / 80.0)
        self._set_obs(obs, "recent_external_impulse_magnitude", [impulse_mag])
        self._set_obs(obs, "time_since_impulse", [min(1.0, self._time_since_impulse / 5.0)])
        self._set_obs(obs, "hit_reaction_severity", [impulse_mag])
        self._set_obs(obs, "ragdoll_state_one_hot", [0.0, 1.0, 0.0] if self._current_command.stance == "recover" else [1.0, 0.0, 0.0])
        self._set_obs(obs, "armor_bulk", [0.15 if self._current_command.stage >= 3 else 0.0])
        self._set_obs(obs, "fatigue_stamina", [1.0])
        self._set_obs(obs, "schema_marker", [0.2601])
        return obs

    def _episode_stage(self) -> int:
        if self.config.fixed_curriculum_stage is not None:
            return max(0, min(9, int(self.config.fixed_curriculum_stage)))
        max_stage = max(0, min(9, int(self._runtime_curriculum_stage)))
        if max_stage <= 0:
            return 0
        return self.episode_index % (max_stage + 1)

    def _make_command(self, *, stage: int) -> MotionCommand:
        stage_names = {
            0: "static_standing_balance",
            1: "variable_speed_forward_locomotion",
            2: "strafe_backpedal_turn",
            3: "terrain_friction_variation",
            4: "crouch_locomotion",
            5: "jump_takeoff_landing",
            6: "dive_and_roll",
            7: "mild_external_impulse",
            8: "fall_recovery",
            9: "knockdown_getup",
        }
        if stage <= 0:
            return MotionCommand(stage, stage_names[0], (0.0, 0.0, 0.0), (1.0, 0.0), 0.0, "stand", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0))

        if stage == 1:
            speed_choices = [0.35, 0.75, 1.25, 1.8, 2.5, 3.3, 4.1]
            if self.config.commanded_speed_mps is not None and self.config.commanded_speed_mps > 0.0:
                speed_choices.append(float(self.config.commanded_speed_mps))
            speed = self._rng.choice(speed_choices)
            return MotionCommand(stage, stage_names[stage], (speed, 0.0, 0.0), (1.0, 0.0), min(1.0, speed / 4.2), "stand", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

        if stage == 2:
            patterns = [
                ((1.4, 0.25, 0.0), (0.96, 0.28), 0.55, (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
            ]
            if self.config.allow_strafe:
                patterns.extend([
                    ((0.8, 0.65, 0.0), (0.80, 0.60), 0.35, (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
                    ((0.8, -0.65, 0.0), (0.80, -0.60), 0.35, (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
                ])
            if self.config.allow_backpedal:
                patterns.append(((-0.65, 0.0, 0.0), (-1.0, 0.0), 0.25, (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)))
            velocity, facing, tier, flags = self._rng.choice(patterns)
            return MotionCommand(stage, stage_names[stage], velocity, self._normalize_xz(facing), tier, "stand", flags)

        if stage == 4:
            amount = max(0.0, min(1.0, float(self.config.crouch_amount)))
            speed_scale = 0.45 + 0.55 * amount
            speed = self._rng.choice([0.15, 0.35, 0.65, 0.95, 1.2]) * speed_scale
            lateral = self._rng.choice([-0.35, 0.0, 0.35]) * speed_scale if self.config.allow_strafe else 0.0
            return MotionCommand(stage, stage_names[stage], (speed, lateral, 0.0), self._normalize_xz((1.0, lateral * 0.4)), min(1.0, speed / 2.0), "crouch", (0.0, 0.0, 0.0, 0.0, 1.0 if lateral else 0.0, 0.0))

        if stage == 5:
            speed = self._rng.choice([0.45, 0.9, 1.35, 1.8])
            return MotionCommand(stage, stage_names[stage], (speed, 0.0, 0.0), (1.0, 0.0), min(1.0, speed / 4.2), "airborne", (1.0, 0.0, 0.0, 0.0, 0.0, 0.0))

        if stage == 6:
            speed = self._rng.choice([1.2, 1.8, 2.4])
            lateral = self._rng.choice([-0.25, 0.0, 0.25])
            return MotionCommand(stage, stage_names[stage], (speed, lateral, 0.0), self._normalize_xz((1.0, lateral * 0.25)), min(1.0, speed / 4.2), "airborne", (0.0, 1.0, 0.0, 0.0, 1.0 if lateral else 0.0, 0.0))

        if stage in (8, 9):
            return MotionCommand(stage, stage_names[stage], (0.0, 0.0, 0.0), (1.0, 0.0), 0.0, "recover", (0.0, 0.0, 1.0, 0.0, 0.0, 0.0), impulse_magnitude=40.0 if stage == 8 else 65.0)

        # Stages 3 and 7 use locomotion conditioning with extra terrain or
        # disturbance context in this first real training pass.
        speed = self._rng.choice([0.55, 1.1, 1.8, 2.6])
        lateral = self._rng.choice([-0.4, 0.0, 0.4]) if stage >= 3 and self.config.allow_strafe else 0.0
        impulse = self._rng.uniform(12.0, 32.0) if stage >= 7 else 0.0
        return MotionCommand(stage, stage_names.get(stage, "locomotion"), (speed, lateral, 0.0), self._normalize_xz((1.0, lateral * 0.35)), min(1.0, speed / 4.2), "stand", (0.0, 0.0, 0.0, 0.0, 1.0 if lateral else 0.0, 0.0), impulse_magnitude=impulse)

    def _make_impulse_sample(self, stage: int) -> ImpulseSample:
        magnitude = float(self.config.impulse_magnitude or self._current_command.impulse_magnitude)
        if magnitude > 0.0:
            return ImpulseSample(vector=(magnitude, 0.0, 0.0), scheduled_step=max(12, self.config.max_episode_steps // 4))
        if stage >= 8:
            return self._domain_randomizer.sample_impulse(max_magnitude=36.0, latest_step=max(20, self.config.max_episode_steps // 2))
        if stage >= 7:
            return self._domain_randomizer.sample_impulse(max_magnitude=18.0, latest_step=max(20, self.config.max_episode_steps // 2))
        return ImpulseSample(vector=(0.0, 0.0, 0.0), scheduled_step=-1)

    def _make_terrain_state(self, *, stage: int) -> TerrainState:
        if stage < 3:
            friction = self.config.terrain_friction
            heights = (0.0,) * 9
            normal = (0.0, 1.0, 0.0)
            return TerrainState(heights, normal, 0.0, friction, (0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), profile="flat")

        terrain = self.config.terrain or TerrainTrainingConfig()
        sample = self._domain_randomizer.sample_terrain(stage_index=stage)
        stage_scale = 0.65 + 0.10 * max(0, stage - 3)
        patch = self._terrain_generator.outdoor_patch(
            sample,
            profile=terrain.profile,
            slope_scale=max(0.0, terrain.slope) * stage_scale,
            roughness_scale=max(0.0, terrain.roughness) * stage_scale,
            obstacle_density=max(0.0, min(1.0, terrain.obstacle_density)) * (0.6 + 0.05 * stage),
            compliance=max(0.0, terrain.compliance),
        )
        heights_list = patch.local_height_samples_3x3()
        normal = patch.normal
        material_index = max(0, min(4, int(patch.material_id)))
        material_tags = tuple(1.0 if i == material_index else 0.0 for i in range(5))
        friction = patch.friction
        ledge_hints = (
            max(0.0, max(heights_list) - heights_list[4]),
            max(0.0, heights_list[4] - min(heights_list)),
            self._rng.uniform(0.25, 1.2),
            1.0 if stage >= 3 else 0.0,
        )
        roughness = max(heights_list) - min(heights_list) if heights_list else 0.0
        return TerrainState(
            tuple(heights_list),
            normal,
            patch.slope_radians,
            friction,
            material_tags,
            ledge_hints,
            profile=terrain.profile,
            roughness=float(roughness),
            obstacle_density=float(terrain.obstacle_density),
        )

    def _configure_terrain_geoms(self) -> None:
        if self._model is None or self._mujoco is None or self._np is None:
            return
        for index, height in enumerate(self._terrain_state.height_samples):
            geom_name = f"terrain_patch_{index:02d}"
            geom_id = self._mujoco.mj_name2id(self._model, self._mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            if geom_id < 0:
                continue
            x = (-0.6, 0.0, 0.6)[index % 3]
            y = (-0.6, 0.0, 0.6)[index // 3]
            half_height = 0.045
            self._model.geom_pos[geom_id] = self._np.asarray([x, y, float(height) - half_height - 0.01], dtype=float)
            self._model.geom_friction[geom_id][0] = self._terrain_state.friction

    def _target_stance_height(self, stance: str) -> float:
        if stance == "crouch":
            amount = max(0.0, min(1.0, float(self.config.crouch_amount)))
            return 0.94 - 0.24 * amount
        if stance == "recover":
            return 0.86
        return 0.94

    def _apply_initial_task_pose(self) -> None:
        if self._data is None or self._np is None:
            return
        if self._current_command.stance == "crouch":
            amount = max(0.0, min(1.0, float(self.config.crouch_amount)))
            self._data.qpos[2] = max(self._target_stance_height("crouch") - 0.02, float(self._data.qpos[2]) - 0.18 * amount)
            for control in self._action_controls:
                if control.source_joint in {"l_lower_leg", "r_lower_leg"} and control.action_index < self.config.action_dim:
                    joint_id = self._mujoco.mj_name2id(self._model, self._mujoco.mjtObj.mjOBJ_JOINT, control.mujoco_joint)
                    if joint_id >= 0:
                        qpos_addr = int(self._model.jnt_qposadr[joint_id])
                        self._data.qpos[qpos_addr] = min(control.ctrlrange[1], 0.55 * amount)
        elif self._current_command.stance == "recover":
            self._data.qpos[2] = 0.34
            # Freejoint quaternion order is w, x, y, z. Start recovery from a
            # deterministic side/prone posture so the policy observes get-up.
            self._data.qpos[3:7] = self._np.asarray([0.70710678, 0.70710678, 0.0, 0.0], dtype=float)
            self._recent_impulse = [self._current_command.impulse_magnitude, 0.0, 0.0]
            self._time_since_impulse = 0.0
        elif self._current_command.stance == "airborne":
            self._data.qpos[2] = max(1.02, float(self._data.qpos[2]) + 0.10)
            if self._data.qvel.size >= 3:
                self._data.qvel[0] = self._current_command.desired_velocity[0]
                self._data.qvel[1] = self._current_command.desired_velocity[1]
                self._data.qvel[2] = 1.15 if self._current_command.command_flags[0] > 0.5 else 0.35
            if self._current_command.command_flags[1] > 0.5:
                self._data.qpos[2] = 0.58
                self._data.qpos[3:7] = self._np.asarray([0.92387953, 0.38268343, 0.0, 0.0], dtype=float)

    def _align_support_to_terrain(self) -> None:
        if self._data is None or self._model is None or self._mujoco is None or self._np is None:
            return
        if self._current_command.stance in {"airborne", "recover"}:
            return
        support_names = (
            "left_heel_contact",
            "left_midfoot_contact",
            "left_forefoot_contact",
            "left_toe_tip_contact",
            "right_heel_contact",
            "right_midfoot_contact",
            "right_forefoot_contact",
            "right_toe_tip_contact",
        )
        min_bottom: float | None = None
        for name in support_names:
            geom_id = self._mujoco.mj_name2id(self._model, self._mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0:
                continue
            geom_type = int(self._model.geom_type[geom_id])
            size = self._np.asarray(self._model.geom_size[geom_id], dtype=float).ravel()
            radius_or_half_height = float(size[0] if geom_type == self._mujoco.mjtGeom.mjGEOM_SPHERE else size[2])
            bottom = float(self._data.geom_xpos[geom_id][2] - radius_or_half_height)
            min_bottom = bottom if min_bottom is None else min(min_bottom, bottom)
        if min_bottom is None:
            return
        target_floor = max(0.0, float(self._terrain_state.height_samples[4] if self._terrain_state.height_samples else 0.0)) - 0.003
        correction = target_floor - min_bottom
        if abs(correction) < 1.0e-5:
            return
        self._data.qpos[2] += correction

    def _facing_reward(self) -> float:
        if self._data is None or self._np is None:
            return 0.0
        xmat = self._np.asarray(self._data.body("pelvis").xmat, dtype=float).reshape(3, 3)
        forward = self._normalize_xz((float(xmat[0, 0]), float(xmat[1, 0])))
        desired = self._current_command.desired_facing_xz
        return max(0.0, min(1.0, (forward[0] * desired[0] + forward[1] * desired[1] + 1.0) * 0.5))

    def _stance_one_hot(self, stance: str) -> list[float]:
        if stance == "crouch":
            return [0.0, 1.0, 0.0, 0.0]
        if stance == "airborne":
            return [0.0, 0.0, 1.0, 0.0]
        if stance == "recover":
            return [0.0, 0.0, 0.0, 1.0]
        return [1.0, 0.0, 0.0, 0.0]

    def _normalize_xz(self, vector: tuple[float, float]) -> tuple[float, float]:
        length = math.sqrt(vector[0] * vector[0] + vector[1] * vector[1])
        if length <= 1.0e-6:
            return (1.0, 0.0)
        return (float(vector[0] / length), float(vector[1] / length))

    def _normalize3(self, vector: tuple[float, float, float]) -> tuple[float, float, float]:
        length = math.sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
        if length <= 1.0e-6:
            return (0.0, 1.0, 0.0)
        return (float(vector[0] / length), float(vector[1] / length), float(vector[2] / length))

    def _command_info(self) -> dict[str, Any]:
        return {
            "stage": self._current_command.stage,
            "stage_name": self._current_command.stage_name,
            "desired_velocity": [float(v) for v in self._current_command.desired_velocity],
            "desired_facing_xz": [float(v) for v in self._current_command.desired_facing_xz],
            "speed_tier": float(self._current_command.speed_tier),
            "stance": self._current_command.stance,
            "command_flags": [float(v) for v in self._current_command.command_flags],
            "turn_rad_s": float(self._current_command.turn_rad_s),
        }

    def _terrain_info(self) -> dict[str, Any]:
        return {
            "height_samples": [float(v) for v in self._terrain_state.height_samples],
            "normal": [float(v) for v in self._terrain_state.normal],
            "slope": float(self._terrain_state.slope),
            "friction": float(self._terrain_state.friction),
            "material_tags": [float(v) for v in self._terrain_state.material_tags],
            "upcoming_step_ledge_hints": [float(v) for v in self._terrain_state.upcoming_step_ledge_hints],
            "profile": self._terrain_state.profile,
            "roughness": float(self._terrain_state.roughness),
            "obstacle_density": float(self._terrain_state.obstacle_density),
        }

    def _is_recovery_task(self) -> bool:
        return self._current_command.stance == "recover" or self._current_command.command_flags[2] > 0.5

    def inject_impulse(self, vector: list[float] | tuple[float, ...] | None = None, magnitude: float | None = None) -> dict[str, Any]:
        raw = [0.0, 0.0, 0.0]
        if vector is not None:
            for index, value in enumerate(list(vector)[:3]):
                raw[index] = float(value)
        length = math.sqrt(sum(value * value for value in raw))
        target_magnitude = float(magnitude) if magnitude is not None else length
        if target_magnitude <= 0.0:
            target_magnitude = float(self.config.impulse_magnitude or 12.0)
        if length <= 1.0e-6:
            raw = [target_magnitude, 0.0, 0.0]
        else:
            raw = [value * target_magnitude / length for value in raw]
        self._scheduled_impulse = ImpulseSample(
            vector=(float(raw[0]), float(raw[1]), float(raw[2])),
            scheduled_step=self.step_count + 1,
        )
        self._recent_impulse = [float(raw[0]), float(raw[1]), float(raw[2])]
        self._time_since_impulse = 0.0
        return {
            "scheduled_step": int(self._scheduled_impulse.scheduled_step),
            "vector": [float(x) for x in self._scheduled_impulse.vector],
            "magnitude": float(self._scheduled_impulse.magnitude),
        }

    def set_reward_weights(self, weights: dict[str, float]) -> dict[str, float]:
        aliases = {
            "commanded_velocity_tracking": "velocity_tracking",
            "desired_facing_tracking": "facing_tracking",
            "upright_balance": "uprightness",
            "balance_stillness": "balance_stillness",
            "successful_foot_contacts": "foot_contacts",
            "landing_without_falling": "landing_without_falling",
            "recovering_after_impulse": "recovery",
            "getting_up_from_knockdown": "recovery",
            "survival": "survival",
            "early_fall_penalty": "early_fall_penalty",
            "foot_sliding": "foot_sliding",
            "excessive_energy": "effort_penalty",
            "falling_penalty": "fall_penalty",
            "velocityTracking": "velocity_tracking",
            "uprightBalance": "uprightness",
            "footSlipPenalty": "foot_sliding",
            "energyPenalty": "effort_penalty",
        }
        for key, value in dict(weights or {}).items():
            mapped = aliases.get(str(key), str(key))
            if mapped not in DEFAULT_REWARD_WEIGHTS:
                continue
            numeric = float(value)
            if mapped in {"foot_sliding", "effort_penalty", "fall_penalty", "early_fall_penalty"}:
                numeric = -abs(numeric)
            self._reward_weights[mapped] = numeric
        return dict(self._reward_weights)

    def _policy_action_to_pd_targets(self, action: list[float]) -> Any:
        if not self._action_controls:
            bridge = getattr(self, "_canonical_biped_bridge", None) or self.config.canonical_biped_bridge or load_canonical_biped_bridge()
            self._action_controls = MuJoCoModelBuilder().build_policy_controls(bridge, detail=self.config.model_detail)
        values = [
            float(action[control.action_index]) * self._action_scale_for_control(control)
            for control in self._action_controls
        ]
        return self._np.asarray(values, dtype=float)

    def _action_scale_for_control(self, control: MuJoCoActionControl) -> float:
        base = float(self.config.action_scale)
        joint = control.policy_joint
        if "upper_leg" in joint:
            return base * 1.55
        if "lower_leg" in joint:
            return base * 1.45
        if "foot" in joint:
            return base * 1.55
        if "toe" in joint:
            return base * 1.10
        if joint == "pelvis" or joint.startswith("spine"):
            return base * 0.95
        if joint in {"neck", "head"}:
            return base * 0.35
        if "arm" in joint or "hand" in joint or "clavicle" in joint or "scapula" in joint:
            return base * 0.45
        return base

    def _set_obs(self, obs: list[float], field_name: str, values: list[float]) -> None:
        start, end = self._obs_ranges[field_name]
        width = end - start
        clipped = values[:width]
        obs[start:start + len(clipped)] = [float(value) for value in clipped]

    def _uprightness(self) -> float:
        if self._data is None or self._np is None:
            return 0.0
        xmat = self._np.asarray(self._data.body("pelvis").xmat, dtype=float).reshape(3, 3)
        return float(max(0.0, min(1.0, xmat[2, 2])))

    def _foot_contacts(self) -> list[bool]:
        if self._data is None or self._model is None or self._mujoco is None:
            return [False, False]
        left = False
        right = False
        for i in range(int(self._data.ncon)):
            contact = self._data.contact[i]
            names = [
                self._mujoco.mj_id2name(self._model, self._mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or "",
                self._mujoco.mj_id2name(self._model, self._mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or "",
            ]
            joined = " ".join(names)
            left = left or any(token in joined for token in ("left_foot", "left_heel", "left_midfoot", "left_forefoot", "left_toe"))
            right = right or any(token in joined for token in ("right_foot", "right_heel", "right_midfoot", "right_forefoot", "right_toe"))
        return [left, right]

    def _maybe_apply_impulse(self) -> None:
        if (
            self._scheduled_impulse.magnitude <= 0.0
            or self.step_count != self._scheduled_impulse.scheduled_step
            or self._data is None
        ):
            return
        impulse_x, impulse_y, impulse_z = self._scheduled_impulse.vector
        self._data.qvel[0] += impulse_x / 80.0
        if self._data.qvel.size > 1:
            self._data.qvel[1] += impulse_z / 80.0
        self._recent_impulse = [float(impulse_x), float(impulse_y), float(impulse_z)]
        self._time_since_impulse = 0.0

    def _apply_balance_assist(self) -> None:
        if self._data is None or self._model is None or self._mujoco is None or self._np is None:
            return
        self._data.xfrc_applied[:] = 0.0
        strength = max(0.0, float(self.config.balance_assist))
        if strength <= 0.0 or self._current_command.stance in {"airborne", "recover"}:
            return
        pelvis_id = self._mujoco.mj_name2id(self._model, self._mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        if pelvis_id < 0 or self._data.qvel.size < 6:
            return
        support = self._support_center_xy()
        com_index = 1 if self._data.subtree_com.shape[0] > 1 else 0
        com = self._np.asarray(self._data.subtree_com[com_index], dtype=float).ravel()
        offset_x = float(com[0] - support[0])
        offset_y = float(com[1] - support[1])
        vx = float(self._data.qvel[0])
        vy = float(self._data.qvel[1])
        vz = float(self._data.qvel[2])
        force_limit = 140.0 * strength
        force_x = float(self._np.clip((-210.0 * offset_x - 38.0 * vx) * strength, -force_limit, force_limit))
        force_y = float(self._np.clip((-210.0 * offset_y - 38.0 * vy) * strength, -force_limit, force_limit))
        target_height = self._target_stance_height(self._current_command.stance)
        height_error = max(0.0, target_height - float(self._data.qpos[2]))
        vertical_limit_up = 920.0 * strength
        force_z = float(self._np.clip((1050.0 * height_error - 105.0 * vz) * strength, 0.0, vertical_limit_up))

        pelvis_xmat = self._np.asarray(self._data.body("pelvis").xmat, dtype=float).reshape(3, 3)
        up = pelvis_xmat[:, 2]
        torque_limit = 90.0 * strength
        torque_x = float(self._np.clip((58.0 * float(up[1]) - 7.0 * float(self._data.qvel[3])) * strength, -torque_limit, torque_limit))
        torque_y = float(self._np.clip((-58.0 * float(up[0]) - 7.0 * float(self._data.qvel[4])) * strength, -torque_limit, torque_limit))
        torque_z = float(self._np.clip((-3.0 * float(self._data.qvel[5])) * strength, -torque_limit, torque_limit))

        self._data.xfrc_applied[pelvis_id, 0:3] = self._np.asarray([force_x, force_y, force_z], dtype=float)
        self._data.xfrc_applied[pelvis_id, 3:6] = self._np.asarray([torque_x, torque_y, torque_z], dtype=float)

    def _apply_grounded_balance_projection(self) -> None:
        if self._data is None or self._np is None:
            return
        strength = max(0.0, min(1.0, float(self.config.balance_assist)))
        if strength <= 0.0 or self._current_command.stance in {"airborne", "recover"}:
            return
        if self._data.qpos.size < 7 or self._data.qvel.size < 6:
            return
        contacts = self._foot_contacts()
        if not any(contacts):
            return
        tilt_alpha = 0.18 * strength
        velocity_damping = max(0.0, 1.0 - 0.18 * strength)
        angular_damping = max(0.0, 1.0 - 0.26 * strength)
        q = self._np.asarray(self._data.qpos[3:7], dtype=float).copy()
        q[1] *= 1.0 - tilt_alpha
        q[2] *= 1.0 - tilt_alpha
        norm = float(self._np.linalg.norm(q))
        if norm > 1.0e-8:
            self._data.qpos[3:7] = q / norm
        self._data.qvel[0] *= velocity_damping
        self._data.qvel[1] *= velocity_damping
        self._data.qvel[3] *= angular_damping
        self._data.qvel[4] *= angular_damping

    def _support_center_xy(self) -> tuple[float, float]:
        if self._data is None or self._model is None or self._mujoco is None or self._np is None:
            return (0.0, 0.0)
        points: list[tuple[float, float]] = []
        for i in range(int(self._data.ncon)):
            contact = self._data.contact[i]
            names = (
                self._mujoco.mj_id2name(self._model, self._mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or "",
                self._mujoco.mj_id2name(self._model, self._mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or "",
            )
            joined = " ".join(names)
            if not any(token in joined for token in ("heel_contact", "midfoot_contact", "forefoot_contact", "toe_tip_contact")):
                continue
            pos = self._np.asarray(contact.pos, dtype=float).ravel()
            points.append((float(pos[0]), float(pos[1])))
        if not points:
            return (float(self._data.qpos[0]), float(self._data.qpos[1]))
        return (
            float(sum(point[0] for point in points) / len(points)),
            float(sum(point[1] for point in points) / len(points)),
        )


class VectorizedBipedMuJoCoEnv:
    """Small vector wrapper around independent MuJoCo biped env instances.

    The accepted Movement v2 physics path remains MuJoCo-backed. This wrapper
    lets PPO batch policy inference and updates across multiple real env
    instances without pretending that the physics itself is a GPU backend.
    """

    is_vectorized = True

    def __init__(
        self,
        config: BipedEnvConfig,
        *,
        env_count: int,
        step_workers: int = 1,
    ) -> None:
        self.config = config
        self.env_count = max(1, int(env_count))
        self.step_workers = max(1, min(int(step_workers), self.env_count))
        self.envs = [
            BipedMuJoCoEnv(replace(config, random_seed=int(config.random_seed) + index * 1009))
            for index in range(self.env_count)
        ]
        self._executor: ThreadPoolExecutor | None = None
        if self.step_workers > 1:
            self._executor = ThreadPoolExecutor(
                max_workers=self.step_workers,
                thread_name_prefix="evo-motion-rollout",
            )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup.
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> list[list[float]]:
        return [env.reset() for env in self.envs]

    def set_curriculum_stage_cap(self, stage: int) -> None:
        for env in self.envs:
            env.set_curriculum_stage_cap(stage)

    def step(
        self,
        actions: list[list[float]],
    ) -> tuple[list[list[float]], list[float], list[bool], list[dict[str, Any]]]:
        if len(actions) != self.env_count:
            raise ValueError(f"expected {self.env_count} action rows, got {len(actions)}")
        if self._executor is not None:
            results = list(self._executor.map(lambda item: item[0].step(item[1]), zip(self.envs, actions)))
        else:
            results = [env.step(action) for env, action in zip(self.envs, actions)]
        observations: list[list[float]] = []
        rewards: list[float] = []
        dones: list[bool] = []
        infos: list[dict[str, Any]] = []
        for env, result in zip(self.envs, results):
            observation, reward, done, info = result
            info = dict(info)
            if done:
                observation = env.reset()
                info["autoreset"] = True
            observations.append(observation)
            rewards.append(float(reward))
            dones.append(bool(done))
            infos.append(info)
        return observations, rewards, dones, infos

    def model_summary(self) -> dict[str, Any]:
        first = self.envs[0].model_summary() if self.envs else {"available": False}
        return {
            **first,
            "vectorized": True,
            "env_count": self.env_count,
            "step_workers": self.step_workers,
        }

    def episode_context(self) -> dict[str, Any]:
        context = self.envs[0].episode_context() if self.envs else {}
        return {
            **context,
            "vectorized": True,
            "env_count": self.env_count,
            "step_workers": self.step_workers,
        }

    def visualizer_frame(self, *, reward: float = 0.0, info: dict[str, Any] | None = None) -> dict[str, Any]:
        frame = self.envs[0].visualizer_frame(reward=reward, info=info)
        frame["vectorized_env_count"] = int(self.env_count)
        frame["vectorized_step_workers"] = int(self.step_workers)
        return frame


def run_minimal_mujoco_smoke(*, require_mujoco: bool = False) -> dict[str, Any]:
    try:
        env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=True))
    except Exception as exc:
        if require_mujoco:
            raise
        return {"available": False, "skipped": True, "reason": str(exc)}

    obs = env.reset()
    action = [0.0] * env.config.action_dim
    next_obs, reward, terminated, info = env.step(action)
    return {
        "available": True,
        "skipped": False,
        "observation_dim": len(obs),
        "next_observation_dim": len(next_obs),
        "reward": reward,
        "terminated": terminated,
        "model": env.model_summary(),
        "step_info": info,
    }
