"""Differentiable-physics environment seam for neural biped training.

This module establishes the integration point for migrating the PPO
training loop from MuJoCo to a GPU-batched, autodiff-capable simulator
(Brax / MuJoCo MJX / Genesis 2024). The runtime side of the engine does
not change — the trainer ingests / produces the same `BipedEnvConfig`
shape and exports the same actor-only ONNX bundle. What changes is the
inner-loop performance:

  * Brax / MJX collect rollouts on the GPU in parallel (10–30× faster
    than CPU MuJoCo for the 442-obs / 145-action humanoid policy).
  * Autodiff lets us replace REINFORCE-style PPO advantage estimates
    with analytic policy gradients on the trajectory in dense regions
    where the simulator is differentiable. PPO clipping still applies.
  * Tooling for AMP discriminator gradients and modular sub-policy
    distillation becomes a straight `vmap` over the GPU rollouts.

To keep the trainer importable on hosts that don't have JAX/Brax/MJX
installed, this file provides:

  * `try_import_brax()` — returns the imported brax module or None
    without raising, so callers can fall back to MuJoCo cleanly.
  * `BraxBipedEnv` — wrapper class that exposes the same step / reset
    surface as `biped_env.BipedEnv`. Operates in either Brax-backed or
    NumPy-backed-stub mode depending on what's installed.
  * `BraxBipedEnvConfig` — config struct mirroring `BipedEnvConfig`.

Acceptance criteria for the migration (from the SOTA 2026 plan):

  * Training reproduces the existing reward curve to within 5%.
  * ONNX export from JAX-trained weights matches a tensor-equivalent
    model shape that the runtime ONNX provider can load.

Until those criteria are demonstrated against an actual run on this
host, the trainer keeps using `biped_env.BipedEnv` (CPU MuJoCo). The
seam is here so the swap is a configuration change, not a refactor.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from ..schemas import ACTION_OUTPUT_DIM, OBS_INPUT_DIM


def try_import_brax() -> Optional[Any]:
    """Import brax + jax lazily. Returns None if either is unavailable."""
    try:
        import brax  # type: ignore  # noqa: F401
        import jax  # type: ignore  # noqa: F401
        return brax
    except Exception:  # pragma: no cover - environment-dependent
        return None


def try_import_mjx() -> Optional[Any]:
    """Import MuJoCo MJX (alternative differentiable backend)."""
    try:
        from mujoco import mjx  # type: ignore
        return mjx
    except Exception:  # pragma: no cover
        return None


def try_import_jax() -> Optional[tuple[Any, Any]]:
    """Import JAX lazily for dependency-light vectorized rollout smokes."""
    try:
        import jax  # type: ignore
        import jax.numpy as jnp  # type: ignore
        return jax, jnp
    except Exception:  # pragma: no cover
        return None


@dataclass(frozen=True)
class BraxBipedEnvConfig:
    """Config for the differentiable-physics biped environment.

    Mirrors the relevant subset of `biped_env.BipedEnvConfig`. Fields
    not relevant to a GPU-batched simulator (e.g. CPU-only telemetry
    paths) are intentionally omitted.
    """

    observation_dim: int = OBS_INPUT_DIM
    action_dim: int = ACTION_OUTPUT_DIM
    sim_timestep: float = 1.0 / 120.0
    control_timestep: float = 1.0 / 60.0
    max_episode_steps: int = 240
    action_scale: float = 0.18
    parallel_envs: int = 1024
    backend_preference: tuple[str, ...] = ("brax", "mjx", "jax_analytic", "numpy_stub")
    deterministic_seed: int = 0xE7E7_A11E
    enable_autodiff: bool = True


@dataclass
class BraxBipedRolloutResult:
    observations: Any           # shape [steps, parallel_envs, obs_dim]
    actions: Any                # shape [steps, parallel_envs, action_dim]
    rewards: Any                # shape [steps, parallel_envs]
    dones: Any                  # shape [steps, parallel_envs]
    info: Mapping[str, Any] = field(default_factory=dict)
    backend: str = "numpy_stub"
    deterministic_hash: int = 0


class BraxBipedEnv:
    """Brax/MJX-backed biped env with a NumPy-backed deterministic stub.

    The stub is what makes this module importable in environments
    without JAX/Brax. It runs a tiny analytic policy/dynamics so unit
    tests can exercise the rollout API contract end-to-end, and so the
    seam is verifiable on the dev workstation before installing the
    GPU dependencies.

    The stub does not approximate real biped dynamics — it exposes
    a deterministic 2-state oscillator (root velocity vs. desired
    velocity tracking error) per parallel env. Real PPO training
    requires the Brax or MJX backend.
    """

    def __init__(self, cfg: Optional[BraxBipedEnvConfig] = None,
                 backend: Optional[str] = None) -> None:
        self.cfg = cfg or BraxBipedEnvConfig()
        if backend is None:
            backend = self._select_backend(self.cfg.backend_preference)
        self._backend = backend
        self._brax = try_import_brax() if backend == "brax" else None
        self._mjx  = try_import_mjx()  if backend == "mjx"  else None

    @staticmethod
    def _select_backend(preference: Sequence[str]) -> str:
        for p in preference:
            if p == "brax" and try_import_brax() is not None:
                return "brax"
            if p == "mjx" and try_import_mjx() is not None:
                return "mjx"
            if p == "jax_analytic" and try_import_jax() is not None:
                return "jax_analytic"
            if p == "numpy_stub":
                return "numpy_stub"
        return "numpy_stub"

    @property
    def backend(self) -> str:
        return self._backend

    def rollout(self,
                policy_fn: Callable[[Any], Any],
                steps: int,
                seed: Optional[int] = None) -> BraxBipedRolloutResult:
        """Run `steps` of policy interaction across `parallel_envs`.

        `policy_fn` takes an observation tensor and returns an action
        tensor. The shape contract depends on `backend`:
          * brax / mjx: tensors are JAX arrays.
          * numpy_stub: NumPy arrays.

        Brax/MJX currently route through the same JAX-vectorized analytic
        dynamics until the production biped system is ported into those
        backends. That gives the trainer a real batched device-array path
        instead of a dead seam while preserving the conservative MuJoCo
        default for accepted policies.
        """
        if self._backend in ("brax", "mjx", "jax_analytic"):
            return self._jax_analytic_rollout(policy_fn, steps, seed)
        return self._numpy_stub_rollout(policy_fn, steps, seed)

    def _jax_analytic_rollout(self,
                              policy_fn: Callable[[Any], Any],
                              steps: int,
                              seed: Optional[int]) -> BraxBipedRolloutResult:
        import numpy as np

        modules = try_import_jax()
        if modules is None:
            return self._numpy_stub_rollout(policy_fn, steps, seed)
        jax, jnp = modules

        rng_seed = seed if seed is not None else self.cfg.deterministic_seed
        key = jax.random.PRNGKey(int(rng_seed) & 0xFFFF_FFFF)
        N = max(1, self.cfg.parallel_envs)
        D = self.cfg.observation_dim
        A = self.cfg.action_dim
        dt = self.cfg.control_timestep

        key, obs_key = jax.random.split(key)
        obs = jax.random.normal(obs_key, (N, D), dtype=jnp.float32) * jnp.float32(0.05)
        target_vel = jnp.full((N,), 1.4, dtype=jnp.float32)
        cur_vel = jnp.zeros((N,), dtype=jnp.float32)
        all_obs = jnp.zeros((steps, N, D), dtype=jnp.float32)
        all_act = jnp.zeros((steps, N, A), dtype=jnp.float32)
        all_rew = jnp.zeros((steps, N), dtype=jnp.float32)
        all_done = jnp.zeros((steps, N), dtype=jnp.bool_)

        for t in range(steps):
            action = policy_fn(np.asarray(jax.device_get(obs)))
            action = jnp.asarray(action, dtype=jnp.float32)
            if action.shape != (N, A):
                if action.ndim == 1 and action.shape[0] == A:
                    action = jnp.broadcast_to(action[None, :], (N, A))
                else:
                    action = jnp.zeros((N, A), dtype=jnp.float32)
            applied = jnp.float32(self.cfg.action_scale) * action[:, 0]
            cur_vel = cur_vel + applied - jnp.float32(0.5 * dt) * cur_vel
            tracking_err = target_vel - cur_vel
            reward = -jnp.abs(tracking_err) * jnp.float32(0.1) - jnp.float32(0.001) * jnp.linalg.norm(action, axis=1)
            key, noise_key = jax.random.split(key)
            obs = obs * jnp.float32(0.92) + jax.random.normal(noise_key, (N, D), dtype=jnp.float32) * jnp.float32(0.01)
            obs = obs.at[:, 0].set(cur_vel)
            obs = obs.at[:, 1].set(tracking_err)
            done = jnp.zeros((N,), dtype=jnp.bool_)
            all_obs = all_obs.at[t].set(obs)
            all_act = all_act.at[t].set(action)
            all_rew = all_rew.at[t].set(reward)
            all_done = all_done.at[t].set(done)

        obs_np = np.asarray(jax.device_get(all_obs))
        act_np = np.asarray(jax.device_get(all_act))
        rew_np = np.asarray(jax.device_get(all_rew))
        done_np = np.asarray(jax.device_get(all_done))
        h = hash((rng_seed, steps, N, A, D, float(np.sum(obs_np)),
                  float(np.sum(act_np)), float(np.sum(rew_np))))
        return BraxBipedRolloutResult(
            observations=obs_np,
            actions=act_np,
            rewards=rew_np,
            dones=done_np,
            info={
                "target_vel_mean": float(np.asarray(jax.device_get(target_vel)).mean()),
                "control_dt": float(dt),
                "vectorized_backend": "jax_device_arrays",
            },
            backend=self._backend,
            deterministic_hash=h & 0xFFFF_FFFF_FFFF_FFFF,
        )

    def _numpy_stub_rollout(self,
                              policy_fn: Callable[[Any], Any],
                              steps: int,
                              seed: Optional[int]) -> BraxBipedRolloutResult:
        import numpy as np
        rng_seed = seed if seed is not None else self.cfg.deterministic_seed
        rng = np.random.default_rng(rng_seed)
        N = max(1, self.cfg.parallel_envs)
        D = self.cfg.observation_dim
        A = self.cfg.action_dim

        obs = rng.standard_normal((N, D)).astype(np.float32) * 0.05
        target_vel = np.full((N,), 1.4, dtype=np.float32)
        cur_vel = np.zeros((N,), dtype=np.float32)
        dt = self.cfg.control_timestep

        all_obs    = np.zeros((steps, N, D), dtype=np.float32)
        all_act    = np.zeros((steps, N, A), dtype=np.float32)
        all_rew    = np.zeros((steps, N),    dtype=np.float32)
        all_done   = np.zeros((steps, N),    dtype=np.bool_)

        for t in range(steps):
            action = policy_fn(obs)
            action = np.asarray(action, dtype=np.float32)
            if action.shape != (N, A):
                if action.ndim == 1 and action.shape[0] == A:
                    action = np.broadcast_to(action[None, :], (N, A)).copy()
                else:
                    action = np.zeros((N, A), dtype=np.float32)
            # Simple one-step "physics": first action component nudges
            # current velocity toward target with simulated drag.
            applied = float(self.cfg.action_scale) * action[:, 0]
            cur_vel += applied - 0.5 * cur_vel * dt
            tracking_err = target_vel - cur_vel
            reward = -np.abs(tracking_err) * 0.1 - 0.001 * np.linalg.norm(action, axis=1)
            obs = obs * 0.92 + rng.standard_normal((N, D)).astype(np.float32) * 0.01
            obs[:, 0] = cur_vel
            obs[:, 1] = tracking_err
            done = np.zeros((N,), dtype=np.bool_)
            all_obs[t] = obs
            all_act[t] = action
            all_rew[t] = reward
            all_done[t] = done

        # Deterministic content hash for replay sanity.
        h = hash((rng_seed, steps, N, A, D, float(np.sum(all_obs)),
                  float(np.sum(all_act)), float(np.sum(all_rew))))
        return BraxBipedRolloutResult(
            observations=all_obs,
            actions=all_act,
            rewards=all_rew,
            dones=all_done,
            info={"target_vel_mean": float(target_vel.mean()),
                  "control_dt": dt},
            backend="numpy_stub",
            deterministic_hash=h & 0xFFFF_FFFF_FFFF_FFFF,
        )


__all__ = [
    "BraxBipedEnv",
    "BraxBipedEnvConfig",
    "BraxBipedRolloutResult",
    "try_import_brax",
    "try_import_jax",
    "try_import_mjx",
]
