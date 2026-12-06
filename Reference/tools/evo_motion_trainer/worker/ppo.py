from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from .config import TrainingConfig


@dataclass(frozen=True)
class PPOConfig:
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

    @classmethod
    def from_training_config(cls, config: TrainingConfig) -> "PPOConfig":
        return cls(
            rollout_steps=config.rollout_steps,
            minibatch_size=config.minibatch_size,
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            clip_epsilon=config.clip_epsilon,
            entropy_coef=config.entropy_coef,
            value_coef=config.value_coef,
            max_grad_norm=config.max_grad_norm,
        )


@dataclass(frozen=True)
class DeviceSelection:
    requested: str
    selected: str
    mps_available: bool
    cuda_available: bool
    reason: str


@dataclass
class RolloutBatch:
    observations: Any
    actions: Any
    log_probs: Any
    rewards: Any
    dones: Any
    values: Any
    advantages: Any
    returns: Any


def select_torch_device(torch_module: Any, preference: str = "mps_if_available_else_cpu") -> DeviceSelection:
    requested = preference
    preference = preference.lower()
    def current_mps_available() -> bool:
        return bool(
            hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available()
        )

    mps_available = current_mps_available()
    cuda_available = bool(torch_module.cuda.is_available())

    def mps_smoke_ok() -> bool:
        mps_built = bool(
            hasattr(torch_module.backends, "mps")
            and getattr(torch_module.backends.mps, "is_built", lambda: False)()
        )
        if not mps_built:
            return False
        for attempt in range(16):
            try:
                x = torch_module.ones((1,), device="mps")
                value = float((x + 1.0).cpu()[0])
                if hasattr(torch_module, "mps") and hasattr(torch_module.mps, "synchronize"):
                    torch_module.mps.synchronize()
                if value == 2.0:
                    return True
            except Exception:
                if attempt == 7:
                    return False
                time.sleep(0.1)
        return False

    if preference == "cpu":
        return DeviceSelection(requested, "cpu", mps_available, cuda_available, "cpu requested")
    if preference == "cuda":
        if cuda_available:
            return DeviceSelection(requested, "cuda", mps_available, cuda_available, "cuda available")
        return DeviceSelection(requested, "cpu", mps_available, cuda_available, "cuda unavailable; using cpu")
    if preference == "mps":
        if mps_smoke_ok():
            return DeviceSelection(requested, "mps", True, cuda_available, "mps available")
        return DeviceSelection(requested, "cpu", current_mps_available(), cuda_available, "mps unavailable or failed smoke gate; using cpu")
    if preference in {"auto", "mps_if_available_else_cpu"}:
        if mps_smoke_ok():
            return DeviceSelection(requested, "mps", True, cuda_available, "mps passed smoke gate")
        return DeviceSelection(requested, "cpu", current_mps_available(), cuda_available, "mps unavailable or failed smoke gate; using cpu")
    raise ValueError(f"unknown device preference: {requested}")


def compute_gae(
    rewards: Any,
    values: Any,
    dones: Any,
    last_value: Any,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[Any, Any]:
    advantages = rewards.new_zeros(rewards.shape)
    if int(rewards.ndim) == 1:
        gae = rewards.new_tensor(0.0)
        next_value = last_value.reshape(())
    else:
        gae = rewards.new_zeros(rewards.shape[1:])
        next_value = last_value.reshape(rewards.shape[1:])
    for index in reversed(range(int(rewards.shape[0]))):
        nonterminal = 1.0 - dones[index]
        delta = rewards[index] + gamma * next_value * nonterminal - values[index]
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[index] = gae
        next_value = values[index]
    returns = advantages + values
    return advantages, returns


class PPOTrainer:
    """Compact PPO trainer for neural biped locomotion."""

    def __init__(self, config: PPOConfig | None = None) -> None:
        self.config = config or PPOConfig()

    def collect_rollout(
        self,
        env: Any,
        model: Any,
        torch_module: Any,
        device: Any,
        observation: Any,
        *,
        rollout_model: Any | None = None,
        rollout_device: Any | None = None,
        frame_callback: Callable[[dict[str, Any]], str | None] | None = None,
        global_step_start: int = 0,
        update_index: int = 0,
    ) -> tuple[RolloutBatch, Any, dict[str, float]]:
        policy_model = rollout_model or model
        policy_device = rollout_device or device
        obs_probe = torch_module.as_tensor(observation, dtype=torch_module.float32, device=policy_device)
        vectorized = bool(getattr(env, "is_vectorized", False))
        if int(obs_probe.ndim) == 1:
            env_count = 1
            obs_dim = int(obs_probe.numel())
        elif int(obs_probe.ndim) == 2:
            env_count = int(obs_probe.shape[0])
            obs_dim = int(obs_probe.shape[1])
            vectorized = True
        else:
            raise ValueError(f"expected 1D or 2D observation tensor, got shape={tuple(obs_probe.shape)}")
        action_dim = int(getattr(policy_model, "output_dim", 0) or getattr(model, "output_dim", 0))
        if action_dim <= 0:
            with torch_module.inference_mode():
                action_probe, _, _ = policy_model.act(obs_probe.reshape(env_count, obs_dim))
            action_dim = int(action_probe.shape[-1])

        observations = torch_module.empty((self.config.rollout_steps, env_count, obs_dim), dtype=torch_module.float32, device=policy_device)
        actions = torch_module.empty((self.config.rollout_steps, env_count, action_dim), dtype=torch_module.float32, device=policy_device)
        log_probs = torch_module.empty((self.config.rollout_steps, env_count), dtype=torch_module.float32, device=policy_device)
        rewards = torch_module.empty((self.config.rollout_steps, env_count), dtype=torch_module.float32, device=policy_device)
        dones = torch_module.empty((self.config.rollout_steps, env_count), dtype=torch_module.float32, device=policy_device)
        values = torch_module.empty((self.config.rollout_steps, env_count), dtype=torch_module.float32, device=policy_device)
        episode_returns: list[float] = []
        episode_lengths: list[int] = []
        current_returns = [0.0 for _ in range(env_count)]
        current_lengths = [0 for _ in range(env_count)]
        fall_count = 0
        terminal_fall_count = 0

        stop_requested = False
        rollout_ticks_collected = 0
        for rollout_step in range(self.config.rollout_steps):
            obs_tensor = torch_module.as_tensor(observation, dtype=torch_module.float32, device=policy_device).reshape(env_count, obs_dim)
            with torch_module.inference_mode():
                action_tensor, log_prob_tensor, value_tensor = policy_model.act(obs_tensor)

            action_view = action_tensor.detach()
            action_cpu = action_view.cpu() if str(action_view.device) != "cpu" else action_view
            action_rows = action_cpu.tolist()
            if vectorized:
                next_observation, reward_values, done_values, info_values = env.step(action_rows)
                rewards_row = [float(value) for value in reward_values]
                dones_row = [bool(value) for value in done_values]
                infos_row = [dict(value) for value in info_values]
            else:
                action = action_rows[0] if action_rows and isinstance(action_rows[0], list) else action_rows
                next_observation, reward, done, info = env.step(action)
                rewards_row = [float(reward)]
                dones_row = [bool(done)]
                infos_row = [dict(info)]

            observations[rollout_step].copy_(obs_tensor)
            actions[rollout_step].copy_(action_view)
            log_probs[rollout_step].copy_(log_prob_tensor.reshape(env_count).detach())
            rewards[rollout_step].copy_(torch_module.as_tensor(rewards_row, dtype=torch_module.float32, device=policy_device))
            dones[rollout_step].copy_(torch_module.as_tensor([1.0 if item else 0.0 for item in dones_row], dtype=torch_module.float32, device=policy_device))
            values[rollout_step].copy_(value_tensor.reshape(env_count).detach())

            rollout_ticks_collected += 1
            for env_index, (reward_value, done_value, info_value) in enumerate(zip(rewards_row, dones_row, infos_row)):
                current_returns[env_index] += float(reward_value)
                current_lengths[env_index] += 1
                fallen = bool(info_value.get("fallen", False))
                fall_count += int(fallen)
                terminal_fall_count += int(done_value and fallen)
            if frame_callback is not None:
                first_info = infos_row[0] if infos_row else {}
                first_reward = rewards_row[0] if rewards_row else 0.0
                callback_result = frame_callback(
                    {
                        "global_step": int(global_step_start + rollout_ticks_collected * env_count),
                        "rollout_step": int(rollout_step + 1),
                        "update_index": int(update_index),
                        "reward": float(first_reward),
                        "done": bool(dones_row[0]) if dones_row else False,
                        "info": first_info,
                        "action": action_rows[0] if action_rows and isinstance(action_rows[0], list) else action_rows,
                        "episode_return": float(current_returns[0]) if current_returns else 0.0,
                        "episode_length": int(current_lengths[0]) if current_lengths else 0,
                        "vectorized_env_count": int(env_count),
                    }
                )
                if callback_result == "stop":
                    stop_requested = True
                elif callback_result == "reset":
                    dones[rollout_step].fill_(1.0)
                    episode_returns.extend(current_returns)
                    episode_lengths.extend(current_lengths)
                    current_returns = [0.0 for _ in range(env_count)]
                    current_lengths = [0 for _ in range(env_count)]
                    observation = env.reset()
                    continue
            observation = next_observation
            for env_index, done_value in enumerate(dones_row):
                if done_value:
                    episode_returns.append(current_returns[env_index])
                    episode_lengths.append(current_lengths[env_index])
                    current_returns[env_index] = 0.0
                    current_lengths[env_index] = 0
            if stop_requested:
                break

        if rollout_ticks_collected <= 0:
            raise RuntimeError("PPO rollout collected no frames")

        with torch_module.inference_mode():
            last_obs_tensor = torch_module.as_tensor(observation, dtype=torch_module.float32, device=policy_device).reshape(env_count, obs_dim)
            last_value = policy_model(last_obs_tensor)[1].squeeze(-1)

        observation_sequence = observations[:rollout_ticks_collected]
        action_sequence = actions[:rollout_ticks_collected]
        log_prob_sequence = log_probs[:rollout_ticks_collected]
        reward_sequence = rewards[:rollout_ticks_collected]
        done_sequence = dones[:rollout_ticks_collected]
        value_sequence = values[:rollout_ticks_collected]
        advantages, returns = compute_gae(
            reward_sequence,
            value_sequence,
            done_sequence,
            last_value.detach(),
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )
        env_frames_collected = rollout_ticks_collected * env_count
        observation_tensor = observation_sequence.reshape(env_frames_collected, obs_dim)
        action_tensor = action_sequence.reshape(env_frames_collected, action_dim)
        log_prob_tensor = log_prob_sequence.reshape(env_frames_collected)
        reward_tensor = reward_sequence.reshape(env_frames_collected)
        done_tensor = done_sequence.reshape(env_frames_collected)
        value_tensor = value_sequence.reshape(env_frames_collected)
        advantage_tensor = advantages.reshape(env_frames_collected)
        return_tensor = returns.reshape(env_frames_collected)
        if str(policy_device) != str(device):
            observation_tensor = observation_tensor.to(device)
            action_tensor = action_tensor.to(device)
            log_prob_tensor = log_prob_tensor.to(device)
            reward_tensor = reward_tensor.to(device)
            done_tensor = done_tensor.to(device)
            value_tensor = value_tensor.to(device)
            advantage_tensor = advantage_tensor.to(device)
            return_tensor = return_tensor.to(device)
        batch = RolloutBatch(
            observations=observation_tensor,
            actions=action_tensor,
            log_probs=log_prob_tensor,
            rewards=reward_tensor,
            dones=done_tensor,
            values=value_tensor,
            advantages=advantage_tensor.detach(),
            returns=return_tensor.detach(),
        )
        metrics = {
            "rollout_reward_mean": float(reward_tensor.mean().detach().cpu()),
            "rollout_done_count": float(done_tensor.sum().detach().cpu()),
            "episode_return_mean": float(sum(episode_returns) / len(episode_returns)) if episode_returns else float(sum(current_returns) / max(1, len(current_returns))),
            "episode_length_mean": float(sum(episode_lengths) / len(episode_lengths)) if episode_lengths else float(sum(current_lengths) / max(1, len(current_lengths))),
            "rollout_frames": float(env_frames_collected),
            "rollout_decision_steps": float(rollout_ticks_collected),
            "effective_parallel_envs": float(env_count),
            "stop_requested": float(1 if stop_requested else 0),
            "rollout_fall_count": float(fall_count),
            "rollout_fall_rate": float(fall_count / max(1, env_frames_collected)),
            "rollout_terminal_fall_count": float(terminal_fall_count),
        }
        return batch, observation, metrics

    def update(self, model: Any, optimizer: Any, torch_module: Any, batch: RolloutBatch) -> dict[str, float]:
        advantages = batch.advantages
        if int(advantages.numel()) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)

        batch_size = int(batch.observations.shape[0])
        minibatch_size = max(1, min(self.config.minibatch_size, batch_size))
        metric_rows: list[Any] = []

        for _ in range(self.config.epochs):
            indices = torch_module.randperm(batch_size, device=batch.observations.device)
            for start in range(0, batch_size, minibatch_size):
                mb = indices[start:start + minibatch_size]
                new_log_prob, entropy, new_value = model.evaluate_actions(
                    batch.observations[mb],
                    batch.actions[mb],
                )
                log_ratio = new_log_prob - batch.log_probs[mb]
                ratio = log_ratio.exp()
                unclipped = ratio * advantages[mb]
                clipped = torch_module.clamp(
                    ratio,
                    1.0 - self.config.clip_epsilon,
                    1.0 + self.config.clip_epsilon,
                ) * advantages[mb]
                policy_loss = -torch_module.min(unclipped, clipped).mean()
                value_loss = torch_module.nn.functional.mse_loss(new_value, batch.returns[mb])
                entropy_loss = entropy.mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_loss
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch_module.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    self.config.max_grad_norm,
                )
                optimizer.step()

                with torch_module.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.config.clip_epsilon).float().mean()
                raw_grad_norm = grad_norm.detach() if hasattr(grad_norm, "detach") else torch_module.as_tensor(float(grad_norm), device=batch.observations.device)
                raw_grad_norm = raw_grad_norm.to(batch.observations.device)
                clipped_grad_norm = torch_module.clamp(raw_grad_norm, max=float(self.config.max_grad_norm))
                metric_rows.append(torch_module.stack([
                    policy_loss.detach(),
                    value_loss.detach(),
                    entropy_loss.detach(),
                    approx_kl.detach(),
                    clip_frac.detach(),
                    clipped_grad_norm,
                    raw_grad_norm,
                ]))

        if not metric_rows:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
                "grad_norm": 0.0,
                "grad_norm_max": 0.0,
                "grad_norm_last": 0.0,
                "grad_norm_raw": 0.0,
                "grad_norm_raw_max": 0.0,
                "grad_norm_raw_last": 0.0,
            }

        metrics = torch_module.stack(metric_rows)
        means = metrics.mean(dim=0).detach().cpu().tolist()
        maxes = metrics.max(dim=0).values.detach().cpu().tolist()
        last = metrics[-1].detach().cpu().tolist()

        return {
            "policy_loss": float(means[0]),
            "value_loss": float(means[1]),
            "entropy": float(means[2]),
            "approx_kl": float(means[3]),
            "clip_fraction": float(means[4]),
            "grad_norm": float(means[5]),
            "grad_norm_max": float(maxes[5]),
            "grad_norm_last": float(last[5]),
            "grad_norm_raw": float(means[6]),
            "grad_norm_raw_max": float(maxes[6]),
            "grad_norm_raw_last": float(last[6]),
        }


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0
