from __future__ import annotations

from typing import Any


class DependencyError(RuntimeError):
    """Raised when an optional training/export dependency is unavailable."""


try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover - exercised on machines without torch.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def require_torch() -> Any:
    if torch is None:
        raise DependencyError(
            "PyTorch is required for actor export/training. Install torch in the "
            "worker environment; use MPS acceleration when torch.backends.mps is available."
        )
    return torch


if nn is not None:
    _SQUASH_EPS = 1.0e-6

    def _mlp(input_dim: int, hidden_layers: tuple[int, ...], output_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        cursor = input_dim
        for width in hidden_layers:
            layers.append(nn.Linear(cursor, width))
            layers.append(nn.Tanh())
            cursor = width
        layers.append(nn.Linear(cursor, output_dim))
        return nn.Sequential(*layers)

    class _ActorOnly(nn.Module):
        def __init__(self, actor: nn.Module) -> None:
            super().__init__()
            self.actor = actor

        def forward(self, observation: Any) -> Any:
            return self.actor(observation)


    class ActorCritic(nn.Module):
        """Small MLP actor-critic used by PPO and actor-only export."""

        def __init__(
            self,
            input_dim: int,
            output_dim: int,
            hidden_dim: int = 128,
            actor_layers: tuple[int, ...] | None = None,
            critic_layers: tuple[int, ...] | None = None,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.output_dim = output_dim
            self.hidden_dim = hidden_dim
            actor_layers = actor_layers or (hidden_dim, hidden_dim)
            critic_layers = critic_layers or (hidden_dim, hidden_dim)
            self.actor = nn.Sequential(_mlp(input_dim, actor_layers, output_dim), nn.Tanh())
            self.log_std = nn.Parameter(torch.full((output_dim,), -1.5))
            self.critic = _mlp(input_dim, critic_layers, 1)

        def forward(self, observation: Any) -> tuple[Any, Any]:
            return self.actor(observation), self.critic(observation)

        def actor_module(self) -> nn.Module:
            return _ActorOnly(self.actor)

        def distribution(self, observation: Any) -> Any:
            raw_mean = self._pre_squash_mean(observation)
            std = torch.exp(self.log_std).expand_as(raw_mean)
            return torch.distributions.Normal(raw_mean, std)

        def act(self, observation: Any, *, deterministic: bool = False) -> tuple[Any, Any, Any]:
            dist = self.distribution(observation)
            raw_action = dist.mean if deterministic else dist.rsample()
            action = self._clamp_squashed(torch.tanh(raw_action))
            log_prob = self._squashed_log_prob(dist, self._atanh(action), action)
            value = self.critic(observation).squeeze(-1)
            return action, log_prob, value

        def evaluate_actions(self, observation: Any, action: Any) -> tuple[Any, Any, Any]:
            dist = self.distribution(observation)
            bounded_action = self._clamp_squashed(action)
            raw_action = self._atanh(bounded_action)
            log_prob = self._squashed_log_prob(dist, raw_action, bounded_action)
            entropy = dist.entropy().sum(dim=-1)
            value = self.critic(observation).squeeze(-1)
            return log_prob, entropy, value

        def _pre_squash_mean(self, observation: Any) -> Any:
            bounded_mean = self.actor(observation)
            return self._atanh(bounded_mean)

        @staticmethod
        def _clamp_squashed(value: Any) -> Any:
            return torch.clamp(value, -1.0 + _SQUASH_EPS, 1.0 - _SQUASH_EPS)

        @classmethod
        def _atanh(cls, value: Any) -> Any:
            clipped = cls._clamp_squashed(value)
            return 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))

        @classmethod
        def _squashed_log_prob(cls, dist: Any, raw_action: Any, squashed_action: Any) -> Any:
            correction = torch.log(torch.clamp(1.0 - squashed_action.pow(2), min=_SQUASH_EPS))
            return (dist.log_prob(raw_action) - correction).sum(dim=-1)

else:

    class ActorCritic:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any) -> None:
            require_torch()


def build_actor_critic(
    input_dim: int,
    output_dim: int,
    hidden_dim: int = 128,
    actor_layers: tuple[int, ...] | None = None,
    critic_layers: tuple[int, ...] | None = None,
) -> ActorCritic:
    require_torch()
    return ActorCritic(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=hidden_dim,
        actor_layers=actor_layers,
        critic_layers=critic_layers,
    )
