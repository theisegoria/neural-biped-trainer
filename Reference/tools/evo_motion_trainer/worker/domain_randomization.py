from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin
from random import Random

from .config import DomainRandomizationConfig


@dataclass(frozen=True)
class RandomizedDomain:
    values: dict[str, float]

    def value(self, name: str, default: float = 0.0) -> float:
        return float(self.values.get(name, default))


@dataclass(frozen=True)
class TerrainDomainSample:
    center_height_m: float
    slope_x: float
    slope_z: float
    friction: float
    roughness_m: float
    material_id: int

    @property
    def slope_radians(self) -> float:
        return min(1.2, (self.slope_x * self.slope_x + self.slope_z * self.slope_z) ** 0.5)


@dataclass(frozen=True)
class ImpulseSample:
    vector: tuple[float, float, float]
    scheduled_step: int

    @property
    def magnitude(self) -> float:
        return sum(component * component for component in self.vector) ** 0.5


class DomainRandomizer:
    def __init__(self, config: DomainRandomizationConfig | None = None, seed: int = 0) -> None:
        self.config = config or DomainRandomizationConfig()
        self.rng = Random(seed)

    def sample(self) -> RandomizedDomain:
        values: dict[str, float] = {}
        for item in self.config.ranges:
            if item.enabled:
                values[item.name] = self.rng.uniform(item.minimum, item.maximum)
        return RandomizedDomain(values=values)

    def sample_terrain(self, *, stage_index: int = 0) -> TerrainDomainSample:
        domain = self.sample()
        slope_limit = min(domain.value("terrain_slope", 0.0), 0.12 + 0.08 * max(0, stage_index))
        slope_heading = self.rng.uniform(-3.141592653589793, 3.141592653589793)
        height_limit = abs(domain.value("terrain_height", 0.0))
        roughness = min(0.22, height_limit * (0.15 + 0.07 * max(0, stage_index)))
        return TerrainDomainSample(
            center_height_m=domain.value("terrain_height", 0.0) * 0.25,
            slope_x=slope_limit * cos(slope_heading),
            slope_z=slope_limit * sin(slope_heading),
            friction=max(0.18, min(1.8, domain.value("terrain_friction", 0.85))),
            roughness_m=roughness,
            material_id=int(abs(domain.value("terrain_friction", 0.85) * 10.0)) % 5,
        )

    def sample_impulse(self, *, max_magnitude: float = 18.0, earliest_step: int = 12, latest_step: int = 80) -> ImpulseSample:
        domain = self.sample()
        magnitude = min(max_magnitude, max(0.0, domain.value("external_impulse_magnitude", 0.0)))
        angle = self.rng.uniform(-3.141592653589793, 3.141592653589793)
        scheduled_step = self.rng.randint(max(1, earliest_step), max(max(1, earliest_step), latest_step))
        return ImpulseSample(
            vector=(magnitude * cos(angle), 0.0, magnitude * sin(angle)),
            scheduled_step=scheduled_step,
        )
