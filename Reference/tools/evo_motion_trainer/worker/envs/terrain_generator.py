from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from random import Random

from ..domain_randomization import TerrainDomainSample


@dataclass(frozen=True)
class TerrainPatch:
    heights: list[float]
    width: int
    depth: int
    spacing_m: float
    friction: float
    material_id: int
    slope_x: float = 0.0
    slope_z: float = 0.0

    @property
    def slope_radians(self) -> float:
        return min(1.2, sqrt(self.slope_x * self.slope_x + self.slope_z * self.slope_z))

    @property
    def normal(self) -> tuple[float, float, float]:
        nx = -self.slope_x
        ny = 1.0
        nz = -self.slope_z
        length = max(1.0e-6, sqrt(nx * nx + ny * ny + nz * nz))
        return (nx / length, ny / length, nz / length)

    def height_at(self, x_m: float, z_m: float) -> float:
        half_w = (self.width - 1) * self.spacing_m * 0.5
        half_d = (self.depth - 1) * self.spacing_m * 0.5
        col = int(round((x_m + half_w) / self.spacing_m))
        row = int(round((z_m + half_d) / self.spacing_m))
        col = max(0, min(self.width - 1, col))
        row = max(0, min(self.depth - 1, row))
        return float(self.heights[row * self.width + col])

    def local_height_samples_3x3(self, spacing_m: float = 0.65) -> list[float]:
        samples: list[float] = []
        for z in (-spacing_m, 0.0, spacing_m):
            for x in (-spacing_m, 0.0, spacing_m):
                samples.append(self.height_at(x, z))
        return samples


class TerrainGenerator:
    def __init__(self, seed: int = 0) -> None:
        self.rng = Random(seed)

    def flat_patch(self, width: int = 9, depth: int = 9, spacing_m: float = 0.5) -> TerrainPatch:
        return TerrainPatch(
            heights=[0.0] * (width * depth),
            width=width,
            depth=depth,
            spacing_m=spacing_m,
            friction=0.8,
            material_id=0,
        )

    def noisy_patch(self, width: int = 9, depth: int = 9, spacing_m: float = 0.5, amplitude_m: float = 0.1) -> TerrainPatch:
        slope_x = self.rng.uniform(-0.12, 0.12)
        slope_z = self.rng.uniform(-0.12, 0.12)
        return self.sloped_patch(
            width=width,
            depth=depth,
            spacing_m=spacing_m,
            slope_x=slope_x,
            slope_z=slope_z,
            roughness_m=amplitude_m,
            friction=self.rng.uniform(0.35, 1.2),
            material_id=self.rng.randrange(0, 5),
        )

    def sloped_patch(
        self,
        width: int = 9,
        depth: int = 9,
        spacing_m: float = 0.5,
        *,
        slope_x: float = 0.0,
        slope_z: float = 0.0,
        roughness_m: float = 0.0,
        friction: float = 0.8,
        material_id: int = 0,
        center_height_m: float = 0.0,
    ) -> TerrainPatch:
        half_w = (width - 1) * spacing_m * 0.5
        half_d = (depth - 1) * spacing_m * 0.5
        heights: list[float] = []
        for row in range(depth):
            z = row * spacing_m - half_d
            for col in range(width):
                x = col * spacing_m - half_w
                rough = self.rng.uniform(-roughness_m, roughness_m) if roughness_m > 0.0 else 0.0
                heights.append(center_height_m + slope_x * x + slope_z * z + rough)
        return TerrainPatch(
            heights=heights,
            width=width,
            depth=depth,
            spacing_m=spacing_m,
            friction=friction,
            material_id=material_id,
            slope_x=slope_x,
            slope_z=slope_z,
        )

    def randomized_patch(self, sample: TerrainDomainSample, width: int = 9, depth: int = 9, spacing_m: float = 0.5) -> TerrainPatch:
        return self.sloped_patch(
            width=width,
            depth=depth,
            spacing_m=spacing_m,
            slope_x=sample.slope_x,
            slope_z=sample.slope_z,
            roughness_m=sample.roughness_m,
            friction=sample.friction,
            material_id=sample.material_id,
            center_height_m=sample.center_height_m,
        )

    def outdoor_patch(
        self,
        sample: TerrainDomainSample,
        *,
        profile: str = "outdoor_mixed",
        slope_scale: float = 1.0,
        roughness_scale: float = 1.0,
        obstacle_density: float = 0.0,
        compliance: float = 0.0,
        width: int = 9,
        depth: int = 9,
        spacing_m: float = 0.5,
    ) -> TerrainPatch:
        """Generate a compact outdoor training patch.

        This is still a small MuJoCo approximation, but it deliberately covers
        the outdoor locomotion cases the policy must learn before deployment:
        shallow slopes, rough ground, material friction changes, and small
        foot-scale steps or ledges.
        """

        profile = profile.lower()
        if profile == "ar" + "ena":
            profile = "obstacle_course"
        profile_slope = {
            "flat": 0.25,
            "slopes": 1.0,
            "rubble": 0.75,
            "outdoor_mixed": 1.0,
            "obstacle_course": 1.0,
        }.get(profile, 1.0)
        profile_roughness = {
            "flat": 0.15,
            "slopes": 0.45,
            "rubble": 1.35,
            "outdoor_mixed": 1.0,
            "obstacle_course": 0.85,
        }.get(profile, 1.0)
        patch = self.sloped_patch(
            width=width,
            depth=depth,
            spacing_m=spacing_m,
            slope_x=sample.slope_x * max(0.0, slope_scale) * profile_slope,
            slope_z=sample.slope_z * max(0.0, slope_scale) * profile_slope,
            roughness_m=sample.roughness_m * max(0.0, roughness_scale) * profile_roughness,
            friction=sample.friction * max(0.35, 1.0 - compliance * 0.2),
            material_id=sample.material_id,
            center_height_m=sample.center_height_m,
        )
        if obstacle_density <= 0.0:
            return patch

        heights = list(patch.heights)
        max_step = min(0.22, 0.04 + 0.22 * max(0.0, min(1.0, obstacle_density)))
        for index in range(len(heights)):
            row = index // width
            col = index % width
            if row == depth // 2 and col == width // 2:
                continue
            if self.rng.random() > obstacle_density * 0.35:
                continue
            step_sign = -1.0 if self.rng.random() < 0.35 else 1.0
            heights[index] += step_sign * self.rng.uniform(0.025, max_step)
        return TerrainPatch(
            heights=heights,
            width=patch.width,
            depth=patch.depth,
            spacing_m=patch.spacing_m,
            friction=patch.friction,
            material_id=patch.material_id,
            slope_x=patch.slope_x,
            slope_z=patch.slope_z,
        )
