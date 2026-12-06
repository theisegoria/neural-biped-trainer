from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable

from ..canonical_biped_config import (
    CanonicalBipedBridge,
    canonical_to_mujoco_position,
    load_canonical_biped_bridge,
    source_joint_name,
)
from ..schemas.action_schema import ACTION_TARGET_COMPONENTS, CONTROLLED_JOINTS, POLICY_TO_SOURCE_JOINT

FULL_HUMANOID_MODEL_DETAIL = "full_humanoid"
LEGACY_SMOKE_MODEL_DETAIL = "legacy_smoke"


@dataclass(frozen=True)
class BipedBodyConfig:
    height_m: float = 1.78
    mass_kg: float = 78.0
    hip_width_m: float = 0.34
    shoulder_width_m: float = 0.46
    foot_length_m: float = 0.26


@dataclass(frozen=True)
class MuJoCoActionControl:
    policy_joint: str
    source_joint: str
    component: str
    mujoco_joint: str
    action_index: int
    kp: float
    ctrlrange: tuple[float, float]


class MuJoCoModelBuilder:
    """Builds deterministic MuJoCo XML from the canonical biped bridge."""

    def build_biped_xml(
        self,
        bridge: CanonicalBipedBridge | None = None,
        *,
        detail: str = FULL_HUMANOID_MODEL_DETAIL,
    ) -> str:
        bridge = bridge or load_canonical_biped_bridge()
        if detail == LEGACY_SMOKE_MODEL_DETAIL:
            return self.build_legacy_smoke_biped_xml(bridge)
        if detail != FULL_HUMANOID_MODEL_DETAIL:
            raise ValueError(f"unknown MuJoCo biped detail '{detail}'")
        return self._build_full_humanoid_xml(bridge)

    def build_full_humanoid_biped_xml(self, bridge: CanonicalBipedBridge | None = None) -> str:
        return self.build_biped_xml(bridge, detail=FULL_HUMANOID_MODEL_DETAIL)

    def build_legacy_smoke_biped_xml(self, bridge: CanonicalBipedBridge | None = None) -> str:
        bridge = bridge or load_canonical_biped_bridge()
        mass = float(bridge.data["mass_kg"])
        foot_length = float(bridge.data["proportions"]["foot_length_m"])
        pelvis = self._pos(bridge, "pelvis")
        spine_lower = self._pos(bridge, "spine_lower")
        spine_upper = self._pos(bridge, "spine_upper")
        l_upper = self._pos(bridge, "l_upper_leg")
        l_lower = self._pos(bridge, "l_lower_leg")
        l_foot = self._pos(bridge, "l_foot")
        l_toe = self._pos(bridge, "l_toe")
        r_upper = self._pos(bridge, "r_upper_leg")
        r_lower = self._pos(bridge, "r_lower_leg")
        r_foot = self._pos(bridge, "r_foot")
        r_toe = self._pos(bridge, "r_toe")

        pelvis_radius = self._radius(bridge, "pelvis", 0.105)
        torso_radius = max(self._radius(bridge, "lower_torso", 0.125), self._radius(bridge, "upper_torso", 0.14))
        thigh_radius = self._radius(bridge, "left_thigh", 0.078)
        shin_radius = self._radius(bridge, "left_shank", 0.052)
        foot_radius = self._radius(bridge, "left_foot", 0.044)

        pelvis_mass = self._mass(bridge, ("pelvis",), mass * 0.142)
        torso_mass = self._mass(bridge, ("lower_torso", "upper_torso"), mass * 0.355)
        thigh_mass = self._mass(bridge, ("left_thigh", "left_thigh_twist"), mass * 0.10)
        shin_mass = self._mass(bridge, ("left_shank", "left_shank_twist"), mass * 0.0465)
        foot_mass = self._mass(bridge, ("left_foot",), mass * 0.0145)
        spine_range = self._range_deg(bridge, "spine_lower", "pitch")
        left_hip_range = self._range_deg(bridge, "l_upper_leg", "pitch")
        left_knee_range = self._range_deg(bridge, "l_lower_leg", "pitch")
        left_ankle_range = self._range_deg(bridge, "l_foot", "pitch")
        right_hip_range = self._range_deg(bridge, "r_upper_leg", "pitch")
        right_knee_range = self._range_deg(bridge, "r_lower_leg", "pitch")
        right_ankle_range = self._range_deg(bridge, "r_foot", "pitch")

        actuator_xml = "\n".join(
            self._legacy_actuator_line(control)
            for control in bridge.policy_control_map
        )

        return f"""<mujoco model="evo_motion_canonical_human_biped_v2_legacy_smoke">
  <option timestep="0.0083333333" gravity="0 0 -9.81" integrator="Euler"/>
  <default>
    <joint damping="1.0" armature="0.01" limited="true"/>
    <geom condim="3" friction="0.85 0.02 0.001"/>
    <position ctrllimited="true" ctrlrange="-0.75 0.75" kp="70"/>
  </default>
  <worldbody>
    <light name="key" pos="0 -3 4" dir="0 1 -1"/>
    <geom name="ground" type="plane" size="8 8 0.1" rgba="0.22 0.25 0.24 1"/>
    <body name="pelvis" pos="{self._fmt_vec(pelvis)}">
      <freejoint name="root"/>
      <geom name="pelvis_capsule" type="capsule" fromto="{self._fmt_fromto(self._rel(l_upper, pelvis), self._rel(r_upper, pelvis))}" size="{pelvis_radius:.4f}" mass="{pelvis_mass:.4f}"/>
      <body name="torso" pos="{self._fmt_vec(self._rel(spine_lower, pelvis))}">
        <joint name="spine_pitch" type="hinge" axis="0 1 0" range="{spine_range}"/>
        <geom name="torso_capsule" type="capsule" fromto="{self._fmt_fromto((0.0, 0.0, 0.0), self._rel(spine_upper, spine_lower))}" size="{torso_radius:.4f}" mass="{torso_mass:.4f}"/>
      </body>
      <body name="left_thigh" pos="{self._fmt_vec(self._rel(l_upper, pelvis))}">
        <joint name="left_hip_pitch" type="hinge" axis="0 1 0" range="{left_hip_range}"/>
        <geom name="left_thigh_capsule" type="capsule" fromto="{self._fmt_fromto((0.0, 0.0, 0.0), self._rel(l_lower, l_upper))}" size="{thigh_radius:.4f}" mass="{thigh_mass:.4f}"/>
        <body name="left_shin" pos="{self._fmt_vec(self._rel(l_lower, l_upper))}">
          <joint name="left_knee_pitch" type="hinge" axis="0 1 0" range="{left_knee_range}"/>
          <geom name="left_shin_capsule" type="capsule" fromto="{self._fmt_fromto((0.0, 0.0, 0.0), self._rel(l_foot, l_lower))}" size="{shin_radius:.4f}" mass="{shin_mass:.4f}"/>
          <body name="left_foot" pos="{self._fmt_vec(self._rel(l_foot, l_lower))}">
            <joint name="left_ankle_pitch" type="hinge" axis="0 1 0" range="{left_ankle_range}"/>
            <geom name="left_foot_box" type="box" size="{foot_length * 0.5:.4f} {foot_radius:.4f} {foot_radius * 0.75:.4f}" pos="{self._fmt_vec(self._scale(self._rel(l_toe, l_foot), 0.45))}" mass="{foot_mass:.4f}"/>
          </body>
        </body>
      </body>
      <body name="right_thigh" pos="{self._fmt_vec(self._rel(r_upper, pelvis))}">
        <joint name="right_hip_pitch" type="hinge" axis="0 1 0" range="{right_hip_range}"/>
        <geom name="right_thigh_capsule" type="capsule" fromto="{self._fmt_fromto((0.0, 0.0, 0.0), self._rel(r_lower, r_upper))}" size="{thigh_radius:.4f}" mass="{thigh_mass:.4f}"/>
        <body name="right_shin" pos="{self._fmt_vec(self._rel(r_lower, r_upper))}">
          <joint name="right_knee_pitch" type="hinge" axis="0 1 0" range="{right_knee_range}"/>
          <geom name="right_shin_capsule" type="capsule" fromto="{self._fmt_fromto((0.0, 0.0, 0.0), self._rel(r_foot, r_lower))}" size="{shin_radius:.4f}" mass="{shin_mass:.4f}"/>
          <body name="right_foot" pos="{self._fmt_vec(self._rel(r_foot, r_lower))}">
            <joint name="right_ankle_pitch" type="hinge" axis="0 1 0" range="{right_ankle_range}"/>
            <geom name="right_foot_box" type="box" size="{foot_length * 0.5:.4f} {foot_radius:.4f} {foot_radius * 0.75:.4f}" pos="{self._fmt_vec(self._scale(self._rel(r_toe, r_foot), 0.45))}" mass="{foot_mass:.4f}"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
{actuator_xml}
  </actuator>
</mujoco>
"""

    def build_minimal_biped_xml(self, config: BipedBodyConfig | None = None) -> str:
        _ = config
        return self.build_legacy_smoke_biped_xml()

    def biped_hash(
        self,
        bridge: CanonicalBipedBridge | None = None,
        *,
        detail: str = FULL_HUMANOID_MODEL_DETAIL,
    ) -> str:
        xml = self.build_biped_xml(bridge, detail=detail)
        return hashlib.sha256(xml.encode("utf-8")).hexdigest()

    def minimal_biped_hash(self, config: BipedBodyConfig | None = None) -> str:
        _ = config
        return self.biped_hash(detail=LEGACY_SMOKE_MODEL_DETAIL)

    def build_policy_controls(
        self,
        bridge: CanonicalBipedBridge | None = None,
        *,
        detail: str = FULL_HUMANOID_MODEL_DETAIL,
    ) -> list[MuJoCoActionControl]:
        bridge = bridge or load_canonical_biped_bridge()
        if detail == LEGACY_SMOKE_MODEL_DETAIL:
            return [
                MuJoCoActionControl(
                    policy_joint=str(control["policy_joint"]),
                    source_joint=source_joint_name(control),
                    component="pitch",
                    mujoco_joint=str(control["mujoco_joint"]),
                    action_index=int(control["action_index"]),
                    kp=float(control["kp"]),
                    ctrlrange=self._range_rad(bridge, source_joint_name(control), "pitch"),
                )
                for control in bridge.policy_control_map
            ]
        if detail != FULL_HUMANOID_MODEL_DETAIL:
            raise ValueError(f"unknown MuJoCo biped detail '{detail}'")

        bridge_controls = bridge.data.get("full_policy_control_map")
        if bridge_controls:
            return [
                MuJoCoActionControl(
                    policy_joint=str(control["policy_joint"]),
                    source_joint=source_joint_name(control),
                    component=str(control["component"]),
                    mujoco_joint=str(control["mujoco_joint"]),
                    action_index=int(control["action_index"]),
                    kp=max(float(control["kp"]), self._kp_for_policy_joint(str(control["policy_joint"]), str(control["component"]))),
                    ctrlrange=(float(control["limit_rad"][0]), float(control["limit_rad"][1])),
                )
                for control in bridge_controls
            ]

        controls: list[MuJoCoActionControl] = []
        for joint_index, policy_joint in enumerate(CONTROLLED_JOINTS):
            source_joint = POLICY_TO_SOURCE_JOINT[policy_joint]
            for axis_index, component in enumerate(ACTION_TARGET_COMPONENTS):
                controls.append(
                    MuJoCoActionControl(
                        policy_joint=policy_joint,
                        source_joint=source_joint,
                        component=component,
                        mujoco_joint=self._mujoco_joint_name(policy_joint, component),
                        action_index=joint_index * len(ACTION_TARGET_COMPONENTS) + axis_index,
                        kp=self._kp_for_policy_joint(policy_joint, component),
                        ctrlrange=self._range_rad(bridge, source_joint, component),
                    )
                )
        return controls

    def _build_full_humanoid_xml(self, bridge: CanonicalBipedBridge) -> str:
        joints = {str(item["name"]): dict(item) for item in bridge.data["joints"]}
        children: dict[str, list[str]] = {}
        for joint in bridge.data["joints"]:
            parent = joint.get("parent")
            if parent is not None:
                children.setdefault(str(parent), []).append(str(joint["name"]))

        pelvis = self._pos(bridge, "pelvis")
        controls = self.build_policy_controls(bridge, detail=FULL_HUMANOID_MODEL_DETAIL)
        controls_by_source: dict[str, list[MuJoCoActionControl]] = {}
        for control in controls:
            controls_by_source.setdefault(control.source_joint, []).append(control)
        actuator_xml = "\n".join(self._actuator_line(control) for control in controls)
        pelvis_xml = self._full_body_xml(
            "pelvis",
            "pelvis",
            joints,
            children,
            bridge,
            controls_by_source,
            indent=6,
        )

        return f"""<mujoco model="evo_motion_canonical_human_biped_v2_full_humanoid">
  <option timestep="0.0083333333" gravity="0 0 -9.81" integrator="Euler"/>
  <default>
    <joint damping="3.0" armature="0.025" limited="true"/>
    <geom condim="4" friction="0.95 0.035 0.002" solref="0.012 1.0" solimp="0.92 0.98 0.001"/>
    <position ctrllimited="true" kp="120"/>
  </default>
	  <worldbody>
	    <light name="key" pos="0 -3 4" dir="0 1 -1"/>
	    <light name="fill" pos="3 2 3" dir="-1 -1 -1"/>
	    <geom name="ground" type="plane" size="12 12 0.1" contype="1" conaffinity="2" rgba="0.22 0.25 0.24 1"/>
	    <geom name="terrain_patch_00" type="box" pos="-0.60 -0.60 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.18 0.22 0.20 1"/>
	    <geom name="terrain_patch_01" type="box" pos="0.00 -0.60 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.19 0.23 0.21 1"/>
	    <geom name="terrain_patch_02" type="box" pos="0.60 -0.60 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.20 0.24 0.22 1"/>
	    <geom name="terrain_patch_03" type="box" pos="-0.60 0.00 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.18 0.22 0.20 1"/>
	    <geom name="terrain_patch_04" type="box" pos="0.00 0.00 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.19 0.23 0.21 1"/>
	    <geom name="terrain_patch_05" type="box" pos="0.60 0.00 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.20 0.24 0.22 1"/>
	    <geom name="terrain_patch_06" type="box" pos="-0.60 0.60 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.18 0.22 0.20 1"/>
	    <geom name="terrain_patch_07" type="box" pos="0.00 0.60 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.19 0.23 0.21 1"/>
	    <geom name="terrain_patch_08" type="box" pos="0.60 0.60 -0.055" size="0.28 0.28 0.045" contype="1" conaffinity="2" rgba="0.20 0.24 0.22 1"/>
	    <body name="root" pos="{self._fmt_vec(pelvis)}">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="0.001" diaginertia="0.0001 0.0001 0.0001"/>
{pelvis_xml}
    </body>
  </worldbody>
  <actuator>
{actuator_xml}
  </actuator>
</mujoco>
"""

    def _full_body_xml(
        self,
        joint_name: str,
        parent_joint: str | None,
        joints: dict[str, dict[str, Any]],
        children: dict[str, list[str]],
        bridge: CanonicalBipedBridge,
        controls_by_source: dict[str, list[MuJoCoActionControl]],
        *,
        indent: int,
    ) -> str:
        pad = " " * indent
        joint = joints[joint_name]
        pos = self._pos(bridge, joint_name)
        parent_pos = self._pos(bridge, parent_joint) if parent_joint else (0.0, 0.0, 0.0)
        body_name = self._body_name(joint_name)
        lines = [f'{pad}<body name="{body_name}" pos="{self._fmt_vec(self._rel(pos, parent_pos))}">']
        for control in controls_by_source.get(joint_name, []):
            axis = self._component_axes()[control.component]
            lines.append(
                f'{pad}  <joint name="{control.mujoco_joint}" '
                f'type="hinge" axis="{axis}" range="{self._range_from_rad(control.ctrlrange)}"/>'
            )

        body_children = children.get(joint_name, [])
        lines.extend(self._body_geoms(joint_name, pos, body_children, joints, bridge, pad + "  "))
        for child in body_children:
            lines.append(self._full_body_xml(child, joint_name, joints, children, bridge, controls_by_source, indent=indent + 2))
        lines.append(f"{pad}</body>")
        return "\n".join(lines)

    def _body_geoms(
        self,
        joint_name: str,
        pos: tuple[float, float, float],
        body_children: list[str],
        joints: dict[str, dict[str, Any]],
        bridge: CanonicalBipedBridge,
        pad: str,
    ) -> list[str]:
        lines: list[str] = []
        for child in body_children:
            child_pos = self._pos(bridge, child)
            offset = self._rel(child_pos, pos)
            length = self._length(offset)
            if length < 0.015:
                continue
            label = self._segment_label_for_child(child)
            radius = self._radius(bridge, label, self._fallback_radius(child))
            mass = self._mass(bridge, (label,), self._fallback_mass(child))
            geom_name = f"{self._body_name(joint_name)}_to_{self._body_name(child)}"
            geom_type = "capsule"
            lines.append(
                f'{pad}<geom name="{geom_name}" type="{geom_type}" '
                f'fromto="{self._fmt_fromto((0.0, 0.0, 0.0), offset)}" '
                f'size="{radius:.4f}" mass="{mass:.4f}" contype="0" conaffinity="0"/>'
            )

        if joint_name == "pelvis":
            lines.append(
                f'{pad}<geom name="pelvis_core_contact" type="sphere" '
                f'size="{self._radius(bridge, "pelvis", 0.105):.4f}" mass="{self._mass(bridge, ("pelvis",), 11.0):.4f}" '
                f'contype="2" conaffinity="1"/>'
            )
        if joint_name in ("l_foot", "r_foot"):
            side = "left" if joint_name.startswith("l_") else "right"
            sign = -1.0 if side == "left" else 1.0
            foot_mass = self._mass(bridge, (f"{side}_foot",), 1.1)
            lines.extend(
                [
                    f'{pad}<geom name="{side}_heel_contact" type="box" pos="{self._fmt_vec((0.0, -0.095, -0.083))}" size="0.0880 0.0450 0.0240" mass="{foot_mass * 0.20:.4f}" contype="2" conaffinity="1"/>',
                    f'{pad}<geom name="{side}_midfoot_contact" type="box" pos="{self._fmt_vec((0.0, -0.010, -0.083))}" size="0.0980 0.0500 0.0240" mass="{foot_mass * 0.30:.4f}" contype="2" conaffinity="1"/>',
                    f'{pad}<geom name="{side}_forefoot_contact" type="box" pos="{self._fmt_vec((0.0, 0.075, -0.083))}" size="0.1040 0.0520 0.0240" mass="{foot_mass * 0.25:.4f}" contype="2" conaffinity="1"/>',
                    f'{pad}<site name="{side}_sole_probe" pos="{self._fmt_vec((sign * 0.015, 0.050, -0.115))}" size="0.0150"/>',
                ]
            )
        if joint_name in ("l_toe", "r_toe"):
            side = "left" if joint_name.startswith("l_") else "right"
            lines.append(
                f'{pad}<geom name="{side}_toe_tip_contact" type="sphere" pos="0.0000 0.0200 -0.0220" size="0.0240" mass="0.0700" '
                f'contype="2" conaffinity="1"/>'
            )
        if joint_name in ("l_hand", "r_hand"):
            side = "left" if joint_name.startswith("l_") else "right"
            lines.append(
                f'{pad}<geom name="{side}_palm_contact" type="box" pos="0.0000 0.0000 0.0000" size="0.0500 0.0200 0.0700" mass="0.1600" '
                f'contype="2" conaffinity="1"/>'
            )
        if not body_children and joint_name not in ("l_toe", "r_toe"):
            label = self._segment_label_for_child(joint_name)
            lines.append(
                f'{pad}<geom name="{self._body_name(joint_name)}_terminal_contact" type="sphere" '
                f'size="{self._radius(bridge, label, self._fallback_radius(joint_name)):.4f}" '
                f'mass="{self._mass(bridge, (label,), self._fallback_mass(joint_name)):.4f}" '
                f'contype="0" conaffinity="0"/>'
            )
        return lines

    def _pos(self, bridge: CanonicalBipedBridge, source_joint: str) -> tuple[float, float, float]:
        return canonical_to_mujoco_position(bridge.joint_by_name(source_joint)["position_m"])

    def _radius(self, bridge: CanonicalBipedBridge, label: str, fallback: float) -> float:
        try:
            return float(bridge.segment_by_label(label)["radius_m"])
        except KeyError:
            return fallback

    def _mass(self, bridge: CanonicalBipedBridge, labels: Iterable[str], fallback: float) -> float:
        mass = 0.0
        for label in labels:
            try:
                mass += float(bridge.segment_by_label(label)["mass_kg"])
            except KeyError:
                pass
        return mass if mass > 0.0 else fallback

    def _range_deg(self, bridge: CanonicalBipedBridge, source_joint: str, component: str) -> str:
        lo, hi = self._range_rad(bridge, source_joint, component)
        return f"{math.degrees(lo):.3f} {math.degrees(hi):.3f}"

    def _range_from_rad(self, value: tuple[float, float]) -> str:
        lo, hi = value
        return f"{math.degrees(lo):.3f} {math.degrees(hi):.3f}"

    def _range_rad(self, bridge: CanonicalBipedBridge, source_joint: str, component: str) -> tuple[float, float]:
        joint = bridge.joint_by_name(source_joint)
        key = {
            "flexion": "limit_flexion_rad",
            "abduction": "limit_abduction_rad",
            "twist": "limit_twist_rad",
            "pitch": "limit_flexion_rad",
            "roll": "limit_abduction_rad",
            "yaw": "limit_twist_rad",
        }[component]
        lo, hi = joint.get(key, [-0.75, 0.75])
        return (float(lo), float(hi))

    def _actuator_line(self, control: MuJoCoActionControl) -> str:
        lo, hi = control.ctrlrange
        return (
            f'    <position name="{control.mujoco_joint}_pd" joint="{control.mujoco_joint}" '
            f'kp="{control.kp:.4f}" ctrlrange="{lo:.5f} {hi:.5f}"/>'
        )

    def _legacy_actuator_line(self, control: dict[str, object]) -> str:
        name = str(control.get("name") or f'{control["mujoco_joint"]}_pd')
        joint = str(control["mujoco_joint"])
        kp = float(control["kp"])
        return f'    <position name="{name}" joint="{joint}" kp="{kp:.4f}"/>'

    def _controlled_source_joints(self) -> set[str]:
        return set(POLICY_TO_SOURCE_JOINT.values())

    def _policy_joint_for_source(self, source_joint: str) -> str:
        for policy_joint, mapped in POLICY_TO_SOURCE_JOINT.items():
            if mapped == source_joint:
                return policy_joint
        raise KeyError(source_joint)

    def _mujoco_joint_name(self, policy_joint: str, component: str) -> str:
        return f"{policy_joint}_{component}"

    def _component_axes(self) -> dict[str, str]:
        return {
            "flexion": "0 1 0",
            "abduction": "1 0 0",
            "twist": "0 0 1",
            "pitch": "0 1 0",
            "roll": "1 0 0",
            "yaw": "0 0 1",
        }

    def _kp_for_policy_joint(self, policy_joint: str, component: str) -> float:
        base = 55.0
        if "upper_leg" in policy_joint:
            base = 220.0
        elif "lower_leg" in policy_joint:
            base = 205.0
        elif "foot" in policy_joint:
            base = 155.0
        elif "toe" in policy_joint:
            base = 70.0
        elif policy_joint.startswith("spine"):
            base = 125.0
        elif policy_joint in ("neck", "head"):
            base = 30.0
        elif "upper_arm" in policy_joint or "clavicle" in policy_joint or "scapula" in policy_joint:
            base = 38.0
        elif "lower_arm" in policy_joint or "hand" in policy_joint:
            base = 30.0
        if component == "roll":
            base *= 0.82
        elif component == "yaw":
            base *= 0.70
        return base

    def _segment_label_for_child(self, child: str) -> str:
        table = {
            "pelvis": "pelvis",
            "spine_lower": "lower_torso",
            "spine_mid": "lower_torso",
            "spine_upper": "upper_torso",
            "neck": "upper_torso",
            "head": "head",
            "jaw": "jaw",
            "l_upper_arm": "left_upper_arm",
            "l_upper_arm_twist": "left_upper_arm_twist",
            "l_lower_arm": "left_forearm",
            "l_lower_arm_twist": "left_forearm_twist",
            "l_hand": "left_palm",
            "r_upper_arm": "right_upper_arm",
            "r_upper_arm_twist": "right_upper_arm_twist",
            "r_lower_arm": "right_forearm",
            "r_lower_arm_twist": "right_forearm_twist",
            "r_hand": "right_palm",
            "l_upper_leg": "left_thigh",
            "l_upper_leg_twist": "left_thigh",
            "l_lower_leg": "left_thigh_twist",
            "l_lower_leg_twist": "left_shank",
            "l_foot": "left_shank_twist",
            "l_toe": "left_foot",
            "r_upper_leg": "right_thigh",
            "r_upper_leg_twist": "right_thigh",
            "r_lower_leg": "right_thigh_twist",
            "r_lower_leg_twist": "right_shank",
            "r_foot": "right_shank_twist",
            "r_toe": "right_foot",
        }
        if child.startswith("l_thumb"):
            return "left_thumb"
        if child.startswith("l_index"):
            return "left_index"
        if child.startswith("l_middle"):
            return "left_middle"
        if child.startswith("l_ring"):
            return "left_ring"
        if child.startswith("l_little"):
            return "left_little"
        if child.startswith("r_thumb"):
            return "right_thumb"
        if child.startswith("r_index"):
            return "right_index"
        if child.startswith("r_middle"):
            return "right_middle"
        if child.startswith("r_ring"):
            return "right_ring"
        if child.startswith("r_little"):
            return "right_little"
        return table.get(child, child)

    def _fallback_radius(self, joint_name: str) -> float:
        if "thumb" in joint_name or "index" in joint_name or "middle" in joint_name or "ring" in joint_name or "little" in joint_name:
            return 0.010
        if "hand" in joint_name:
            return 0.035
        if "arm" in joint_name:
            return 0.045
        if "leg" in joint_name or "thigh" in joint_name:
            return 0.055
        if "foot" in joint_name or "toe" in joint_name:
            return 0.035
        if "head" in joint_name or "neck" in joint_name:
            return 0.055
        return 0.040

    def _fallback_mass(self, joint_name: str) -> float:
        if "thumb" in joint_name or "index" in joint_name or "middle" in joint_name or "ring" in joint_name or "little" in joint_name:
            return 0.035
        if "hand" in joint_name:
            return 0.20
        if "arm" in joint_name:
            return 0.80
        if "leg" in joint_name:
            return 2.0
        if "foot" in joint_name or "toe" in joint_name:
            return 0.50
        if "head" in joint_name:
            return 2.0
        return 0.40

    def _body_name(self, source_joint: str) -> str:
        if source_joint.startswith("l_"):
            return f"left_{source_joint[2:]}"
        if source_joint.startswith("r_"):
            return f"right_{source_joint[2:]}"
        return source_joint

    def _rel(self, a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def _scale(self, v: tuple[float, float, float], s: float) -> tuple[float, float, float]:
        return (v[0] * s, v[1] * s, v[2] * s)

    def _length(self, v: tuple[float, float, float]) -> float:
        return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

    def _fmt_vec(self, v: tuple[float, float, float]) -> str:
        return f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f}"

    def _fmt_fromto(self, a: tuple[float, float, float], b: tuple[float, float, float]) -> str:
        return f"{self._fmt_vec(a)} {self._fmt_vec(b)}"
