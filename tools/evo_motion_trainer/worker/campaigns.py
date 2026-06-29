from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TrainingRunRecipe:
    run_id: str
    policy_bundle: str
    profile: str
    objective: str
    command: str
    resume_command: str
    export_command: str
    expected_m2_air_wall_time: str
    prerequisites: tuple[str, ...]
    acceptance: tuple[str, ...]
    notes: tuple[str, ...] = ()


MARQUEE_PARKOUR_PHYSICS_CONTRACT: dict[str, Any] = {
    "schema_id": "evo_motion_marquee_parkour_physics_contract_v001",
    "feature_name": "physics_coupled_parkour_and_recovery",
    "product_intent": (
        "Make full-body traversal and recovery a marquee movement feature: "
        "natural-looking parkour over terrain affordances, plus believable "
        "impact response, radial displacement, fall recovery, and get-up through the "
        "same physical body used by host integration."
    ),
    "control_boundary": (
        "High-level AI and player input still issue movement intent, facing, "
        "speed, and affordance hints. Parkour, recovery, and impact responses "
        "emerge from the movement policy and physics state; they are not "
        "separate planner/host actions."
    ),
    "physics_coupling": (
        "Overlay and world events must enter the policy as measured physics "
        "state: recent_external_impulse_local, recent_external_impulse_magnitude, "
        "time_since_impulse, impact_reaction_severity, ragdoll_state_one_hot, "
        "terrain height/normal/friction, and contact state. Runtime should "
        "apply real impulses first, then let the policy recover by producing "
        "pose/PD intent."
    ),
    "event_sources": (
        "tool_recoil",
        "radial_impulse",
        "environment_knockdown",
        "fall_or_drop_landing",
        "wall_or_prop_collision",
        "moving_platform_or_vehicle_bump",
    ),
    "naturalness_gates": (
        "bounded foot sliding and penetration",
        "bounded high-frequency twitch and action jerk",
        "stable center-of-mass recovery arc",
        "visible landing absorption before push-off",
        "failed parkour transitions degrade into stumble/recovery instead of an unstable launch",
        "hands/feet contact hints match vault, mantle, and get-up affordances",
    ),
    "runtime_acceptance": (
        "survive external perturbation while preserving commanded movement/facing",
        "recover to locomotion after a large radial impulse displacement",
        "get up from partial/full ragdoll without immediate collapse",
        "chain step, ledge, jump/drop/roll, and low vault affordances",
        "export actor-only ONNX/CoreML sidecars for cheap Apple Silicon runtime inference",
    ),
}


TRAINING_RUNS: tuple[TrainingRunRecipe, ...] = (
    TrainingRunRecipe(
        run_id="movement_v2_base_full_humanoid",
        policy_bundle="BipedMovementPolicy_v002",
        profile="movement-v2",
        objective="Train the canonical full humanoid on standing, variable-speed locomotion, crouch, jump/land, dive/roll, outdoor terrain, impulses, and get-up recovery.",
        command="macOS workbench or inline-python main(['--run-id','movement-v2-<date>','movement-v2','--eval-stages-at-end','--eval-episodes-per-stage','2','--frame-sample-interval','8']) with EVO_MOTION_MOVEMENT_V2_STEPS=524288",
        resume_command="inline-python main(['--run-id','movement-v2-resume-<date>','movement-v2-stability','--resume-from','runs/neural_biped/latest/checkpoints/best_stage_eval.pt','--eval-stages-at-end','--eval-episodes-per-stage','4']) with EVO_MOTION_MOVEMENT_V2_STABILITY_ADDITIONAL_STEPS=524288",
        export_command="tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="same-day to overnight depending on thermal throttling",
        prerequisites=(
            "python3.11 venv bootstrapped",
            "doctor --require-mps passes",
            "macOS workbench builds and live frame stream renders",
        ),
        acceptance=(
            "ONNX validation passes",
            "stage eval has no immediate collapse on stages 0-7",
            "recovery stages survive longer than the untrained baseline",
            "outdoor_mixed terrain appears in run_config and stage reports",
        ),
        notes=(
            "This is the current baseline run. Keep it training while the app visualizes live frames.",
            "Do not treat one noisy latest rollout as failure; judge best checkpoint plus per-stage eval.",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v2_stability_long",
        policy_bundle="BipedMovementPolicy_v002",
        profile="movement-v2-stability",
        objective="Correct and stabilize stages 0-3 first: standing, variable-speed walk/jog/run, lateral/reverse/turn, and mild outdoor terrain/friction variation.",
        command="inline-python main(['--run-id','movement-v2-stability-corrective-<date>','movement-v2-stability','--resume-from','runs/neural_biped/<previous-run>/checkpoints/best_stage_eval.pt','--eval-stages-at-end','--eval-episodes-per-stage','4']) with EVO_MOTION_MOVEMENT_V2_STABILITY_ADDITIONAL_STEPS=1048576",
        resume_command="inline-python main(['--run-id','movement-v2-stability-resume-<date>','movement-v2-stability','--resume-from','runs/neural_biped/latest/checkpoints/best_stage_eval.pt','--eval-stages-at-end','--eval-episodes-per-stage','4']) with EVO_MOTION_MOVEMENT_V2_STABILITY_ADDITIONAL_STEPS=1048576",
        export_command="tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="overnight or multi-overnight",
        prerequisites=(
            "movement_v2_base_full_humanoid exposed instability in stages 0-3",
            "corrective config-order and progressive-curriculum fixes are present",
            "survival and early-fall rewards are active in the MuJoCo environment",
            "acceptance gate watches mean episode length and terminal-fall rate",
            "no Metal/workbench crash while streaming live frames",
        ),
        acceptance=(
            "stage eval passes stages 0-3 with no immediate collapse",
            "flat and outdoor_mixed terrain eval both appear in reports",
            "fall rate trend improves versus the base v2 run",
        ),
        notes=(
            "This is now the first corrective run to leave unattended for quality.",
            "Do not re-enable crouch/jump/dive/recovery until stages 0-3 pass.",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v2_crouch_recovery_focus",
        policy_bundle="BipedMovementPolicy_v002",
        profile="movement-v2",
        objective="Bias the curriculum toward crouch locomotion, strong impulses, knockdown recovery, and get-up while retaining locomotion replay.",
        command="inline-python main(['--run-id','movement-v2-crouch-recovery-<date>','movement-v2','--total-steps','1048576','--rollout-steps','1024','--crouch-amount','0.65','--recovery-bias','0.9','--terrain-obstacle-density','0.38','--frame-sample-interval','16','--eval-episodes-per-stage','4'])",
        resume_command="inline-python main(['--run-id','movement-v2-crouch-recovery-resume-<date>','movement-v2-stability','--resume-from','runs/neural_biped/latest/checkpoints/best_stage_eval.pt','--eval-stages-at-end','--eval-episodes-per-stage','4']) with EVO_MOTION_MOVEMENT_V2_STABILITY_ADDITIONAL_STEPS=524288",
        export_command="tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="overnight",
        prerequisites=(
            "v2 stability run has a checkpoint that can walk/jog without immediate collapse",
        ),
        acceptance=(
            "crouch stage does not collapse immediately",
            "recovery stages improve episode length versus base v2",
            "normal locomotion stages do not regress catastrophically",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v3_outdoor_affordance_foundation",
        policy_bundle="BipedMovementPolicy_v003",
        profile="movement-v3-affordance",
        objective="Add explicit outdoor affordance training: steps, ledges, small gaps, drops, rough slopes, traction changes, and destination-following without making parkour a host action.",
        command="future: tools/evo_motion_trainer/scripts/start_training_run.sh movement-v3-affordance --total-steps 2097152 --rollout-steps 1024",
        resume_command="future: tools/evo_motion_trainer/scripts/start_training_run.sh resume --run-dir runs/neural_biped/latest --additional-steps 1048576",
        export_command="future: tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="multi-overnight on M2 Air unless remote trainer is added",
        prerequisites=(
            "BipedMovementPolicy_v002 accepted as baseline",
            "observation schema exports affordance hints without index drift",
            "terrain generator emits ledge/gap/drop affordance metadata",
        ),
        acceptance=(
            "walk/jog/run over rough outdoor terrain",
            "step and small-ledge success better than v2 baseline",
            "policy still obeys commanded direction/speed instead of choosing tactics",
        ),
        notes=(
            "This is the first parkour-capable foundation run, but it remains command-following movement.",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v3_jump_drop_roll",
        policy_bundle="BipedMovementPolicy_v003",
        profile="movement-v3-affordance",
        objective="Train jump takeoff, landing absorption, drop landing, stumble recovery, and roll-out transitions from outdoor terrain features.",
        command="future: tools/evo_motion_trainer/scripts/start_training_run.sh movement-v3-jump-drop-roll --total-steps 2097152 --rollout-steps 1024",
        resume_command="future: tools/evo_motion_trainer/scripts/start_training_run.sh resume --run-dir runs/neural_biped/latest --additional-steps 1048576",
        export_command="future: tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="multi-overnight",
        prerequisites=(
            "movement_v3_outdoor_affordance_foundation has stable locomotion",
            "landing reward and failure labels are tuned in the workbench",
        ),
        acceptance=(
            "landing stage avoids immediate collapse",
            "drop and roll episodes recover to commanded locomotion",
            "energy/twitch penalties stay bounded",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v3_vault_mantle",
        policy_bundle="BipedMovementPolicy_v003",
        profile="movement-v3-affordance",
        objective="Train vaults over low obstacles and mantle-like recovery over waist-height affordances using hand/foot contact hints and procedural upper-body constraints.",
        command="future: tools/evo_motion_trainer/scripts/start_training_run.sh movement-v3-vault-mantle --total-steps 3145728 --rollout-steps 1024",
        resume_command="future: tools/evo_motion_trainer/scripts/start_training_run.sh resume --run-dir runs/neural_biped/latest --additional-steps 1048576",
        export_command="future: tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="multi-overnight",
        prerequisites=(
            "hand/foot contact affordance observations are stable",
            "procedural hand IK/contact constraints can be simulated as training overlays",
        ),
        acceptance=(
            "low-obstacle vault succeeds in eval more often than baseline locomotion",
            "failed vaults fall into recovery instead of exploding",
            "actor output remains PD/pose intent, not raw torque",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v3_freerun_traverse",
        policy_bundle="BipedMovementPolicy_v003",
        profile="movement-v3-affordance",
        objective="Train chained outdoor traversal across slopes, steps, gaps, drops, vaultable barriers, and recovery states from destination/velocity commands.",
        command="future: tools/evo_motion_trainer/scripts/start_training_run.sh movement-v3-freerun-traverse --total-steps 4194304 --rollout-steps 2048",
        resume_command="future: tools/evo_motion_trainer/scripts/start_training_run.sh resume --run-dir runs/neural_biped/latest --additional-steps 2097152",
        export_command="future: tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="many nights locally; consider later remote CUDA mirror using same bundle contract",
        prerequisites=(
            "jump/drop/roll and vault/mantle subskills pass stage eval",
            "router exposes affordance transition metadata",
        ),
        acceptance=(
            "policy traverses varied outdoor courses without designer-authored clips",
            "control-style speed commands remain continuous",
            "fallback recovery handles bad contacts",
        ),
        notes=(
            "This is where characters begin to look like they can parkour across the map.",
            "It is not a host action; the high-level AI still only commands movement intent.",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v3_physics_recovery_marquee",
        policy_bundle="BipedMovementPolicy_v003",
        profile="movement-v3-physics-recovery",
        objective="Couple the traversal policy to live physics events: tool recoil, radial impulse, high-energy knockdown, prop collisions, stumble, fall recovery, and natural get-up back into commanded locomotion.",
        command="future: tools/evo_motion_trainer/scripts/start_training_run.sh movement-v3-physics-recovery --total-steps 3145728 --rollout-steps 2048",
        resume_command="future: tools/evo_motion_trainer/scripts/start_training_run.sh resume --run-dir runs/neural_biped/latest --additional-steps 1572864",
        export_command="future: tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="many nights locally; M5 throughput preset should be the default local path",
        prerequisites=(
            "movement_v3_freerun_traverse can traverse varied affordance courses",
            "host/environment events publish impulse magnitude, direction, severity, and ragdoll state to the motion observation bridge",
            "runtime applies real physics impulses before policy recovery, not animation-only displacements",
        ),
        acceptance=(
            "tool recoil perturbations do not break commanded movement/facing",
            "large radial impulse can knock the actor down and still recover to locomotion",
            "get-up episodes recover from partial/full ragdoll without immediate recollapse",
            "foot sliding, twitch, action jerk, and terrain penetration stay inside naturalness gates",
            "failed vault/jump/drop attempts transition into stumble or recovery rather than hard failure",
        ),
        notes=(
            "This is the marquee proof pass for physics-coupled movement.",
            "Do not ship as a cosmetic overlay; external impulses must be represented in the physical state the policy observes.",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v3_overlay_compensation",
        policy_bundle="BipedMovementPolicy_v003",
        profile="movement-v3-overlay-compensation",
        objective="Train movement to compensate for reach intent, tool-use recoil, carried-load shifts, handoff timing, close-contact commitment, carried load, and impact reactions while procedural overlays remain authoritative.",
        command="future: tools/evo_motion_trainer/scripts/start_training_run.sh movement-v3-overlay-compensation --total-steps 2097152 --rollout-steps 1024",
        resume_command="future: tools/evo_motion_trainer/scripts/start_training_run.sh resume --run-dir runs/neural_biped/latest --additional-steps 1048576",
        export_command="future: tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="multi-overnight",
        prerequisites=(
            "procedural overlay event stream exists in training worker",
            "upper-body overlay observations/reward terms are stable",
        ),
        acceptance=(
            "locomotion remains stable under recoil/load shift/load handoff/contact synthetic disturbances",
            "overlay/load constraint disruption stays under allowed threshold",
            "neural policy does not choose host actions",
        ),
    ),
    TrainingRunRecipe(
        run_id="movement_v4_runtime_distillation_lod",
        policy_bundle="BipedMovementPolicy_v004",
        profile="movement-v4-distill",
        objective="Distill expensive teacher policies into cheap batched actor-only runtime models with LOD tick rates for 50+ bipeds.",
        command="future: tools/evo_motion_trainer/scripts/start_training_run.sh movement-v4-distill --teacher runs/neural_biped/<accepted-v3> --total-steps 1048576",
        resume_command="future: tools/evo_motion_trainer/scripts/start_training_run.sh resume --run-dir runs/neural_biped/latest --additional-steps 524288",
        export_command="future: tools/evo_motion_trainer/scripts/export_latest_policy.sh",
        expected_m2_air_wall_time="overnight once teacher data exists",
        prerequisites=(
            "accepted v3 teacher bundle",
            "runtime LOD/crowd batching metadata remains stable",
        ),
        acceptance=(
            "student actor matches teacher action distribution within tolerance",
            "runtime metadata supports 50+ biped crowd tiers",
            "actor-only ONNX validation passes",
        ),
    ),
)


def campaign_plan() -> dict[str, Any]:
    return {
        "schema_id": "evo_motion_training_campaign_plan_v001",
        "current_runtime_assumption": "Train expensive physical motion offline; ship cheap batched actor-only pose/PD intent with selective physics.",
        "developer_machine": "M5 MacBook Pro; prefer PyTorch MPS neural updates, CPU MuJoCo rollout stepping, M5-balanced batches, overnight runs, and staged checkpoints.",
        "parkour_boundary": "Parkour is an emergent traversal capability from terrain affordance commands, not a planner/host action.",
        "marquee_feature_contract": MARQUEE_PARKOUR_PHYSICS_CONTRACT,
        "runs": [asdict(run) for run in TRAINING_RUNS],
    }


def campaign_plan_markdown() -> str:
    lines = [
        "# Neural Biped Training Campaign",
        "",
        "Runtime rule: train expensive physical motion offline; ship cheap batched actor-only pose/PD intent with selective physics.",
        "Developer machine: M5 MacBook Pro; use M5-balanced defaults unless a benchmark promotes throughput mode.",
        "Parkour is an emergent traversal capability from terrain affordance commands, not a planner host action.",
        "",
        "Marquee feature contract: physics-coupled parkour and recovery must look natural, respond to real runtime impulses, and recover through pose/PD intent rather than a cosmetic animation overlay.",
        "Naturalness gates: " + "; ".join(MARQUEE_PARKOUR_PHYSICS_CONTRACT["naturalness_gates"]),
        "",
    ]
    for index, run in enumerate(TRAINING_RUNS, start=1):
        lines.extend(
            [
                f"## {index}. {run.run_id}",
                f"- Bundle: `{run.policy_bundle}`",
                f"- Profile: `{run.profile}`",
                f"- Objective: {run.objective}",
                f"- Start: `{run.command}`",
                f"- Resume: `{run.resume_command}`",
                f"- Export: `{run.export_command}`",
                f"- M2 Air expectation: {run.expected_m2_air_wall_time}",
                "- Prerequisites: " + "; ".join(run.prerequisites),
                "- Acceptance: " + "; ".join(run.acceptance),
            ]
        )
        if run.notes:
            lines.append("- Notes: " + "; ".join(run.notes))
        lines.append("")
    return "\n".join(lines)
