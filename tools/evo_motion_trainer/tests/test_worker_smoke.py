from __future__ import annotations

import importlib.util
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools.evo_motion_trainer.worker.checkpointing import CheckpointManifest, load_checkpoint_manifest, save_checkpoint_manifest
from tools.evo_motion_trainer.worker.benchmarks import parse_benchmark_report, run_m5_benchmark
from tools.evo_motion_trainer.worker.campaigns import campaign_plan
from tools.evo_motion_trainer.worker.envs.biped_env import (
    BipedEnvConfig,
    BipedMuJoCoEnv,
    VectorizedBipedMuJoCoEnv,
    run_minimal_mujoco_smoke,
)
from tools.evo_motion_trainer.worker.curriculum import sample_motion_command
from tools.evo_motion_trainer.worker.config import (
    movement_v2_stability_worker_config,
    movement_v2_worker_config,
    worker_config_from_workbench_settings,
)
from tools.evo_motion_trainer.worker.domain_randomization import DomainRandomizer
from tools.evo_motion_trainer.worker.envs.mujoco_model_builder import MuJoCoModelBuilder
from tools.evo_motion_trainer.worker.envs.terrain_generator import TerrainGenerator
from tools.evo_motion_trainer.worker.canonical_biped_config import load_canonical_biped_bridge
from tools.evo_motion_trainer.worker.hardware import detect_training_hardware_profile
from tools.evo_motion_trainer.worker.ipc.server import make_visualizer_frame_smoke, write_training_control
from tools.evo_motion_trainer.worker.main import _enrich_train_status, main
from tools.evo_motion_trainer.worker.policies.actor_critic import build_actor_critic
from tools.evo_motion_trainer.worker.policies.export_onnx import export_dummy_policy_bundle, validate_coreml_runtime_sidecar
from tools.evo_motion_trainer.worker.policies.policy_router import movement_policy_manifest, route_policy
from tools.evo_motion_trainer.worker.ppo import PPOConfig, PPOTrainer, RolloutBatch, compute_gae
from tools.evo_motion_trainer.worker.ppo_jax import PpoJaxConfig, run_ppo_jax_smoke
from tools.evo_motion_trainer.worker.profiling import capture_app_profile
from tools.evo_motion_trainer.worker.rewards.reward_terms import MotionRewardInputs, evaluate_motion_reward
from tools.evo_motion_trainer.worker.schemas import ACTION_OUTPUT_DIM, OBS_INPUT_DIM
from tools.evo_motion_trainer.worker.schemas.action_schema import CANONICAL_TRAINING_DOF_COUNT, validate_action_schema
from tools.evo_motion_trainer.worker.schemas.obs_schema import validate_observation_schema
from tools.evo_motion_trainer.worker.trainer import (
    AcceptanceGateConfig,
    TrainingRunController,
    _acceptance_gate_report,
    _acceptance_gate_with_stage_eval,
    promote_stage_checkpoint,
    train_status,
    write_training_command,
)


class WorkerSmokeTests(unittest.TestCase):
    def test_schemas_validate(self) -> None:
        validate_observation_schema()
        validate_action_schema()

    def test_placeholder_env_is_dependency_light(self) -> None:
        env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=False))
        obs = env.reset()
        next_obs, reward, terminated, info = env.step([0.0] * ACTION_OUTPUT_DIM)

        self.assertEqual(len(obs), OBS_INPUT_DIM)
        self.assertEqual(len(next_obs), OBS_INPUT_DIM)
        self.assertEqual(reward, 0.0)
        self.assertFalse(terminated)
        self.assertEqual(info["phase"], "placeholder")

    def test_motion_commands_cover_crouch_recovery_and_impulses_without_schema_drift(self) -> None:
        crouch_env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=False, curriculum_stage=4, random_seed=11))
        for _ in range(5):
            crouch_env.reset()
        crouch_context = crouch_env.episode_context()

        self.assertEqual(crouch_context["motion_command"]["stance"], "crouch")
        self.assertEqual(crouch_context["motion_command"]["stage_name"], "crouch_locomotion")
        self.assertLessEqual(abs(crouch_context["motion_command"]["desired_velocity"][0]), 1.2)
        self.assertEqual(crouch_context["recovery_grace_steps_remaining"], 0)

        recovery_env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=False, curriculum_stage=9, random_seed=13))
        for _ in range(10):
            recovery_env.reset()
        recovery_context = recovery_env.episode_context()

        self.assertEqual(recovery_context["motion_command"]["stance"], "recover")
        self.assertEqual(recovery_context["motion_command"]["command_flags"][2], 1.0)
        self.assertGreater(recovery_context["recovery_grace_steps_remaining"], 0)
        self.assertGreaterEqual(recovery_context["scheduled_impulse"]["magnitude"], 0.0)

        jump_env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=False, curriculum_stage=5, random_seed=17))
        for _ in range(6):
            jump_env.reset()
        jump_context = jump_env.episode_context()
        self.assertEqual(jump_context["motion_command"]["stage_name"], "jump_takeoff_landing")
        self.assertEqual(jump_context["motion_command"]["stance"], "airborne")
        self.assertEqual(jump_context["motion_command"]["command_flags"][0], 1.0)

        dive_env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=False, curriculum_stage=6, random_seed=19))
        for _ in range(7):
            dive_env.reset()
        dive_context = dive_env.episode_context()
        self.assertEqual(dive_context["motion_command"]["stage_name"], "dive_and_roll")
        self.assertEqual(dive_context["motion_command"]["stance"], "airborne")
        self.assertEqual(dive_context["motion_command"]["command_flags"][1], 1.0)

    def test_curriculum_samples_gamepad_style_motion_fields(self) -> None:
        import random

        command = sample_motion_command(2, random.Random(19))

        self.assertIn(command.speed_label, {"walk", "jog", "run"})
        self.assertGreaterEqual(command.speed_tier, 0.0)
        self.assertLessEqual(command.speed_tier, 1.0)
        self.assertAlmostEqual(command.facing_x * command.facing_x + command.facing_z * command.facing_z, 1.0, places=6)
        self.assertIsInstance(command.backpedal, bool)
        self.assertIsInstance(command.strafe, bool)

        jump = sample_motion_command(5, random.Random(23))
        dive = sample_motion_command(6, random.Random(29))
        self.assertTrue(jump.jump)
        self.assertEqual(jump.stance, "airborne")
        self.assertTrue(dive.dive)
        self.assertEqual(dive.stance, "airborne")

    def test_terrain_domain_randomization_feeds_height_slope_and_friction(self) -> None:
        randomizer = DomainRandomizer(seed=23)
        terrain_sample = randomizer.sample_terrain(stage_index=7)
        patch = TerrainGenerator(seed=29).outdoor_patch(
            terrain_sample,
            profile="outdoor_mixed",
            slope_scale=0.8,
            roughness_scale=0.9,
            obstacle_density=0.6,
            compliance=0.1,
        )
        impulse = randomizer.sample_impulse(max_magnitude=18.0, earliest_step=4, latest_step=12)

        self.assertEqual(len(patch.local_height_samples_3x3()), 9)
        self.assertGreaterEqual(patch.friction, 0.18)
        self.assertGreater(patch.slope_radians, 0.0)
        self.assertGreater(max(patch.local_height_samples_3x3()) - min(patch.local_height_samples_3x3()), 0.0)
        self.assertLessEqual(impulse.magnitude, 18.0)
        self.assertGreaterEqual(impulse.scheduled_step, 4)
        self.assertLessEqual(impulse.scheduled_step, 12)

    def test_movement_v2_preset_routes_all_movement_policy_families(self) -> None:
        config = movement_v2_worker_config()
        manifest = movement_policy_manifest()

        self.assertEqual(config.export.bundle_dir_name, "BipedMovementPolicy_v002")
        self.assertEqual(config.export.policy_type, "movement_policy_router")
        self.assertEqual(config.export.runtime_policy_kind, "pose_pd_intent")
        self.assertTrue(config.export.supports_batched_inference)
        self.assertTrue(config.export.supports_runtime_lod)
        self.assertFalse(config.export.requires_full_body_physics_runtime)
        self.assertEqual(config.export.max_runtime_bipeds_per_batch, 256)
        self.assertEqual(config.curriculum.level, 9)
        self.assertEqual(config.terrain.profile, "outdoor_mixed")
        self.assertEqual({policy["policy_id"] for policy in manifest["policies"]}, {
            "locomotion_policy",
            "crouch_policy",
            "jump_land_policy",
            "dive_roll_policy",
            "recovery_policy",
        })
        self.assertEqual(route_policy(stage=4, stance="crouch", command_flags=(0, 0, 0)).active_policy_id, "crouch_policy")
        self.assertEqual(route_policy(stage=5, stance="airborne", command_flags=(1, 0, 0)).active_policy_id, "jump_land_policy")
        self.assertEqual(route_policy(stage=6, stance="airborne", command_flags=(0, 1, 0)).active_policy_id, "dive_roll_policy")
        self.assertEqual(route_policy(stage=9, stance="recover", command_flags=(0, 0, 1)).active_policy_id, "recovery_policy")

    def test_movement_v2_stability_preset_narrows_to_eval_failure_stages(self) -> None:
        base = movement_v2_worker_config()
        config = movement_v2_stability_worker_config()
        weights = {term.name: term.weight for term in config.reward.terms}

        self.assertEqual(config.curriculum.level, 3)
        self.assertTrue(config.curriculum.auto_promote)
        self.assertFalse(config.curriculum.allow_get_up_recovery)
        self.assertEqual([stage.enabled for stage in config.curriculum.stages[:4]], [True, True, True, True])
        self.assertFalse(any(stage.enabled for stage in config.curriculum.stages[4:]))
        self.assertGreater(weights["uprightness"], {term.name: term.weight for term in base.reward.terms}["uprightness"])
        self.assertGreater(weights["survival"], 0.0)
        self.assertLess(weights["early_fall_penalty"], -1.0)
        self.assertLessEqual(config.terrain.slope, 0.28)
        self.assertLessEqual(config.terrain.roughness, 0.32)
        self.assertLessEqual(config.terrain.obstacle_density, 0.16)
        self.assertLessEqual(config.domain_randomization.mass_jitter, 0.04)

    def test_curriculum_fixed_stage_override_is_clamped_for_isolation_runs(self) -> None:
        config = worker_config_from_workbench_settings({"curriculum": {"level": 4, "fixedStage": 99}})

        self.assertEqual(config.curriculum.level, 4)
        self.assertEqual(config.curriculum.fixed_stage, 9)

    def test_hardware_profile_can_be_forced_to_m5_defaults(self) -> None:
        with patch.dict("os.environ", {"EVO_MOTION_HARDWARE_PROFILE": "m5_mbp"}, clear=False):
            profile = detect_training_hardware_profile()

        self.assertEqual(profile.profile_id, "m5_mbp")
        self.assertEqual(profile.preset_id, "m5_balanced")
        self.assertEqual(profile.recommended_rollout_steps, 2048)
        self.assertEqual(profile.recommended_minibatch_size, 2048)
        self.assertEqual(profile.recommended_additional_steps, 1_048_576)
        self.assertGreater(profile.recommended_frame_sample_interval, 8)
        self.assertEqual(profile.rollout_policy_mode, "cpu_rollout_policy")
        self.assertEqual(profile.recommended_parallel_envs, 256)
        self.assertEqual(profile.recommended_rollout_env_instances, 4)
        self.assertEqual(profile.recommended_rollout_step_workers, 2)
        self.assertEqual(profile.recommended_checkpoint_interval_updates, 2)
        self.assertIn("not_pytorch_training", profile.neural_engine_role)
        self.assertTrue(profile.to_dict()["capabilities"]["arm64_native_required"])
        self.assertTrue(profile.to_dict()["capabilities"]["neon_simd"])
        self.assertFalse(profile.to_dict()["capabilities"]["neural_engine_pytorch_training"])

    def test_hardware_profile_does_not_auto_promote_apple_silicon_to_m5(self) -> None:
        with patch.dict("os.environ", {}, clear=True), \
             patch("platform.machine", return_value="arm64"), \
             patch("platform.processor", return_value="arm"), \
             patch("platform.mac_ver", return_value=("15.5", ("", "", ""), "arm64")), \
             patch("tools.evo_motion_trainer.worker.hardware._darwin_brand_string", return_value=""):
            profile = detect_training_hardware_profile()

        self.assertEqual(profile.profile_id, "apple_silicon")
        self.assertEqual(profile.preset_id, "m1_m2_balanced")
        self.assertEqual(profile.recommended_parallel_envs, 128)
        self.assertGreaterEqual(profile.recommended_rollout_env_instances, 2)

    def test_hardware_profile_detects_m5_brand_when_available(self) -> None:
        with patch.dict("os.environ", {}, clear=True), \
             patch("platform.machine", return_value="arm64"), \
             patch("platform.processor", return_value="arm"), \
             patch("platform.mac_ver", return_value=("26.5", ("", "", ""), "arm64")), \
             patch("tools.evo_motion_trainer.worker.hardware._darwin_brand_string", return_value="Apple M5"):
            profile = detect_training_hardware_profile()

        self.assertEqual(profile.profile_id, "m5_mbp")
        self.assertEqual(profile.preset_id, "m5_balanced")

    def test_hardware_profile_supports_m5_throughput_preset(self) -> None:
        with patch.dict("os.environ", {"EVO_MOTION_HARDWARE_PRESET": "m5_throughput", "EVO_MOTION_HARDWARE_PROFILE": "m5_mbp"}, clear=False):
            profile = detect_training_hardware_profile()

        self.assertEqual(profile.profile_id, "m5_mbp")
        self.assertEqual(profile.preset_id, "m5_throughput")
        self.assertEqual(profile.recommended_rollout_steps, 4096)
        self.assertEqual(profile.recommended_minibatch_size, 4096)
        self.assertEqual(profile.recommended_parallel_envs, 1024)
        self.assertEqual(profile.recommended_rollout_env_instances, 8)
        self.assertEqual(profile.recommended_rollout_step_workers, 4)
        self.assertEqual(profile.recommended_checkpoint_interval_updates, 4)

    def test_hardware_profile_supports_m1_to_m5_generation_aliases(self) -> None:
        m1 = detect_training_hardware_profile("m1_pro")
        m4 = detect_training_hardware_profile("m4_max")
        m5 = detect_training_hardware_profile("apple_m5", "m5_throughput")

        self.assertEqual(m1.profile_id, "m1_m2_apple_silicon")
        self.assertEqual(m1.preset_id, "m1_m2_balanced")
        self.assertEqual(m4.profile_id, "m3_m4_apple_silicon")
        self.assertEqual(m4.preset_id, "m3_m4_balanced")
        self.assertEqual(m5.profile_id, "m5_mbp")
        self.assertEqual(m5.preset_id, "m5_throughput")
        self.assertFalse(m5.capabilities["neural_engine_pytorch_training"])

    def test_pythonfirst_m5_profile_uses_larger_rollout_without_overwriting_resume(self) -> None:
        from tools.evo_motion_trainer.scripts.pythonfirst_training_run import _profile_command

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"EVO_MOTION_HARDWARE_PROFILE": "m5_mbp"}, clear=False):
            run_dir = Path(tmp) / "run"
            resume = Path(tmp) / "best_stage_eval.pt"
            resume.write_bytes(b"checkpoint")
            resume.with_suffix(".json").write_text(json.dumps({"step": 1_831_936}), encoding="utf-8")

            command = _profile_command("movement-v2-stability", run_dir, ["--resume-from", str(resume)])

        self.assertEqual(command[0], "train-movement-v2-stability")
        self.assertIn("--resume-from", command)
        self.assertEqual(command[command.index("--resume-from") + 1], str(resume))
        self.assertEqual(command[command.index("--rollout-steps") + 1], "2048")
        self.assertEqual(command[command.index("--minibatch-size") + 1], "2048")
        self.assertEqual(command[command.index("--total-steps") + 1], str(1_831_936 + 1_048_576))
        self.assertEqual(command[command.index("--frame-sample-interval") + 1], "32")
        self.assertEqual(command[command.index("--status-interval-steps") + 1], "64")
        self.assertEqual(command[command.index("--checkpoint-interval-updates") + 1], "2")
        self.assertEqual(command[command.index("--rollout-policy-mode") + 1], "cpu_rollout_policy")
        self.assertEqual(command[command.index("--parallel-envs") + 1], "256")
        self.assertEqual(command[command.index("--rollout-env-instances") + 1], "4")
        self.assertEqual(command[command.index("--rollout-step-workers") + 1], "2")

    def test_benchmark_report_parser_preserves_recommendation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "m5_benchmark.json"
            report_path.write_text(
                json.dumps({
                    "schema_id": "evo_motion_apple_silicon_benchmark_v002",
                    "legacy_schema_id": "evo_motion_m5_benchmark_v001",
                    "recommendation": {
                        "rollout_backend": "batched_mujoco_cpu_rollout_plus_mps_update",
                        "rollout_policy_mode": "cpu_rollout_policy",
                    },
                }),
                encoding="utf-8",
            )

            report = parse_benchmark_report(report_path)

        self.assertEqual(report["recommendation"]["rollout_policy_mode"], "cpu_rollout_policy")

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
    def test_m5_benchmark_writes_non_promoting_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_m5_benchmark(out_dir=tmp, iterations=2, batch_size=1, include_mujoco=False)

            self.assertTrue(Path(report["report_path"]).exists())
            self.assertEqual(report["schema_id"], "evo_motion_apple_silicon_benchmark_v002")
            self.assertEqual(report["legacy_schema_id"], "evo_motion_m5_benchmark_v001")
            self.assertIn("mps_to_cpu_sync_probe_ms_median", report["measurements"])
            self.assertIn("recommended_rollout_env_instances", report["recommendation"])
            self.assertIn(report["recommendation"]["rollout_policy_mode"], {"cpu_rollout_policy", "mps_per_step", "auto"})

    def test_app_profile_summary_locks_vectorized_mps_gain_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            (run_dir / "frames").mkdir(parents=True)
            (run_dir / "status.json").write_text(json.dumps({
                "state": "running",
                "pid": 123,
                "global_step": 32768,
                "total_steps": 65536,
                "progress": 0.5,
                "update_index": 2,
                "updated_at": "2026-05-20T23:36:28+00:00",
            }), encoding="utf-8")
            (run_dir / "run_config.json").write_text(json.dumps({
                "rollout_steps": 4096,
                "rollout_env_instances": 8,
                "rollout_step_workers": 4,
                "effective_rollout_frames_per_update": 32768,
                "parallel_envs": 1024,
                "minibatch_size": 4096,
                "optimizer_device": "mps",
                "rollout_inference_device": "cpu",
            }), encoding="utf-8")
            metrics = [
                {
                    "time": "2026-05-20T23:36:00+00:00",
                    "global_step": 0,
                    "update_index": 1,
                    "device": "mps",
                    "rollout_frames": 32768,
                    "rollout_decision_steps": 4096,
                    "effective_parallel_envs": 8,
                },
                {
                    "time": "2026-05-20T23:36:16+00:00",
                    "global_step": 32768,
                    "update_index": 2,
                    "device": "mps",
                    "rollout_frames": 32768,
                    "rollout_decision_steps": 4096,
                    "effective_parallel_envs": 8,
                },
            ]
            (run_dir / "training_metrics.jsonl").write_text("\n".join(json.dumps(item) for item in metrics) + "\n", encoding="utf-8")
            (run_dir / "frames" / "latest_frame.json").write_text(json.dumps({
                "emitted_at": "2026-05-20T23:36:17+00:00",
                "global_step": 32768,
                "update_index": 2,
                "body_transforms": [
                    {"name": "pelvis", "position": [0, 0, 1.0]},
                    {"name": "head", "position": [0, 0, 1.45]},
                ],
                "contact_points": [{"position": [0, 0, 0], "normal": [0, 0, 1]}],
                "center_of_mass": [0, 0, 1.0],
                "terrain_grid": [[0, 0, 0]],
                "stance": "stand",
            }), encoding="utf-8")

            report = capture_app_profile(run_dir=run_dir, out_dir=Path(tmp) / "profiles")

            self.assertEqual(report["schema_id"], "evo_motion_app_profile_v001")
            self.assertTrue(Path(report["report_path"]).exists())
            self.assertTrue(report["performance_lock"]["passed"])
            self.assertEqual(report["performance_lock"]["rollout_gain_vs_single_env"], 8.0)
            self.assertEqual(report["live_throughput"]["frames_per_second"], 2048.0)
            self.assertTrue(report["frame_posture"]["upright"])

    def test_app_profile_cli_writes_readable_json_without_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "status.json").write_text("{}", encoding="utf-8")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(["app-profile", "--run-dir", str(run_dir), "--out", str(Path(tmp) / "profiles")])
            report = json.loads(stdout.getvalue())

            self.assertEqual(code, 0)
            self.assertEqual(report["schema_id"], "evo_motion_app_profile_v001")
            self.assertTrue(Path(report["report_path"]).exists())

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
    def test_ppo_collect_rollout_batches_vectorized_envs(self) -> None:
        import torch

        class TinyVectorEnv:
            is_vectorized = True

            def __init__(self) -> None:
                self.steps = 0

            def reset(self):
                return [[0.0] * OBS_INPUT_DIM for _ in range(3)]

            def step(self, actions):
                self.steps += 1
                self.assert_shape = len(actions)
                observations = [[float(self.steps) * 0.01 + env_index * 0.001] * OBS_INPUT_DIM for env_index in range(3)]
                rewards = [1.0, 0.5, 0.25]
                dones = [False, self.steps % 3 == 0, False]
                infos = [{"fallen": False, "env_index": env_index} for env_index in range(3)]
                return observations, rewards, dones, infos

        env = TinyVectorEnv()
        model = build_actor_critic(OBS_INPUT_DIM, ACTION_OUTPUT_DIM)
        trainer = PPOTrainer(PPOConfig(rollout_steps=4, minibatch_size=4))

        batch, _, metrics = trainer.collect_rollout(
            env,
            model,
            torch,
            torch.device("cpu"),
            env.reset(),
        )

        self.assertEqual(env.assert_shape, 3)
        self.assertEqual(tuple(batch.observations.shape), (12, OBS_INPUT_DIM))
        self.assertEqual(tuple(batch.actions.shape), (12, ACTION_OUTPUT_DIM))
        self.assertEqual(metrics["effective_parallel_envs"], 3.0)
        self.assertEqual(metrics["rollout_decision_steps"], 4.0)
        self.assertEqual(metrics["rollout_frames"], 12.0)

    def test_jax_batched_rollout_seam_is_dependency_light(self) -> None:
        metrics = run_ppo_jax_smoke(ppo_cfg=PpoJaxConfig(rollout_length=4))

        self.assertEqual(metrics.iteration, 1)
        self.assertGreater(metrics.last_rollout_hash, 0)
        self.assertIn(metrics.backend, {"numpy_stub", "brax", "mjx", "jax_analytic"})

    def test_jax_rollout_smoke_cli_is_dependency_light(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["jax-rollout-smoke", "--parallel-envs", "2", "--rollout-length", "3"])
        report = json.loads(stdout.getvalue())

        self.assertEqual(code, 0)
        self.assertEqual(report["schema_id"], "evo_motion_jax_mjx_rollout_smoke_v001")
        self.assertEqual(report["parallel_envs"], 2)
        self.assertGreater(report["deterministic_hash"], 0)

    def test_coreml_runtime_sidecar_is_optional_not_training(self) -> None:
        report = validate_coreml_runtime_sidecar(Path("missing_policy.onnx"), config=movement_v2_worker_config())

        self.assertEqual(report["schema_id"], "evo_motion_coreml_runtime_report_v001")
        self.assertIn("not_training", report["provider_role"])

    def test_campaign_plan_keeps_parkour_as_affordance_training(self) -> None:
        plan = campaign_plan()
        run_ids = {run["run_id"] for run in plan["runs"]}

        self.assertEqual(plan["schema_id"], "evo_motion_training_campaign_plan_v001")
        self.assertIn("M5 MacBook Pro", plan["developer_machine"])
        self.assertIn("movement_v2_base_full_humanoid", run_ids)
        self.assertIn("movement_v3_freerun_traverse", run_ids)
        self.assertIn("movement_v3_physics_recovery_marquee", run_ids)
        self.assertIn("movement_v4_runtime_distillation_lod", run_ids)
        self.assertIn("not a tactical/gameplay verb", plan["parkour_boundary"])
        contract = plan["marquee_feature_contract"]
        self.assertEqual(contract["schema_id"], "evo_motion_marquee_parkour_physics_contract_v001")
        self.assertIn("grenade_radial_impulse", contract["event_sources"])
        self.assertIn("recent_external_impulse_local", contract["physics_coupling"])
        self.assertTrue(any("foot sliding" in item for item in contract["naturalness_gates"]))
        self.assertTrue(any("grenade-scale blast" in item for item in contract["runtime_acceptance"]))
        freerun = next(run for run in plan["runs"] if run["run_id"] == "movement_v3_freerun_traverse")
        self.assertEqual(freerun["policy_bundle"], "BipedMovementPolicy_v003")
        self.assertTrue(any("gamepad-style speed" in item for item in freerun["acceptance"]))
        recovery = next(run for run in plan["runs"] if run["run_id"] == "movement_v3_physics_recovery_marquee")
        self.assertEqual(recovery["profile"], "movement-v3-physics-recovery")
        self.assertTrue(any("grenade-scale radial impulse" in item for item in recovery["acceptance"]))
        self.assertTrue(any("not animation-only" in item for item in recovery["prerequisites"]))

    def test_stage_eval_acceptance_overrides_rollout_fragment_length(self) -> None:
        gate = AcceptanceGateConfig(
            enabled=True,
            min_updates=1,
            max_approx_kl=0.25,
            max_clip_fraction=0.85,
            max_grad_norm=100.0,
            max_fall_rate=1.0,
            min_episode_length_mean=960.0,
            max_terminal_fall_rate=0.25,
        )
        rollout_report = _acceptance_gate_report(
            {
                "approx_kl": 0.01,
                "clip_fraction": 0.1,
                "grad_norm_max": 0.3,
                "fall_rate_latest": 0.0,
                "episode_length_mean": 128.0,
                "rollout_done_count": 0.0,
                "rollout_terminal_fall_count": 0.0,
            },
            gate,
            updates_seen=8,
        )
        self.assertFalse(rollout_report["passed"])

        final_report = _acceptance_gate_with_stage_eval(
            rollout_report,
            gate,
            {
                "passed": True,
                "stages": [
                    {
                        "stage": 0,
                        "episodes": 4,
                        "length_mean": 1080.0,
                        "fall_rate": 0.0,
                        "terminal_fall_count": 0,
                    }
                ],
            },
        )

        self.assertTrue(final_report["passed"])
        self.assertEqual(final_report["checks"]["episode_length_mean_min"]["source"], "deterministic_stage_eval")
        self.assertEqual(final_report["stage_eval_summary"]["min_length_mean"], 1080.0)

    def test_promote_stage_checkpoint_uses_existing_passed_stage_eval_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            checkpoint = run_dir / "checkpoints" / "latest.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            checkpoint.with_suffix(".json").write_text("{\"step\": 128}\n", encoding="utf-8")
            (run_dir / "stage_eval_report.json").write_text(json.dumps({
                "passed": True,
                "checkpoint": str(checkpoint),
                "stages": [
                    {
                        "stage": 0,
                        "episodes": 4,
                        "length_mean": 1080.0,
                        "return_mean": 7937.0,
                        "fall_rate": 0.0,
                        "terminal_fall_count": 0,
                        "immediate_collapse_count": 0,
                    }
                ],
            }), encoding="utf-8")

            report = promote_stage_checkpoint(run_dir=run_dir, stages=[0], episodes_per_stage=4, candidate_limit=24)

            promoted = run_dir / "checkpoints" / "best_stage_eval.pt"
            self.assertTrue(promoted.exists())
            self.assertEqual(promoted.read_bytes(), b"checkpoint")
            self.assertTrue(report["promoted_passed"])
            self.assertEqual(report["candidate_count"], 1)
            self.assertEqual(report["evaluated"][0]["source"], "existing_stage_eval_report")

    def test_fixed_stage_outdoor_terrain_context_is_dependency_light(self) -> None:
        config = movement_v2_worker_config()
        env = BipedMuJoCoEnv(BipedEnvConfig(
            require_mujoco=False,
            fixed_curriculum_stage=3,
            domain_randomization=config.domain_randomization,
            terrain=config.terrain,
        ))

        env.reset()
        context = env.episode_context()

        self.assertEqual(context["curriculum_stage"], 3)
        self.assertEqual(context["terrain"]["profile"], "outdoor_mixed")
        self.assertGreater(context["terrain"]["slope"], 0.0)
        self.assertEqual(len(context["terrain"]["height_samples"]), 9)

    def test_recovery_reward_does_not_treat_fallen_getup_as_immediate_failure(self) -> None:
        recovery_terms = evaluate_motion_reward(
            MotionRewardInputs(
                commanded_forward_mps=0.0,
                commanded_strafe_mps=0.0,
                actual_forward_mps=0.0,
                actual_strafe_mps=0.0,
                facing_alignment=0.8,
                uprightness=0.2,
                pelvis_height=0.28,
                desired_stance="recover",
                contact_count=1,
                effort=0.0,
                fallen=True,
                get_up_requested=True,
                recovery_grace_active=True,
            )
        )
        failed_terms = evaluate_motion_reward(
            MotionRewardInputs(
                commanded_forward_mps=0.0,
                commanded_strafe_mps=0.0,
                actual_forward_mps=0.0,
                actual_strafe_mps=0.0,
                facing_alignment=0.8,
                uprightness=0.2,
                pelvis_height=0.28,
                desired_stance="stand",
                contact_count=1,
                effort=0.0,
                fallen=True,
                get_up_requested=False,
                recovery_grace_active=False,
            )
        )

        self.assertGreater(recovery_terms["falling_penalty"], failed_terms["falling_penalty"])
        self.assertGreater(recovery_terms["recovering_after_impulse"], 0.0)

    def test_minimal_mujoco_xml_has_smoke_actuators(self) -> None:
        builder = MuJoCoModelBuilder()
        xml = builder.build_minimal_biped_xml()

        self.assertIn("<mujoco model=\"evo_motion_canonical_human_biped_v2_legacy_smoke\">", xml)
        self.assertIn("left_hip_pitch_pd", xml)
        self.assertIn("<position", xml)
        self.assertEqual(len(builder.minimal_biped_hash()), 64)

    def test_full_humanoid_mujoco_xml_is_default_readiness_target(self) -> None:
        builder = MuJoCoModelBuilder()
        bridge = load_canonical_biped_bridge()
        xml = builder.build_biped_xml(bridge)
        controls = builder.build_policy_controls(bridge)

        self.assertIn("<mujoco model=\"evo_motion_canonical_human_biped_v2_full_humanoid\">", xml)
        self.assertEqual(len(controls), CANONICAL_TRAINING_DOF_COUNT)
        self.assertEqual(len(controls), bridge.data["training_manifest"]["training_dof_count"])
        self.assertIn("l_upper_leg_flexion_pd", xml)
        self.assertIn("r_lower_arm_flexion_pd", xml)
        self.assertIn("left_forefoot_contact", xml)
        self.assertIn("right_palm_contact", xml)
        self.assertEqual(len(builder.biped_hash(bridge)), 64)

    def test_canonical_biped_bridge_loads_runtime_asset(self) -> None:
        bridge = load_canonical_biped_bridge()

        self.assertEqual(bridge.schema_id, "neural_biped_training_manifest_v001")
        self.assertEqual(bridge.skeleton_id, "canonical_human_biped_v2")
        self.assertEqual(bridge.asset_uri, "procedural://neural-biped/canonical-human-v2")
        self.assertEqual(len(bridge.sha256), 64)
        self.assertEqual(len(bridge.policy_control_map), 7)
        self.assertEqual(bridge.joint_by_name("l_upper_leg")["parent"], "pelvis")
        self.assertGreater(len(MuJoCoModelBuilder().build_policy_controls(bridge)), len(bridge.policy_control_map))

    @unittest.skipIf(importlib.util.find_spec("mujoco") is None, "MuJoCo is not installed")
    def test_mujoco_smoke_steps_when_dependency_exists(self) -> None:
        report = run_minimal_mujoco_smoke(require_mujoco=True)

        self.assertTrue(report["available"])
        self.assertEqual(report["observation_dim"], OBS_INPUT_DIM)
        self.assertEqual(report["model"]["model_detail"], "full_humanoid")
        self.assertEqual(report["model"]["actuator_count"], CANONICAL_TRAINING_DOF_COUNT)

    @unittest.skipIf(importlib.util.find_spec("mujoco") is None, "MuJoCo is not installed")
    def test_visualizer_frame_contains_full_body_payload(self) -> None:
        report = make_visualizer_frame_smoke()
        frame = report["frame"]

        self.assertTrue(report["passed"])
        self.assertEqual(frame["schema_id"], "evo_motion_visualizer_frame_v001")
        self.assertGreaterEqual(report["body_count"], 60)
        self.assertGreaterEqual(report["segment_count"], 50)
        self.assertIn("center_of_mass", frame)
        self.assertIn("contact_points", frame)

    def test_cli_dependency_light_smoke_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                code = main(["smoke", "--out", tmp])

            self.assertEqual(code, 0)
            self.assertTrue((Path(tmp) / "smoke_report.json").exists())

    def test_training_control_and_status_artifacts_are_dependency_light(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "frames").mkdir()
            (run_dir / "status.json").write_text(
                json.dumps({"schema_id": "evo_motion_train_status_v002", "state": "running", "global_step": 7}),
                encoding="utf-8",
            )
            (run_dir / "frames" / "latest_frame.json").write_text(
                json.dumps({"schema_id": "evo_motion_training_rollout_frame_v001", "global_step": 7, "body_transforms": [1], "contact_points": []}),
                encoding="utf-8",
            )

            command = write_training_command(run_dir, "pause")
            status = train_status(run_dir)

            self.assertEqual(command["command"], "pause")
            self.assertEqual(status["status"]["state"], "running")
            self.assertEqual(status["control"]["command"], "pause")
            self.assertEqual(status["latest_frame"]["global_step"], 7)

    def test_train_status_ignores_partial_metric_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "frames").mkdir()
            (run_dir / "training_metrics.jsonl").write_text(
                json.dumps({"schema_id": "evo_motion_training_metrics_v001", "update_index": 4})
                + "\n"
                + '{"schema_id": "evo_motion_training_metrics_v001",',
                encoding="utf-8",
            )
            (run_dir / "status.json").write_text("{", encoding="utf-8")

            status = train_status(run_dir)

            self.assertEqual(status["latest_metric"]["update_index"], 4)
            self.assertIsNone(status["status"])

    def test_enriched_status_clears_stale_terminal_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "pid").write_text("999999\n", encoding="utf-8")
            (run_dir / "exit_code").write_text("1\n", encoding="utf-8")
            (run_dir / "train_report.json").write_text(
                json.dumps({"schema_id": "evo_motion_train_report_v002", "state": "completed", "passed": False}),
                encoding="utf-8",
            )

            status = _enrich_train_status({"status": {"state": "running"}}, run_dir)

            self.assertEqual(status["state"], "completed")
            self.assertIsNone(status["pid"])
            self.assertEqual(status["stale_pid"], 999999)
            self.assertFalse(status["process"]["running"])

    def test_live_training_controls_apply_impulse_reset_and_reward(self) -> None:
        class FakeEnv:
            def __init__(self) -> None:
                self.impulses: list[dict[str, object]] = []
                self.reward_weights: dict[str, float] = {}

            def inject_impulse(self, vector=None, magnitude=None):  # type: ignore[no-untyped-def]
                applied = {"vector": vector, "magnitude": magnitude}
                self.impulses.append(applied)
                return applied

            def set_reward_weights(self, weights):  # type: ignore[no-untyped-def]
                self.reward_weights.update({str(key): float(value) for key, value in weights.items()})
                return dict(self.reward_weights)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            controller = TrainingRunController(run_dir, total_steps=32)
            controller.initialize({"schema_id": "test"})
            env = FakeEnv()

            impulse_report = write_training_control(
                run_dir,
                "impulse",
                payload={"vector": [0.0, 0.0, 1.0], "magnitude": 12.0},
            )
            self.assertTrue(impulse_report["applies_in_current_trainer"])
            self.assertIsNone(controller.handle_control(global_step=1, update_index=1, env=env))
            self.assertEqual(env.impulses[-1]["magnitude"], 12.0)

            reward_report = write_training_control(
                run_dir,
                "reward",
                payload={"weights": {"commanded_velocity_tracking": 1.7}},
            )
            self.assertTrue(reward_report["applies_in_current_trainer"])
            self.assertIsNone(controller.handle_control(global_step=2, update_index=1, env=env))
            self.assertAlmostEqual(env.reward_weights["commanded_velocity_tracking"], 1.7)

            reset_report = write_training_control(run_dir, "reset", payload={"note": "test reset"})
            self.assertTrue(reset_report["applies_in_current_trainer"])
            self.assertEqual(controller.handle_control(global_step=3, update_index=1, env=env), "reset")

    def test_checkpoint_manifest_roundtrips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint_manifest.json"
            save_checkpoint_manifest(
                path,
                CheckpointManifest(step=12, files={"checkpoint": "latest.pt"}, metrics={"reward": 1.5}),
            )

            loaded = load_checkpoint_manifest(path)

            self.assertEqual(loaded.step, 12)
            self.assertEqual(loaded.files["checkpoint"], "latest.pt")
            self.assertAlmostEqual(loaded.metrics["reward"], 1.5)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
    def test_gae_returns_match_expected_shape(self) -> None:
        import torch

        rewards = torch.tensor([1.0, 1.0, 1.0])
        values = torch.tensor([0.5, 0.5, 0.5])
        dones = torch.tensor([0.0, 0.0, 1.0])

        advantages, returns = compute_gae(
            rewards,
            values,
            dones,
            torch.tensor(0.0),
            gamma=0.99,
            gae_lambda=0.95,
        )

        self.assertEqual(tuple(advantages.shape), (3,))
        self.assertEqual(tuple(returns.shape), (3,))
        self.assertGreater(float(returns[0]), float(returns[-1]))

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
    def test_gae_matches_discounted_returns_when_values_are_zero(self) -> None:
        import torch

        rewards = torch.tensor([1.0, 2.0, 3.0])
        values = torch.zeros(3)
        dones = torch.tensor([0.0, 0.0, 1.0])

        advantages, returns = compute_gae(
            rewards,
            values,
            dones,
            torch.tensor(0.0),
            gamma=1.0,
            gae_lambda=1.0,
        )

        expected = torch.tensor([6.0, 5.0, 3.0])
        self.assertTrue(torch.allclose(advantages, expected))
        self.assertTrue(torch.allclose(returns, expected))

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
    def test_bounded_action_log_prob_roundtrips_through_evaluate_actions(self) -> None:
        import torch

        torch.manual_seed(41)
        model = build_actor_critic(
            input_dim=5,
            output_dim=3,
            hidden_dim=8,
            actor_layers=(8,),
            critic_layers=(8,),
        )
        observations = torch.randn((7, 5), dtype=torch.float32)

        actions, log_probs, values = model.act(observations)
        evaluated_log_probs, entropy, evaluated_values = model.evaluate_actions(observations, actions)

        self.assertEqual(tuple(actions.shape), (7, 3))
        self.assertTrue(bool(torch.all(actions <= 1.0)))
        self.assertTrue(bool(torch.all(actions >= -1.0)))
        self.assertTrue(torch.all(torch.isfinite(log_probs)))
        self.assertTrue(torch.allclose(log_probs, evaluated_log_probs, atol=1.0e-5, rtol=1.0e-5))
        self.assertEqual(tuple(values.shape), (7,))
        self.assertEqual(tuple(evaluated_values.shape), (7,))
        self.assertEqual(tuple(entropy.shape), (7,))

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
    def test_collect_rollout_uses_separate_rollout_policy(self) -> None:
        import torch

        class TinyEnv:
            def __init__(self) -> None:
                self.step_count = 0

            def reset(self) -> list[float]:
                self.step_count = 0
                return [0.0, 0.0, 0.0, 0.0]

            def step(self, action: list[float]) -> tuple[list[float], float, bool, dict[str, bool]]:
                self.step_count += 1
                return (
                    [0.1 * self.step_count, *action[:3]],
                    1.0,
                    self.step_count >= 3,
                    {"fallen": False},
                )

        class CountingPolicy(torch.nn.Module):
            def __init__(self, base: torch.nn.Module) -> None:
                super().__init__()
                self.base = base
                self.output_dim = base.output_dim
                self.act_calls = 0
                self.forward_calls = 0

            def act(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                self.act_calls += 1
                return self.base.act(observation, deterministic=True)

            def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                self.forward_calls += 1
                return self.base(observation)

        torch.manual_seed(59)
        training_model = build_actor_critic(input_dim=4, output_dim=3, hidden_dim=8, actor_layers=(8,), critic_layers=(8,))
        rollout_policy = CountingPolicy(
            build_actor_critic(input_dim=4, output_dim=3, hidden_dim=8, actor_layers=(8,), critic_layers=(8,))
        )
        trainer = PPOTrainer(PPOConfig(rollout_steps=5, minibatch_size=5, epochs=1))

        batch, observation, metrics = trainer.collect_rollout(
            TinyEnv(),
            training_model,
            torch,
            torch.device("cpu"),
            [0.0, 0.0, 0.0, 0.0],
            rollout_model=rollout_policy,
            rollout_device=torch.device("cpu"),
        )

        self.assertEqual(tuple(batch.observations.shape), (5, 4))
        self.assertEqual(tuple(batch.actions.shape), (5, 3))
        self.assertEqual(rollout_policy.act_calls, 5)
        self.assertEqual(rollout_policy.forward_calls, 1)
        self.assertEqual(len(observation), 4)
        self.assertEqual(metrics["rollout_frames"], 5.0)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
    def test_ppo_update_reports_sanity_metrics_for_tiny_batch(self) -> None:
        import torch

        torch.manual_seed(53)
        model = build_actor_critic(
            input_dim=6,
            output_dim=2,
            hidden_dim=8,
            actor_layers=(8,),
            critic_layers=(8,),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
        observations = torch.randn((8, 6), dtype=torch.float32)
        with torch.no_grad():
            actions, log_probs, values = model.act(observations)
        rewards = torch.linspace(0.0, 0.7, steps=8)
        dones = torch.zeros(8)
        advantages, returns = compute_gae(
            rewards,
            values.detach(),
            dones,
            torch.tensor(0.0),
            gamma=0.95,
            gae_lambda=0.90,
        )
        batch = RolloutBatch(
            observations=observations,
            actions=actions.detach(),
            log_probs=log_probs.detach(),
            rewards=rewards,
            dones=dones,
            values=values.detach(),
            advantages=advantages.detach(),
            returns=returns.detach(),
        )

        metrics = PPOTrainer(
            PPOConfig(
                rollout_steps=8,
                minibatch_size=4,
                epochs=2,
                clip_epsilon=0.2,
            )
        ).update(model, optimizer, torch, batch)

        for key in ("approx_kl", "clip_fraction", "grad_norm", "grad_norm_max", "policy_loss", "value_loss"):
            self.assertIn(key, metrics)
            self.assertTrue(math.isfinite(metrics[key]))
        self.assertGreaterEqual(metrics["clip_fraction"], 0.0)
        self.assertLessEqual(metrics["clip_fraction"], 1.0)

    @unittest.skipIf(
        importlib.util.find_spec("torch") is None or importlib.util.find_spec("onnx") is None,
        "PyTorch/ONNX export dependencies are not installed",
    )
    def test_export_bundle_contains_canonical_biped_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = export_dummy_policy_bundle(tmp, validate=False)
            policy_json = json.loads((Path(tmp) / "policy.json").read_text(encoding="utf-8"))
            joint_map = json.loads((Path(tmp) / "joint_map.json").read_text(encoding="utf-8"))

            self.assertTrue(result.policy_path.exists())
            self.assertTrue((Path(tmp) / "canonical_biped_config.json").exists())
            self.assertTrue((Path(tmp) / "canonical_biped_config_hash.json").exists())
            legacy_config_sidecars = [
                path
                for path in Path(tmp).glob("*_config*.json")
                if "biped" in path.name and not path.name.startswith("canonical_biped_")
            ]
            self.assertEqual(legacy_config_sidecars, [])
            self.assertEqual(policy_json["canonical_biped_skeleton_id"], "canonical_human_biped_v2")
            self.assertEqual(policy_json["canonical_biped_asset_uri"], "procedural://neural-biped/canonical-human-v2")
            self.assertEqual(len(policy_json["canonical_biped_config_sha256"]), 64)
            unexpected_biped_keys = [
                key
                for key in policy_json.keys()
                if "biped" in key and not (key.startswith("canonical_biped") or key == "max_runtime_bipeds_per_batch")
            ]
            self.assertEqual(unexpected_biped_keys, [])
            self.assertEqual(policy_json["runtime_policy_kind"], "pose_pd_intent")
            self.assertTrue(policy_json["supports_batched_inference"])
            self.assertTrue(policy_json["supports_runtime_lod"])
            self.assertFalse(policy_json["requires_full_body_physics_runtime"])
            self.assertEqual(joint_map["runtime_mapping"]["left_upper_leg"]["source_joint"], "l_upper_leg")
            self.assertIn("runtime_mapping", joint_map)
            self.assertIn("dof_runtime_mapping", joint_map)


if __name__ == "__main__":
    unittest.main()
