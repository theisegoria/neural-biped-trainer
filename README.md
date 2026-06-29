# Neural Biped Trainer

`tools/evo_motion_trainer` contains the offline neural physics animation
training pipeline for general humanoid and biped animation experiments. The
standalone public repository keeps this internal path so Python module imports
such as `tools.evo_motion_trainer.worker.main` work the same way in the native
app, scripts, and tests.

The intended user experience is a native macOS 26 workbench:
`Neural Biped Trainer.app`. The Python worker in this directory is the backend for
training, validation, policy export, CI checks, and future IPC. It is not the
primary designer interface.

## Stack

- Python 3.11 or newer.
- PyTorch for actor-critic training and ONNX export.
- PyTorch MPS for local Apple Silicon GPU acceleration when available.
- MuJoCo native Python bindings for physics simulation.
- NumPy for data handling.
- ONNX Runtime for exported-policy validation.

PyTorch does not train on the Apple Neural Engine. Core ML or ANE-backed
inference can be explored later after actor export, but the default training
path is Python + PyTorch + MuJoCo.

## Apple Silicon Optimization Contract

Neural Biped Trainer is Apple Silicon native only. The training split is:

- MuJoCo rollout: CPU-backed real physics, batched across a conservative number
  of live env instances.
- Observation/reward packing: arm64 CPU path intended for NEON/Accelerate-style
  vectorization as hot loops move out of Python.
- PPO actor/critic updates: PyTorch MPS.
- ANE/Core ML: optional runtime inference sidecar after actor export, never a
  PyTorch PPO training device.
- Metal: native workbench viewport and future measured compute kernels.

Hardware profiles cover M1/M2, M3/M4, and M5 families. `parallel_envs` remains
the long-term target batch width for vector/GPU backends; `rollout_env_instances`
is the real MuJoCo env count used by the accepted CPU rollout path. M5 throughput
currently recommends 1024 target batch envs, 8 real MuJoCo env instances, and 4
rollout step workers. Benchmark before raising those real env-instance counts.

Use the benchmark before promoting a faster preset:

```sh
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main m5-benchmark --hardware-profile m5_mbp --hardware-preset m5_throughput --out runs/neural_biped/benchmarks --iterations 5 --batch-size 32
```

The report is non-promoting and records CPU env-step time, vector packing time,
CPU policy inference, MPS policy inference, MPS update time, and MPS-to-CPU sync
cost. A fast run should keep rollout inference CPU-local unless the measured MPS
policy path beats CPU even after sync cost.

The native app's Profile action writes the agent-readable summary
`runs/neural_biped/profiles/latest_app_profile.json` with schema
`evo_motion_app_profile_v001`. The same report is available from the worker:

```sh
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main app-profile --run-dir runs/neural_biped/latest --out runs/neural_biped/profiles --benchmark --hardware-profile m5_mbp --hardware-preset m5_throughput
```

That summary locks in the live training throughput window, MPS selection,
effective parallel env count, rollout frames/update, rollout gain versus
single-env stepping, frame posture, and the latest Apple Silicon benchmark
measurements so perf wins can be diffed across commits.

## Commands

Run commands from the repository root.

```sh
tools/evo_motion_trainer/scripts/bootstrap_worker_env.sh
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main doctor --require-mps
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main write-schemas --out /tmp/evo_motion_schemas
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main write-biped-config --out /tmp/canonical_human_biped_v2.json
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main write-mujoco-model --out /tmp/evo_motion_biped.xml
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main mujoco-smoke --require
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main frame-smoke
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main stream-frames --host 127.0.0.1 --port 49251 --hz 30
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main campaign-plan --format markdown
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main train --run-dir runs/neural_biped/manual --total-steps 8192 --export-at-end
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main train-movement-v2 --run-dir runs/neural_biped/movement_v2 --total-steps 65536 --eval-stages-at-end
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main train-status --run-dir runs/neural_biped/manual
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main eval --checkpoint runs/neural_biped/manual/checkpoints/latest.pt --episodes 3
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main eval-stages --checkpoint runs/neural_biped/movement_v2/checkpoints/latest.pt --movement-v2
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main export --run-dir runs/neural_biped/manual --out runs/neural_biped/manual/BipedLocomotionPolicy_v001 --validate
```

`doctor --require-mps` is the local training gate. It must pass before real
training starts unless a developer intentionally passes `--allow-cpu` to a
worker command for unit tests or emergency diagnosis. ONNX export and
validation run on CPU for compatibility; PPO rollout collection and actor/critic
updates train tensors on `mps` when the gate passes.

On the current macOS 26 Apple Silicon training host, MPS-required long runs
should be launched with Python inline. The native workbench uses `python -c`
import mode; terminal launches should use the same shape rather than
`python script.py`, which can make MPS report unavailable on this machine:

```sh
.venv/evo_motion_py311/bin/python - <<'PY'
from tools.evo_motion_trainer.scripts.pythonfirst_training_run import main
raise SystemExit(main([
    "--run-id", "movement-v2-stageN-<date>",
    "movement-v2-stability",
    "--resume-from", "runs/neural_biped/<previous-run>/checkpoints/best_stage_eval.pt",
    "--acceptance-gate",
    "--eval-stages-at-end",
]))
PY
```

The worker still writes the normal `status.json`, `training_metrics.jsonl`,
checkpoint, export, and `frames/latest_frame.json` artifacts for the native
workbench to monitor.

For gated long runs, deterministic `stage_eval_report.json` is the authority for
full-episode survival checks such as mean episode length and terminal-fall rate.
Rollout metrics still guard optimizer health (`approx_kl`, clip fraction, and
gradient norm), but a short rollout fragment should not fail a checkpoint that
passes deterministic full-episode eval.

Compatibility proof commands remain available:

```sh
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main smoke --out /tmp/evo_motion_smoke
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main train-smoke --mujoco --out /tmp/evo_motion_train_smoke.json
.venv/evo_motion_py311/bin/python -m tools.evo_motion_trainer.worker.main export-dummy --out /tmp/BipedLocomotionPolicy_v001 --validate
```

`train-smoke` runs one tiny actor-critic optimization step and then exits. It is
a dependency/proof helper; `train` is the PPO rollout path.

`campaign-plan` prints the staged long-running movement campaign: Movement v2
baseline/stability, crouch/recovery focus, Movement v3 outdoor affordances,
jump/drop/roll, vault/mantle, free-run traversal, upper-body overlay compensation,
and Movement v4 runtime distillation. Parkour is treated as learned traversal
over terrain affordances, not as a planner host action.

`requirements-worker.txt` and `constraints-worker.txt` define the optional
Python worker environment. They install dependencies from package indexes only;
no binary packages are vendored into the repository.

## Current Biped Contract

The default MuJoCo model is the full canonical humanoid generated from the
canonical biped bridge, not the old compact placeholder. The bridge is stored at
`canonical_biped/canonical_human_biped_v2.json`.

- Training manifest schema: `neural_biped_training_manifest_v001`.
- Full policy control map: 97 canonical training DOFs.
- Observation schema: `evo_motion_biped_obs_v002`, `input_dim = 442`.
- Action schema: `evo_motion_biped_pd_action_v002`, `output_dim = 145`.
- Action model: PD target offsets plus stiffness, damping, pelvis lean, foot
  placement, recovery intent, and partial-body blend controls.

`write-mujoco-model` and `mujoco-smoke --require` exercise this full humanoid
path. The compact seven-control model remains available only as the explicit
`legacy_smoke` compatibility detail for old smoke tests.

`frame-smoke` builds one visualizer payload from the full humanoid. `stream-frames`
serves live `evo_motion_visualizer_frame_v001` packets over localhost TCP using
a 4-byte big-endian length prefix followed by JSON. Frames contain body
transforms, body segments, contact points, COM, desired velocity, impulse vector,
terrain grid samples, reward terms, active policy, episode ID, and timestep.

## Long-Running Training Runs

The worker can be launched as a detached run with a stable run folder, PID file,
log, and export location. This is the path we will use when a real training job
needs to keep running while the GUI or terminal is closed.

```sh
tools/evo_motion_trainer/scripts/start_training_run.sh train --total-steps 8192 --rollout-steps 256 --export-at-end
tools/evo_motion_trainer/scripts/start_training_run.sh movement-v2 --total-steps 65536 --rollout-steps 512
tools/evo_motion_trainer/scripts/training_status.sh
tools/evo_motion_trainer/scripts/export_latest_policy.sh
```

Run artifacts are written under `runs/neural_biped/<timestamp>/`, with
`runs/neural_biped/latest` pointing at the newest run. A run folder contains
`worker.log`, `command.txt`, `training_config.json`, `training_metrics.jsonl`,
`mujoco_model.xml`, `mujoco_model_hash.json`,
`canonical_biped_config.json`,
`canonical_biped_config_hash.json`, `checkpoints/`, and an exported
`BipedLocomotionPolicy_v001/` bundle when export succeeds.

The trainer's biped source of truth is the checked-in canonical humanoid bridge
at `tools/evo_motion_trainer/canonical_biped/canonical_human_biped_v2.json`. The
Python worker builds the MuJoCo training model from that bridge, records its
hash in run artifacts, and exports the same bridge into every policy bundle.

The launcher defaults to a launchd-submitted worker so long jobs keep running
after the terminal/app closes. The generated runner removes its launchd label at
the end of a successful job so short smokes do not respawn. Set
`EVO_MOTION_LAUNCH_METHOD=nohup` only for local diagnosis outside the Codex
desktop environment.

Set `EVO_MOTION_EXPORT_AT_END=1` before `start_training_run.sh train ...` to
export from the completed training run even when the worker command itself was
not passed `--export-at-end`.

## Native macOS Workbench

The SwiftUI + MetalKit workbench lives in `macos/` and targets macOS 26 through
Xcode:

```sh
cd tools/evo_motion_trainer/macos
xcodegen generate
open EvoMotionTrainer.xcodeproj
xcodebuild -project EvoMotionTrainer.xcodeproj -scheme EvoMotionTrainer -configuration Debug -destination "platform=macOS" build
```

The app shell is intentionally native first: left-side body/PD/terrain/reward/
curriculum/randomization/hyperparameter controls, a central `MTKView` debug
renderer, right-side run metrics, and a bottom timeline/action strip. The
current build reads the full canonical biped bridge, shows readiness checks, and
keeps Start Training behind an explicit full-humanoid readiness gate. Once that
gate is enabled, Start Training launches the same detached worker used by the
headless scripts, and status/export controls use the same run folder contract.
The toolbar Profile action captures a non-promoting Apple Silicon benchmark and
updates the right-side profiler panel from the stable `latest_app_profile.json`
contract; do not replace this with log-only profiling because Codex needs the
JSON file to prove concrete perf deltas.
The Xcode target includes `Resources/Assets.xcassets/AppIcon.appiconset` as the
compiled `AppIcon` for `Neural Biped Trainer.app`; keep the asset catalog in sync
with `project.yml` so regenerating the project preserves the standalone app
icon.
The current renderer consumes the lightweight MuJoCo frame stream and draws the
full canonical body as opaque, shaded Metal capsules with contact, COM, desired
velocity, and impulse overlays. It also renders the live support surface and
terrain samples with a small world-space lighting model: ambient, key, fill,
rim, and terrain-normal shading are computed before projection so the biped and
what it is standing on stay legible as the camera orbits. A binary frame payload
can replace JSON later if the live stream becomes bandwidth-bound; training
rollout frames can reuse the same frame schema when the trainer loop starts
publishing live rollout state.

From the repository root, `./script/build_and_run.sh` builds the Xcode project
and launches the app bundle. Use `./script/build_and_run.sh --build-only` for a
non-launching compile check. The helper writes DerivedData to the system temp
directory by default to avoid macOS file-provider extended attributes on the
generated app bundle; override with `EVO_MOTION_XCODE_DERIVED_DATA` if needed.

## Package Layout

```text
macos/
    EvoMotionTrainer.xcodeproj/
    Package.swift
    project.yml
    Resources/Assets.xcassets/
    Sources/EvoMotionTrainer/
    Support/EvoMotionTrainerInfo.plist
worker/
    main.py
    config.py
    checkpointing.py
    trainer.py
    ppo.py
    curriculum.py
    domain_randomization.py
    envs/
    ipc/
    policies/
    rewards/
    schemas/
```

The Movement v2 campaign is the next real training slice. It keeps the router
rule-based and trains the actor against modular movement families:
`locomotion_policy`, `crouch_policy`, `jump_land_policy`, `dive_roll_policy`,
and `recovery_policy`. Outdoor terrain is first-class in this preset: slope,
roughness, friction/material variation, and small step/ledge samples are driven
from the workbench terrain panel and written into run metadata, visualizer
frames, observations, and per-stage eval reports.

reach, tool-use, load shifts, load handoffs, and contact remain deterministic procedural/IK/
physics overlays in v1. Later Movement v2+ runs should add synthetic recoil,
carried-load shift, load shift/load handoff/contact pose constraints, and overlay state to
the observations so the lower body learns to compensate without taking over
designer-owned host actions.

## Policy Bundle

Export writes:

```text
BipedLocomotionPolicy_v001/
    policy.onnx
    policy.json
    obs_schema.json
    action_schema.json
    joint_map.json
    canonical_biped_config.json
    canonical_biped_config_hash.json
    normalization_stats.json
    training_config.json
    reward_config.json
    curriculum_config.json
    validation_report.json
```

Movement v2 exports the same contract under `BipedMovementPolicy_v002/` and
adds `policy_router.json` plus `terrain_config.json` sidecars. `export_latest_policy.sh`
detects the run metadata and exports to the v2 bundle name when appropriate.

The actor is exported to ONNX. The critic is training-only and is not exported.
Host runtimes consume `policy.onnx` and the JSON sidecars; they never depend on
Python.

## Runtime Boundary

Utility AI chooses planner commands. Neural policies execute physical movement
for those commands. Procedural upper-body overlays remain designer-controlled for
reaching, tool-use, load shifts, contact, load handoffs, hand IK, recoil, and telegraphs.

If ONNX Runtime is unavailable, a bundle fails validation, or inference output
is invalid, the host integration should fall back to a safe controller and log a
warning.

The runtime contract is deliberately cheaper than the training simulator. The
worker trains against full MuJoCo contact/PD dynamics, but exported policies are
actor-only ONNX networks that produce pose/PD intent. A host engine can batch
ONNX inference over many bipeds, tick policies at a tiered rate instead of
render Hz, cache/interpolate intent between policy ticks, and promote
active-ragdoll physics only for near-field characters, impacts, falls, recovery,
or debugging.
Policy bundle metadata records this as `runtime_policy_kind=pose_pd_intent`,
`supports_batched_inference=true`, `supports_runtime_lod=true`, and
`requires_full_body_physics_runtime=false`.
