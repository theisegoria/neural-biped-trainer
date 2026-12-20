# Neural Biped Studio — roadmap

Written 2026-12-07 from a build of the repository as cloned (commit `61cc870`) and two read-only audits (app and
worker). Findings marked *unverified* were read from code by an audit agent and have not been reproduced by a test yet;
Phase 0 reproduces each one before fixing it.

## Original prototype audit (2026-12-07)

It builds and its tests pass (44 Python, 6 Swift), and a worker environment with MPS is set up. But it is a
prototype in three ways:

- **The trainer probably does not produce a usable policy.** A hidden balance assist pushes and re-orients the pelvis
  on every step in training and in evaluation, and the exported policy doesn't have it. 48 of the 145 action
  dimensions do nothing. Timeouts are treated as falls. There is no observation normalisation. With the default single
  environment, the episode appears never to reset (*unverified*). Most domain-randomisation ranges are never applied.
- **Throughput is low.** At most 8 environments, stepped by Python threads, with Python lists on the hot path.
  MuJoCo's batched `rollout` is installed and unused. The Brax/JAX and Core ML paths are stubs.
- **The app is a shell.** The viewport is a 2D drawing with no depth buffer, anti-aliasing or colour management.
  Several controls never reach the worker (body, PD gains, policy picker, timeline scrubber). Every button blocks the
  main thread on a Python subprocess. There are no charts, run history, settings, menus or saved state. Launched from
  Finder it would treat its own bundle as the repository. The build script copies `.build` into the bundle (139 MB of
  a 148 MB app).

## Progress (2026-12-07)

The original audit above describes the Python prototype this started from. Since then, on `main`:

- **Native core, in Swift:** character description and MJCF builder, MuJoCo environment, PPO on MPSGraph, the
  training run with its supervisor, checkpoints, curriculum and control and viewer sockets, the evaluation suite,
  and Core ML and ONNX export. Built-in characters are in `CharacterRegistry` (the standard humanoid and four
  variants, plus the reference humanoid).
- **Realism, all opt-in:** natural-gait reward terms with a gait phase clock and muscle-like actuation
  (`BipedEnvironmentConfiguration.natural`), a realistic humanoid (rolling feet, shoe contact, self-collision, soft
  joint limits), and naturalness metrics with human reference bands in evaluation. The reference numbers were
  entered from memory and are *unverified*; nothing has been trained with these settings yet.
- **The app:** sidebar of projects and runs, a RealityKit stage with floating glass controls, an inspector (setup,
  training charts and run health, evaluation, export), a training queue, settings and menus. It was inspected in
  the running app in light and dark with a demo library (`neural-biped demo --library`), and the stage, sidebar,
  toolbar, run health and evaluation tab were reworked from that.
- **Interface sounds:** eleven ElevenLabs cues are in `Resources/Sounds` with their provenance. They were chosen by
  measurement and have *not been auditioned*.

- **Training is judged as it runs:** `neural-biped train` builds a `CurriculumEvaluator` for the run, which maps
  each curriculum stage to the suite stages that gate it (`--suite`, `--no-evaluator`). The supervisor's lowered
  learning-rate ceiling now recovers after a healthy stretch.

**Found and fixed in 90-second smoke runs (2026-12-07):**

- *The learning rate fell to its floor.* It was adjusted after every minibatch on that minibatch's KL. KL measures
  how far the policy has moved since the rollout, so it is zero at the start of every update: the rate rose 1.5× on
  each of the first few minibatches whatever its level, overshot, and the update stopped early (3 to 7 of 20
  minibatches used, mean KL near 0.018 against a 0.01 target). The rate is now held for a whole update and judged
  once, on the last minibatch's KL. In the same 90-second run with 64 environments: KL 0.007 to 0.010, every
  minibatch used, and the training reward per step reaches 1.67 where it reached 1.30.
- *The supervisor stopped healthy small runs.* "Return collapsed" compared single updates, whose return is a mean
  over a few episodes, with the best single update. One lucky update was enough to roll back three times and stop
  the run after 25 to 30 seconds. The best and starting levels are now medians of three updates, and a fall must also
  be three standard deviations outside the usual change between updates.

**Bugs found by an audit of the training code and by further smoke runs, and fixed (2026-12-07):**

- *A promotion to the final stage was undone.* The first whole-suite scores were compared with the previous
  stage's perfect score on its own scenarios, read as a regression, and the run rolled back to the earlier stage
  until the supervisor stopped it. The whole-suite best is now tracked on its own, and a rollback to `best` is
  taken only when `best` is from the current stage.
- *The assist could not come down.* With an evaluator it was lowered only by the unassisted evaluation score, which
  stays at zero while the policy leans on a full assist; without one it dropped from start to end in a single
  update. It now comes down one step in twenty each time an update's episodes meet the stage's training thresholds,
  in both modes.
- *Every environment hit its time limit on the same step,* so the learner saw no episode starts for a whole episode
  and then all of them at once. Training environments now spread the first time limits evenly; those cut-offs are
  left out of the episode statistics.
- *Collapse was judged on the wrong number.* The mean return of the few episodes that ended in an update depends on
  whether they were falls or time limits. Collapse is now judged on reward per step over all samples, must be a real
  share of the best level, and starts a new baseline ten updates after any environment restart (a rollback or stage
  change puts every environment in the same phase, and the swing that follows had the supervisor rolling back in a
  loop).
- *Every learning-rate change rebuilt the trainer,* restarting all episodes and recompiling the graph (the cause of
  the throughput warnings every 10 to 15 updates). The ceiling now changes in place.
- *Rollbacks pushed the learning rate below its configured minimum,* further each time. The minimum now holds.
- *Lowering a ceiling already at its minimum* repeated a no-op and marked every later checkpoint unhealthy. It is now
  reported once.
- *A paused run showed as "Interrupted"* in the app after 20 seconds, because its status was written once. It is now
  kept fresh; an evaluating run is given ten minutes.
- *Resuming a run started with `--no-evaluator` added an evaluator.* The choice is now saved in `run.json`.
- The throughput watch now compares collection speed only; the update's time depends on how many minibatches ran.

After these, 90-second runs with and without the evaluator run to their budget with no supervisor stop.

**Further fixes from 90-second experiments (2026-12-07):**

- *The balance assist made this humanoid worse.* The built-in humanoid stands unaided before any training. With
  the assist on, 90 seconds of training cut unassisted survival from 10 s to about 2 s in every scenario (three
  runs); with it off, survival stayed at 7 to 10 s (the runs share a seed, so this is one comparison, not several).
  A run with an evaluator now checks before its first update whether the untrained policy manages the first stage
  unaided (it passes, or survives 75% of every scenario); if so the assist is left off for the whole run and the
  run says so. Characters that cannot stay up at first still get it. Runs without an evaluator are unchanged.
- *Stepping back was judged on the new stage's scenarios.* A policy promoted on standing scored 20% in the walking
  stage, because it could not walk yet, and was sent back. Stepping back is now judged on the scenarios the policy
  was promoted on.
- *The learning-rate floor was binding.* At 1e-5 the KL per update climbed to 0.018 and the supervisor intervened.
  The default minimum is now 1e-6. The explanation given at the time (the output layer growing) was wrong; the cause
  was found later the same day and is described below.
- *The KL that sets the learning rate was measured on the mirrored samples too (found and fixed 2026-12-07).* A
  mirrored sample's action was drawn from the mirror image of the policy, not from the policy at the mirrored
  observation, so the KL estimator on those rows is inflated by about 1 + d² per action dimension, where d is how
  far the policy is from mirror-symmetric there, in standard deviations. The untrained policy is symmetric (d ≈ 0.1),
  but after a few hundred updates d was 1 to 1.9 for every joint. At the end of a 90-second run the mirrored rows'
  KL was 0.0093 against 0.0005 on the collected rows, the rate rule read the sum, and the rate went from 3e-4 to
  2.3e-6 while the policy barely moved. Measured from the run's checkpoints: with the rate pinned at 1e-12 the KL is
  exactly 0 (so the CPU rollout and the GPU update agree), and from the late checkpoint at a pinned 2.3e-6 it was
  0.006 with or without fresh optimiser moments. The KL and clip fraction are now measured on the collected rows
  only (`Minibatch.onPolicyRows`); the mirrored rows still count in the losses.
- *Mirrored samples' ratios exploded once the rate held (found and fixed 2026-12-07).* With the rate no longer
  collapsing, mirrored rows reached probability ratios of 10¹⁰ within one update (the collected rows stayed within
  e^±1). The clipped surrogate does not bound the pull of a sample with a negative advantage, so a single such row
  took over its minibatch's norm-clipped step: gradient norms reached 363 times their recent median and the
  supervisor rolled the run back. The policy loss is now dual-clipped (Ye et al., 2020; c = 3) and the log-ratio is
  capped at 20, beyond which no sample passes a gradient. In the same 90-second run: no supervisor action, no
  gradient-norm spike (worst 2 times the median), the rate settles at 1.8e-5 to 2.6e-5, and the velocity-tracking
  reward per step over updates 400 to 499 is 0.565 against 0.523 before the two fixes. One seed each.
- Interventions are trimmed on resume like the metrics, the ceiling-recovery streak is saved in checkpoints, and
  the app has plain-word labels for the signal names the trainer writes.

- *Starting exploration noise for character runs is now a log-std of -1.2* (0.3 in normalised action; it was -0.5).
  Over 90 seconds: at -0.5 unaided standing was lost and regained during the walking stage; at -1.2 the policy stood
  for the full 10 s at every evaluation and survived every walking scenario; at -2.0 the learning rate fell to its
  floor and the supervisor intervened. One seed each.

With these, a default 90-second run ends in the assisted-walking stage with no supervisor action; the policy stands
for 10 s and survives the 8 s walking scenarios, without yet tracking the commanded speed.

**Training research.** The [30-minute seed-0 baseline](BASELINE.md) follows up the short runs above and records the next experiments.

- The log-std collapse rule is absolute (3 nats below the start) and may false-alarm on a precise late policy
  (suspected from reading the code, not reproduced).
- The starting log-std (-1.2) and the 1e-6 rate floor were chosen while the KL was mismeasured; they have not been
  re-checked since the fix.
- The policy drifts far from mirror-symmetric despite the mirrored samples (d of 1 to 1.9 standard deviations per
  joint after 500 updates). The alpha.5 `MirrorDynamicsTests` check the mirrored next state against the physics. Policy asymmetry during learning remains a separate measurement.
- Now that the policy changes faster, both runs after the KL fix once failed the standing check during the walking
  stage and stepped back a stage (once each in 90 seconds); the run before the fix, which barely changed, did not.
- One dry run aborted inside MPSGraph ("multi-device variable handling"); it has not recurred and the cause is
  unknown.

**The figure on the stage is a body, not capsules (2026-12-07).** The stage is told only body names, collision
shapes and poses. From the first pose it now works out the skeleton (each body's parent is the body whose bone its
joint is nearest), lays anatomical volumes over the collision shapes (tapered limbs, muscle masses, a trunk, a head,
hands and feet, all sized from the character's own shapes), blends them into one implicit surface, meshes it
(surface nets, 6 mm cells; 12 mm in debug builds) and binds each vertex to the bodies near it. Each frame the mesh
is re-posed on the CPU. A body whose name is not recognised keeps its collision shapes inside the same surface, and
a character whose bodies cannot be read as one tree is drawn as shapes, as before. The selected body's collision
shapes glow through the skin. Checked in offscreen renders and in the running app on the built-in humanoid; the
other built-in characters have not been looked at. The forms are an artist's simplification, not measured anatomy:
the hands are mittens and the head has no face.

**A modelled human body for human-shaped characters (2026-12-07).** The owner chose a real base mesh over more
sculpting, with male and female both available. The realistic bodies of Blender Studio's Human Base Meshes bundle
(CC0) are exported by `Scripts/export-bodies.py` with joints from the bundle's face sets and Blender's automatic
weights, and stored in `Resources/Bodies` (1.4 MB each, provenance in `PROVENANCE.md`). At run time
(`StageBodyFit`) the character's skeleton is turned into the body's pose, and each part of the body is mapped onto
the character: the trunk so the hip joints and shoulders land on the character's, the limbs stretched to its bone
lengths and limb thickness, the feet to its heels, toes and soles, the head kept in shape with its crown at the top
of the character's head. The body then moves with the character's bodies like the generated one. Settings > Viewport
chooses Male (the default), Female or the generated body. A character without a pelvis, chest, head and both arms
and legs, or one whose sides cannot be read (the reference humanoid, which faces along another axis), gets the
generated body. Checked by test on all six built-in characters (height and soles match the collision shapes to a
few millimetres on the five that fit), in offscreen renders of the humanoid, and in the running app with a demo
recording. The same work found that the skeleton reader refused any header that includes MuJoCo's world body, which
the training stream and evaluation recordings both do, so those runs were drawn as shapes; bodies without shapes are
now left out of the skeleton.

**Compute benchmark, GPU and Neural Engine stages run (2026-12-07, M5, 4 + 6 cores, humanoid, 256×256 network).**
Another job was using two to three cores throughout, so the absolute numbers are low and vary by up to 40% between
runs; the ordering did not change between three runs.

- *Rollout inference stays on the CPU.* Accelerate takes 0.05 ms for 64 environments and 0.8 ms for 1,024, against
  about 1 ms and 10 to 20 ms for the physics of the same step. Core ML on the Neural Engine (Float16) takes 0.1 to
  0.8 ms a batch, so it is not faster even before its cost of loading new weights: 180 to 420 ms after every
  update, against 0.15 ms on the CPU. With that charged once per 24-step rollout the Neural Engine collects 3,400
  samples a second at 64 environments and 32,000 at 1,024, against 64,000 and 51,000 for the CPU. Core ML on the GPU
  is slower than both.
- *Physics is the bottleneck, and the efficiency cores help.* All ten cores collect 64,000 to 87,000 samples a second
  at 64 environments against 40,000 to 55,000 on the four performance cores. In a training run: 64,100 against
  52,200.
- *The GPU update* takes 2 to 14 ms for a 384-row minibatch (the spread is the other job's GPU use).
- `neural-biped benchmark --save` stores the recommendation as this Mac's hardware preset
  (`~/Library/Application Support/Neural Biped Studio/hardware-preset.json`). A new run with default settings takes
  its thread count from it; `--threads` overrides it. The environment count is not applied, since it sets the batch
  size. The default batch is 1,024 environments (24,576 samples an update) since 14 December 2026; the comparison
  with 64 is in the [baseline report](BASELINE.md#batch-size-14-december-2026). No preset has been saved on the development Mac yet: it should come from a benchmark on a quiet machine.

**Current priorities** (December 2026). The [baseline report](BASELINE.md) holds the evidence, including the retention timeline. The tools for the trials are ready (`Scripts/walk-trials.py`, `compare-trials.py`, `run-timeline.py`). Training runs wait for the owner's go-ahead. In order:
1. Matched control and recovery pairs, seeds 0 and 1, all from one helper build.
2. One-variable arms against that control, each on both seeds: narrower tracking, a held promotion, exploration, the natural-gait preset (still to be evaluated on the realistic humanoid too) and imitation.
3. Structural changes only if no arm reaches the walking gate. Reference-state initialisation is in the code and off by default. A configuration becomes the default only after it wins on both seeds and is confirmed on a third.
4. In the app: experiment results in the library, retention signals in the Training inspector, and queuing a matched pair from Studio. The open points of the December keyboard and accessibility review are in the changelog's known limits.

## What it becomes

**Neural Biped Studio**: a macOS 27 app, in the family of Neural Cloth Studio and Neural Texture Studio, that trains
physics-based locomotion policies for humanoid characters on a Mac and exports them for game engines. Train, watch it
learn in a real 3D viewport, evaluate against a fixed test suite, compare runs, export ONNX and Core ML.

## Decisions

1. **Training core: native Swift** (owner, 2026-12-07). No Python in the product. MuJoCo's C library does the physics;
   the networks, PPO and export are Swift. The Python worker stays in the repository only as a reference until the
   native trainer matches it, then it is deleted.
2. **Optimise around Apple silicon** (owner, 2026-12-07): the Neural Engine, and the neural accelerators in the M5 and
   M6 GPU cores. See "Compute plan" below.
3. **Name and identity** — open. Recommended: product "Neural Biped Studio", bundle id
   `io.github.theisegoria.neuralbipedstudio`, repository renamed to `neural-biped-studio`, a licence added (the
   repository has none; Cloth Studio is Apache 2.0).
4. **Viewport technology** — RealityKit through `RealityView`, with a matching offscreen renderer for recorded policies.
5. **Scope: more complex bipeds too** (owner, 2026-12-07). The trainer is not tied to the canonical humanoid. The
   core is written against a character description, and fast, self-correcting training has to hold up as the
   character gets harder: more joints, fingers and toes, tails or wings, digitigrade legs, heavy or lopsided
   proportions. The canonical humanoid is the first test character, not the only one.

## Native core

Measured on the dev M5 (2026-12-07) with a throwaway Swift program linking `libmujoco` 3.17 and the project's own
97-actuator humanoid model: **6,400 physics steps/s on one thread, 28,500 with 10 threads and 60 environments**
(24,600 with 4 threads, so the performance cores do most of it). At two physics steps per control step that is about
14,000 control steps/s before policy and observation cost: 100 million samples in roughly two hours. The Python
worker's rate was not measured; its ceiling is 8 environments on Python threads.

- **Physics:** MuJoCo (Apache 2.0) as the one third-party dependency, built from source into an arm64 XCFramework and
  wrapped by a small `CMuJoCo` module. Environments are stepped in Swift across a thread pool sized to the performance
  cores; observation and reward packing is written against raw `mjData` buffers with Accelerate, no per-step
  allocation.
- **Model:** the canonical biped JSON is turned into MJCF in Swift (port of `mujoco_model_builder.py`, 576 lines).
- **Learning:** actor and critic as MPSGraph graphs with Adam, in the pattern of `NeuralClothTrainer`. PPO, GAE,
  normalisers and the rollout buffer in Swift.
- **Formats:** checkpoints in a deterministic binary format with a JSON header (as Cloth Studio's models). Export
  writes Core ML and ONNX directly from Swift; both are small protobuf writers for an MLP, with a parity check against
  the trainer's own forward pass.
- **Process model:** training runs in a separate helper process (the `neural-biped` CLI), so a run survives closing
  the window and a crash in physics cannot take the app down. The app talks to it over XPC or a local socket with
  typed messages; frames arrive as binary.

## Compute plan for Apple silicon

What is settled by the platform, and what will be decided by benchmark:

- **The Neural Engine runs inference only.** Core ML and Core AI (new in macOS 27) can place a model on it; there is
  no public API to train on it. So the ANE's roles are: (a) policy inference during rollouts, batched over all
  environments each control tick; (b) evaluation runs; (c) the exported policy, validated on the ANE in 16-bit
  floats, since that is how a shipped game would run it.
- **Rollout inference is a three-way race**, decided per chip by a built-in benchmark: Accelerate/BNNS on the CPU,
  MPSGraph on the GPU, Core ML on the ANE. For a 64-row batch through a small MLP the CPU may win because it has no
  dispatch cost; the ANE's advantage grows with batch and network size. If the ANE wins it also frees the
  performance cores for physics, which is the real bottleneck, so the benchmark measures whole-loop samples per
  second, not inference in isolation. Using the ANE mid-training means recompiling the policy after each update;
  that cost is part of the measurement.
- **Updates run on the GPU** through MPSGraph. That is the public route to the GPU's neural accelerators on M5 and
  M6; whether MPSGraph, MLX or Metal 4 tensor operations use them best for this workload is *not established* and is
  a Phase 1 benchmark, not an assumption.
- **Physics stays on the CPU**, on the performance cores, with efficiency cores left for the app and the encoder.
- **Unified memory:** rollout buffers are shared CPU/GPU storage, so nothing is copied between collection and update.
- **Hardware presets** per chip family are generated by the benchmark and stored, not hard-coded. Budgets respect
  24 GB shared memory and one heavy job at a time.

## Fast, self-correcting training

Owner, 2026-12-07: training should be as fast as possible, and should catch errors quickly and adjust, so a finished
result arrives sooner. The measure is **time to a policy that passes evaluation**, not samples per second: a run that
fails at hour three and is restarted by hand is the slowest run there is. Three layers, all in the native core:

**1. Fail in seconds, not hours (before the run).**
- A dry run before every training job, as Cloth Studio does: build the model, step every environment, run one full
  update at tiny scale, export and re-import the policy, and check shapes, finiteness and determinism. Any
  configuration error surfaces here.
- A configuration check that rejects settings known to fail (a reward weight on a term that doesn't exist, a
  curriculum stage that can't be reached, a batch that doesn't fit in memory) with the reason and the fix.
- A physics check on the model: it stands under a zero action, joints are within limits, no initial penetration.

**2. Catch divergence as it starts, and recover without a person (during the run).**
- A supervisor watches every update for: non-finite losses, gradients or weights; KL beyond its bound; value loss
  or gradient norm exploding; policy standard deviation collapsing or saturating; actions pinned at their limits;
  physics instability (MuJoCo warnings, velocities beyond bounds); return or episode length falling off a cliff;
  samples per second dropping (thermal or memory pressure).
- Each signal has a graded response: skip the bad minibatch; stop the epoch early (KL); lower the learning rate;
  **roll back to the last healthy checkpoint** with a smaller step and a fresh optimiser state; reset an unstable
  environment without poisoning the batch. Every intervention is logged with its cause and shown in the app.
- Healthy checkpoints are kept on a short rolling window so a rollback costs minutes. Checkpoints are written
  atomically and a run resumes exactly (weights, optimiser, normalisers, curriculum, random state) after a crash,
  a quit or a restart.
- A run that cannot be recovered stops itself early with a diagnosis, instead of spending its budget.

**3. Spend samples where they teach the most (throughout).**
- The learning rate adapts to measured KL instead of following a fixed schedule.
- The curriculum advances on measured competence (evaluation, assist off), and steps back when a stage regresses,
  instead of following a clock.
- Environments are reset into states the policy fails from, and into reference poses once imitation exists, so time
  isn't spent re-walking what already works.
- Mirror symmetry of the humanoid doubles the data per sample.
- Evaluation runs concurrently on idle cores or the Neural Engine, so the best checkpoint is known continuously and
  the run **stops as soon as it passes**, not at a fixed step count.
- Optional, later: several short runs with different seeds or settings in the queue, with the weakest stopped early
  and their budget given to the strongest.

**Robust results.** The finished policy is held to a robustness suite, not only nominal walking: pushes of graded
size, friction and mass outside the training range, uneven ground, observation noise and action delay. The export is
refused or flagged if it fails, and the report ships in the bundle.

**More complex bipeds.** All of the above has to work without hand-tuning per character:
- Nothing in the core assumes 97 joints or a 442-value observation. Observation and action layouts, reward terms
  (feet, pelvis, upright axis), mirror symmetry and termination are derived from the character description, and the
  dry run reports what it derived.
- Defaults scale with the character: network width, batch size, environment count, PD gains and action scale from
  joint count, masses and inertias, so a 150-joint character starts from sane settings instead of the humanoid's.
- The physics check does more work: it finds a stable standing pose, flags joints whose limits or strength make
  standing impossible, and estimates physics cost per step so the time budget is honest before the run.
- Harder characters lean on the curriculum: more balance assist at first, annealed on competence; fingers and other
  non-locomotion joints can start locked or driven by a simple controller and be released in stages.
- The supervisor's thresholds are relative (to running statistics), not constants tuned on the humanoid.
- A small zoo of test characters (canonical humanoid, a heavy long-armed one, a digitigrade one, a high-joint-count
  one with hands) runs the same fixed-seed benchmark, so a speed-up on one that breaks another is caught.

Each mechanism has to earn its place: Phase 1 records time-to-pass with and without it on fixed seeds.

## Phases

Phases 1 and 2–4 touch disjoint code (core and app) and can run in parallel once Phase 0 fixes the contracts.

### Phase 0 — Foundation

- New house layout at the repository root: `Sources/NeuralBipedKit` (physics, environment, training, formats),
  `Sources/NeuralBipedStudio` (app), `Sources/neural-biped` (CLI and training helper), `Vendor/MuJoCo` (build script
  and XCFramework), `Tests/`, `UITests/`, `Scripts/`, `docs/`, `project.yml`. Deployment target macOS 27, Swift 6.
- The Python tree moves to `Reference/` unchanged, with its tests, as the behaviour to match.
- MuJoCo XCFramework from source, pinned by version and checksum; `CMuJoCo` module; model builder port with a test
  that the generated MJCF matches the Python builder's output.
- Environment port with golden tests against the Python environment: same state and action in, same observation and
  reward out, for the parts being kept. The audit's defects are *not* ported: each gets a failing test in the
  reference first (to confirm it is real), then the native version is written correctly (auto-reset, truncation
  versus termination, impulse axis, no silent reward names).
- **A corrected humanoid.** Porting the Python model builder showed that the reference humanoid itself is wrong
  (reported by the port, matched for now so the golden test holds, *not yet reproduced independently*): total mass
  121.9 kg against a declared 78 kg (segment masses double-counted); the axis conversion is a reflection, so the
  "flexion" hinges, knees included, bend sideways; heel and forefoot contact boxes are swapped; the pelvis hinges act
  against a 1 g root body; a gain floor lifts finger and jaw gains from 8 to 55; left and right hand bones differ.
  No policy trained on it would transfer to a real character. A `canonicalHumanoid` v3 is built natively: correct
  axes and handedness, masses from a standard anthropometric table summing to the declared total, symmetric by
  construction, gains scaled by joint, and a test that it stands and that every hinge bends the way its name says.
  The reference-matching build stays only as the golden test's subject.
- Versioned schemas with golden files for status, metrics, frames, checkpoints and the export bundle.
- CI: build, Swift tests, reference pytest.

### Phase 1 — A trainer that learns

- Native PPO: 97-dimensional action (the joint targets that are applied), tanh-Gaussian head, GAE with bootstrap on
  truncation, running observation and reward normalisation baked into the exported graph, learning-rate schedule, KL
  early stop, value normalisation, full seeding.
- Observations in the root frame; constants and episode-clock inputs removed.
- Balance assist as an explicit curriculum aid that anneals to zero; evaluation and acceptance always with it off.
- Rewards: add action-rate, foot-slip, joint-limit and feet-air-time terms; drop the double-support bonus.
- Domain randomisation applied to the model (mass, motor strength, gains, friction). Terrain as a height field that
  follows the character.
- The compute benchmark from the plan above, and the presets it generates.
- The dry run, the supervisor with rollback, exact resume, competence-based curriculum, adaptive learning rate and
  stop-on-pass from "Fast, self-correcting training". Fault-injection tests prove each recovery path: a forced NaN,
  a forced KL spike, a killed process, an unstable environment.
- A deterministic evaluation suite (fixed seeds, per-stage survival, velocity tracking, energy) that gates promotion.
- **Exit:** the humanoid walks and turns on flat ground with assist off, reproducibly from a seed, with wall-clock
  time and samples per second recorded.

### Phase 2 — App architecture

- In `NeuralBipedKit`: a run library (every run on disk, not only `latest`), a project format for saved
  configurations, and a client for the training helper.
- The client is an actor: nothing waits on the main thread, the helper outlives the window, errors are typed and
  kept, and one long-lived channel carries every command.
- Frames as a compact binary stream with reconnect; the app interpolates to display rate. Rollouts recorded so the
  timeline can scrub and replay.
- `@Observable` models split by concern (library, active run, viewport, settings) so a frame update redraws only the
  viewport.
- Behavioural tests with a fake helper; the string-matching tests are deleted.

### Phase 3 — Interface redesign

One window, built from system structure so Liquid Glass, toolbar grouping and sidebar behaviour come from the system:

- **Sidebar:** projects and their runs, with state (training, finished, failed), best score and duration. Search, and
  comparison of selected runs.
- **Stage:** the 3D viewport fills the detail area on an always-dark backdrop that extends under the sidebar and
  inspector. Floating glass controls sit over it: transport and scrubber, camera (orbit, pan, zoom, follow), overlay
  toggles (contacts, centre of mass, target velocity, forces, terrain).
- **Inspector**, in four tabs: *Setup* (task, rewards, terrain, curriculum, randomisation, optimiser; numeric entry,
  reset to default, only controls that do something), *Training* (live charts: return, episode length, losses, reward
  terms, steps per second, time remaining), *Evaluation* (suite results per stage, pass or fail against the gate),
  *Export* (ONNX and Core ML, validation report, destination).
- **Run health:** a status item on the stage and a section in *Training* showing the supervisor's state in plain
  words (healthy, adjusted, rolled back, stopped), the list of interventions with their causes, time to pass so far,
  and a pre-flight sheet that shows the dry run's checks before a long run starts.
- **Toolbar:** Train / Pause / Stop as the primary group, then Evaluate, Export, Queue, Inspector. Every item is also
  a menu command with a shortcut. Controls are enabled by run state.
- **Other scenes:** Training Queue window; Settings (hardware preset and benchmark, viewport, notifications). No
  environment setup: the app is self-contained.
- **Interface sounds**, generated with ElevenLabs (owner, 2026-12-07) and shipped as `.caf` files with a
  `PROVENANCE.md`, on the same service as Cloth Studio's `AppSounds` (preloaded players, a Sounds setting that
  follows the system preference, a silent fake for tests). Cues: training started, training complete, training
  failed, evaluation passed, evaluation failed, supervisor intervened (a quiet tick for an adjustment, a distinct
  cue for a rollback), queue complete, export complete, import, error. One sound family with Cloth and Texture
  Studio; short, quiet, and never on a per-update event.
- Shared `Theme` tokens (spacing, radii, chart colours, motion) matching Cloth Studio; light and dark for the chrome;
  Reduce Motion, Reduce Transparency, VoiceOver labels; completion notifications.

### Phase 4 — Viewport

- Real 3D: capsule and box bodies from the model, shadows, ground and terrain mesh, depth and anti-aliasing.
- Colour-managed, adapting to the window's screen: SDR on the Studio Display, extended range only where the display
  has headroom.
- Follow camera, ghost of the reference motion, side-by-side checkpoints, perturbation by dragging a body.
- Screenshot and video capture of the viewport.

### Phase 5 — Studio features

- Checkpoint browser with per-checkpoint evaluation; promote, compare, resume from any.
- Run comparison: overlaid charts and a configuration diff.
- Training queue with per-job overrides.
- Export panel showing where the policy runs (CPU, GPU, Neural Engine) and its measured latency on each.
- A small Swift runtime and one engine sample (Unreal or Godot) that drives a character from an exported bundle.
- `neural-biped` CLI: `benchmark`, `train`, `evaluate`, `export`, `inspect`.

### Phase 6 — Custom characters and motion imitation

- Character import: a skinned rig from glTF or USD, or MJCF directly. The app proposes collision shapes, joint
  limits, masses and actuator strengths, and the user corrects them in the viewport before training.
- Import reference motion (glTF and BVH), retarget onto the character's skeleton, preview in the viewport.
- Tracking rewards with reference-state initialisation (DeepMimic), then an adversarial motion prior (AMP) for style
  without frame-exact tracking.
- A small bundled motion set with clear licensing, so the app trains something good-looking out of the box.

### Phase 7 — Release

- Hardened runtime, Developer ID signing, DMG, notarisation. The bundle holds the app, the helper and the MuJoCo
  framework; `Reference/` is deleted once the native trainer has passed Phase 1's exit.
- README, documentation, a UI screenshot tour as a test, sample project, changelog, licence and notices.
- Rename the GitHub repository and publish.

## Risks

- **Learning quality is research, not engineering.** Phase 1's exit may take several iterations; imitation (Phase 6)
  is the most reliable route to natural motion and can be pulled forward if pure reward shaping stalls.
- **The native port is a rewrite of about 9,000 lines of Python**, and the Python trainer is not a trustworthy
  oracle for learning quality, only for mechanics (model, observation layout, export contract). Golden tests cover
  the mechanics; learning quality is judged by the evaluation suite alone.
- **No autodiff framework.** MPSGraph differentiates the networks, but anything outside the graph (advantage
  estimation, normalisers) is hand-written and needs its own numerical tests.
- **The ANE may not help rollouts** for networks this small. The plan measures it and uses it where it wins; it is
  certain to be used for evaluation and for validating the exported policy.
- **Memory and thermals** on a 24 GB machine limit environment count; the benchmark sets the presets.
