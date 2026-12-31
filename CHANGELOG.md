# Release notes

## Unreleased

### New

- Japanese controls, settings, training messages and replay tools are included in both the Xcode and command-line app bundles.
- Xcode now embeds and signs the training helper during Archive using a Copy Files phase. This keeps build script sandboxing enabled when the helper is an uninstalled archive product.

- The app now includes its license, credits and the third-party notices from MuJoCo 3.17.0. The command-line helper prints its command list for `--help`, `-h` and `help`.

- **File → Import Motion Reference…** and `neural-biped reference` open Motion Studio takes as read-only humanoid replays. Scrub the original foot contacts in Setup and jump to a complete stride within one take.
- **Create stride draft** saves a 16-sample hip and knee guide in a separate humanoid run that works without the recording. Replay follows recorded poses. Use unassisted evaluation of a trained checkpoint to measure independent walking and turning.
- The optional **Gait clock** adds two phase inputs per foot. Mirroring exchanges left and right phases along with the foot contacts. Evaluation removes the stride guide and keeps the clock in sync with changes in commanded speed. Exported bundles retain the clock settings.
- Added a two-seed comparison runner and the Apache 2.0 licence file. Existing third-party notices remain in place.

- Training Settings can run the native quick benchmark and show its measured thread count and date. New Studio drafts use this Mac’s saved preset. Project documents can select a built-in character by name.
- New projects train standing, forward, backward, lateral and turning commands. Forward-only projects keep their saved command and get a warning when the full suite determines completion.
- Option-drag applies a bounded, three-dimensional force to the selected simulated biped for 0.2 seconds. It perturbs that environment’s training samples. A stage can also hold named joints at their default targets while retaining the full action layout.
- Optional seeded height fields add physical uneven ground and a dedicated walking evaluation. A positive Studio entropy override uses the existing diagonal-Gaussian bonus. Zero retains the native network setting, historically 0.001.
- A demotion rule can recover the destination stage’s best independently evaluated parameters and normalisers with fresh Adam moments. The run keeps its elapsed time, sample budget and effective assistance. The [matched experiment instructions](docs/BASELINE.md#restore-on-demotion-ab) cover seeds 0 and 1.
- Evaluate and Export accept saved updates such as `update-000150`. Export can record parity and warm median and p95 prediction time for three requested Core ML compute policies with `--validate-units all`.
- Setup has a character picker above Task, with each body's summary. It sets a project's character for its next runs, or rewrites a draft run's `run.json`; started runs show theirs read-only. Stride matching keeps the standard humanoid, so the other bodies are disabled there, with the reason.
- `Scripts/walk-trials.py` reviews supervisor stops as well as finished runs and can resume a pair (`--resume-pair`). It writes provenance into each seed's summary (helper SHA-256, git HEAD, free disk) and refuses to start while another helper or Studio runs. It adds the arms `narrowtracking`, `holdpromotion`, `natural` and `rsi`. `Scripts/compare-trials.py` compares a pair's summaries, and `Scripts/run-timeline.py` rebuilds a per-update timeline from a finished run's logs. See the README.
- Optional reference-state initialisation (`environment.referenceInitialisation`): with a set probability, a training episode starts from a frame of the stride reference's first walking cycle. It needs the stride guide, and evaluation and export remove it. Off by default.
- The sidebar lists `walk-trials.py` pair folders under **Experiments**. Selecting one shows both seeds' best and final checkpoints and runs against the control, in `compare-trials.py`'s columns, with its verdict, reason and rule, and each seed's state and provenance. A pair that has not been compared shows its own rows and the command that compares it.
- The Training tab groups episode length, the policy's mean log-std (new, from the logged entropy) and the learning rate, with lines at each promotion, step back or rollback, and action-saturation event, and lists the stage changes in words. When standing survival in the latest training evaluation falls below half its best in that stage, a card says so; if the curriculum's demotions do not restore the stage best, it adds "Turn on Recover previous stage in Setup".

### Studio rendering

- The new default **Studio mannequin** has articulated panels, orange on the left and blue on the right. Existing body preferences are preserved. The choice of body has no effect on physics or training.
- The Blender Studio figures’ eyes are smooth spheres with a painted iris and pupil. They were modelled corneas that rendered as noisy shells with bright flecks at the lids.
- Creases are shaded: each vertex of the bundled bodies carries how open it is to its surroundings, measured once and stored beside the mesh (`Resources/Bodies/*.nbsshade`). Armpits, the neck, ears, nostrils and the gaps between fingers and toes go darker and lose their highlight.
- Where the mesh folds back on itself (eye and mouth corners, nostrils, between toes) a vertex now takes its normal from its neighbours. These points used to shine white.
- The front of the pelvis is smoothed into a plain mannequin form.
- The key light is a cluster of four lights a few degrees apart, so the cast shadow is sharp at the feet and soft farther away. The floor shows a faint reflection of the figure. The backdrop is lighter behind the figure and darker in the corners.
- These were checked in offscreen renders (stills from four sides and close views of head, torso and feet, both bodies). The live window was not looked at after the change, and its frame rate with four shadow maps was not measured; offscreen, four cost about 5 ms a frame more than one on an M5.
- The stage draws a run's seeded height field from the same heights the physics uses, with the floor's grid and fade, and foot shadows sit on it. Live runs show it whenever the run has terrain; recordings show it only during the rough-ground scenario, the one evaluation scenario simulated on it. MuJoCo reads a height field's first row as its far (+y) edge and rescales the heights to their range. A test compares the drawn heights with MuJoCo's compiled data and with downward ray casts. Checked in offscreen renders only.

### Training

- New runs step 1,024 environments (24,576 samples an update) instead of 64. In four-minute runs from seed 0, 64 environments let the learning rate fall to 2e-5 and stayed in the standing stage; 1,024 held 9e-5, collected 2.2 times the samples and reached the walking stage. Details and what was not compared are in the [baseline report](docs/BASELINE.md#batch-size-14-december-2026). Saved runs and projects keep their own count.
- The dry run's memory estimate counts the arena a biped uses, not the address space MuJoCo reserves. It gave 16.7 GB for 1,024 humanoid environments and refused them; the process used under 1 GB.
- A [30-minute run at the new default](docs/BASELINE.md#december-15-control) passed 2 of 16 unassisted scenarios at best and none at the end. Walking and both signed turns failed.
- After each evaluation that changes it, the run log gives the count of passes in a row toward leaving the stage. Promotion already needed two in a row by default.
- The [retention timeline](docs/BASELINE.md#retention-timeline-december-2026) of the December 13 and 15 runs found the same order before all 33 step backs. The stand evaluation declined first, while training episode length held or rose. Learning rate and log-std showed no change at the events. Action saturation came 1,000 or more updates later, or never. At the default tracking width, standing still earns 53 to 100% of a perfect step's tracking and posture reward, depending on the command.

### Fixed

- New stride imports check every hip and knee flexion step through the next landing. This catches one-frame jumps between guide phases and jumps between opposite joint limits. Existing saved guides and read-only replays remain usable.
- Evaluate checks the recording, its index and the report paths before simulation. It protects imported reference takes and unrelated files, including folders at the automatic index path. Choose new destinations for damaged outputs.
- Train starts a draft, Resume continues a checkpoint, and Start Over moves an interrupted checkpoint-free run’s runtime files to the Trash. New Run remains available from a finished run. Setup preserves the draft’s saved thread count and built-in character.
- Studio distinguishes supervisor stops from dry-run failures. Reachability polls share results briefly and perform socket probes off the helper actor. Failed recording replacements invalidate the previous scenario index before publication.
- Debug builds no longer overflow a thread's stack with the natural-motion terms on. Ten per-step functions copied MuJoCo's 162 KB data struct onto the stack, and `swift test` stopped with SIGBUS before the kit tests finished.
- Duplicate Settings keeps the source run's character instead of the project's.
- The run health glyph stops pulsing, and evaluation rows open without animating, when Reduce Motion is on. Escape on the stage clears a body selection.
- The reward-terms chart keeps its height with many terms. With a real run's 22 terms, its legend took the whole frame, flattened the plot and overlapped the chart below; the legend is now a grid under the chart.

### Known limits

- On rough ground the trail and velocity arrows stay at floor height, so they can dip under bumps. Per-device timing data are in the validation reports. Core ML may execute operations on the CPU for any requested compute policy.
- Reference-state initialisation has been trained only in a 32-sample GPU check. The new trial arms have not been run.
- The experiment view and the retention signals were checked in offscreen renders, the experiments from the fake-helper fixtures and the Training tab from a copy of the December 15 run, not in the live app. The sidebar's Experiments section was not rendered (a sidebar list does not draw offscreen); its rows were. The Studio does not compute `compare-trials.py`'s verdict itself: it shows the one in `comparison.json`. A pair folder directly in the library also still appears as a project of its `seed-N` runs.
- The accessibility review was a code read, not a session with VoiceOver or the Accessibility Inspector. Body selection and the Option-drag push need a pointer. The stage shows no focus ring when it has keyboard focus. Charts are read as one summary each, without per-point navigation.
- The macOS workflow test passed the quit and relaunch and exercised Train, live and checkpoint Resume, queued Export and Evaluate. Across 64 observations, the maximum absolute action error was 0.00111 for float16 Core ML (tolerance 0.02) and 0.000000209 for ONNX Runtime (tolerance 0.00001). It passed standing alone, and the resumed checkpoint passed 0 of 16 unassisted scenarios.
- Neural Engine validation, 21 December, on an M5: `export --validate-units all` on the December 15 run's best checkpoint (update 75; float32 Core ML; 64 samples). Every requested policy matched the reference within 9.2e-7 (tolerance 1e-4). Warm median and p95 prediction times: CPU only 49.4 and 56.8 µs, CPU and GPU 49.3 and 56.3 µs, CPU and Neural Engine 63.5 and 70.5 µs. The error is identical for all three, so Core ML probably ran the float32 model on the CPU each time; the requested policy does not show where it ran. The Neural Engine tests (`NBS_ANE_TESTS=1`) pass, with a float16 error of 0.0028 on CPU and Neural Engine. The export itself was refused for deployment because the checkpoint passes 2 of 16 scenarios. `validation.json`'s top-level `passed` records the whole export, so it reads false although parity passed.
- The two-seed, 30-minute stage-best comparison remains unverified.

Newest first. Each entry is also published as a GitHub release. Versions before 1.0 are development snapshots:
they build and pass their tests, but no training run has yet produced a policy that passes evaluation.

## 0.1.0-alpha.9 — 2026-12-11

### Studio rendering

- The male and female Blender Studio meshes share a matte gray material and a softly graded gray floor. A floating-point studio environment provides broad highlights. Fixed lighting keeps cast shadows stable when the camera orbits.
- Foot shadows follow the position, rotation and clearance of each foot collider. A planted foot has a tight shadow that spreads and fades as the foot lifts.
- A Metal compute shader deforms the mesh directly from the simulation joints in live views and recorded clips. The CPU implementation supports devices where the pipeline cannot be created. Paused poses reuse their vertex buffer.
- Open the included native Xcode project to build the app, embedded training helper, Metal shader and Icon Composer assets.

### Run diagnostics and baseline

- Fixed training progress output to a disconnected app console and preserved the last helper error line on exit. A four-update headless run finished and checkpointed with both console streams disconnected.
- Strengthened evaluation of small movement targets and mixed commands. In a completed 30-minute unassisted run, the best checkpoint passed standing alone (1/16) and the final checkpoint passed 0/16. See the [baseline, recordings and measurements](docs/BASELINE.md).
- Train, Resume, Evaluate and Export were exercised from the app earlier in the session. The subsequent UI automation stopped after Studio received a Quit event. The rendering checks run offscreen.

## 0.1.0-alpha.8 — 2026-12-11

### Training and replay diagnostics

- The velocity overlay shows commanded and measured forward speed, lateral speed, and turn rate in the actor’s heading frame.
- The Training inspector shows unassisted standing, walking and turning checks as the trainer produces them. Select a motion to see its pass status, physical error, survival rate and error history.
- Indexed recordings support jumping straight to a named evaluation scenario. Existing recordings without an index still play and scrub.
- Evaluation history reads native checkpoint update numbers. Mixed manual and checkpoint histories show evaluation order. A run keeps its correct state when its helper is reachable and its status file has aged.
- Verified CPU tests for native run history, recording selection, index bounds and the turn-rate calculation across a full rotation.

## 0.1.0-alpha.7 — 2026-12-11

### App icon

- Created a teal-and-copper biped with OpenAI GPT-Image-2.6 Sunburst at high quality and assembled the layered app icon in Apple Icon Composer.
- Included the editable document, generation prompt, master artwork, and previews of all six appearances.
- Verified the macOS asset compiler produces the asset catalog and Finder icon. Checked the silhouette at 32 pixels and set a dedicated monochrome fill for tinted appearances.

## 0.1.0-alpha.6 — 2026-12-11

### Studio training and policy export

- Train now starts a native configuration, migrates unstarted legacy drafts, and resumes a stopped run from its checkpoint. Pause and Resume also work over a live trainer connection.
- Evaluate reads checkpoints written by the production trainer, uses the trained character and simulation settings, and saves a scenario report and indexed replay.
- Export honors the chosen checkpoint, precision, batch and destination, evaluates the exported Core ML model, and publishes the combined validation result after both checks finish.
- Walking and turning scenarios challenge omitted command directions. A forward-only policy must demonstrate a real turn to pass the turn scenario.

### Verified in the release app

- Started a run, paused it, resumed live training, stopped at update 50, restored the checkpoint, and stopped again at update 88.
- The app displayed a 16-scenario report and a 6,832-frame replay. The exported 16-bit model had a maximum parity error of 0.005508 against its 0.02 tolerance. Its policy failed locomotion evaluation.
- Added regression coverage for the native checkpoint reader, run settings, control transport, evaluation and export. The short workflow run establishes app operation. Learned locomotion is measured separately.

### New

- **Marketing clips of the demo walker** (`MarketingClipTests`): four 10-second 1080p H.264 movies of the scripted
  gait (three-quarter and side views, male and female bodies, and one with the analysis overlays), written to the
  folder in `NBS_MARKETING_CLIPS`. Uses the GPU, so it runs only with `NBS_GPU_TESTS=1` as well; about 3½ minutes
  on the M5. The clips show the scripted gait, not a trained policy.

## 0.1.0-alpha.5 — 2026-12-08

### Fixed

- **Selecting a project emptied the sidebar.** The project card on the stage was laid out in the stage's stack, and
  its wrapping text asked for 1,460 points of height at the narrowest width, taller than the screen. The window was
  then laid out at that height, which pushed the sidebar rows and the inspector tabs out of view. Everything that
  floats on the stage is now an overlay, so none of it sets the window's minimum size.
- **The run's stage controls could push the window wider.** For the same reason they asked for 485 points of width,
  so a narrow window with a wide inspector overflowed sideways. They are in the overlay too. A test measures the
  stage's minimum size with nothing, a project and a run selected (at most 120 × 640 points).
- **The inspector changed width as the tab changed.** It now has one width, 360 to 480 points, for every tab.
- **Setup fields showed their name twice** (the row label and the field's own title). The numeric rows, the seed
  field and the queue's override fields hide the field title; VoiceOver still reads it.

### New

- **A test of the mirror maps against the physics** (`MirrorDynamicsTests`). For each built-in humanoid
  (`humanoid`, `-realistic`, `-minimal`, `-fingered`, `-heavy`) it starts a random asymmetric state and its
  hand-built mirror image in two environments, airborne, standing and standing with the balance assist, and steps
  them with an action and its mirror. At every step each body of the image must sit, turn and move as the
  reflection of its partner, each servo target must be the mirror of its partner's, and the image's observation
  must equal `mirror.observation` of the original's; a disagreement is reported per body, per action and per
  observation field. CPU only.

### Measured

- The derived maps pass on all five characters and all three scenarios (also checked over 20 seeds and 20 control
  steps); none of them has a joint whose mirrored observation is approximate. The test catches a single wrong sign:
  flipping hip internal rotation fails at the thighs at once and at the root after one step. So the policy's
  asymmetry after about 500 updates (1 to 1.9 standard deviations per joint) is not caused by wrong mirror maps.

### Known limits

- The test runs the default environment, not the natural-motion options: with muscle actuation the servo-target
  check does not apply, and the derived observation map has no gait-clock entries.

## 0.1.0-alpha.4 — 2026-12-07

### Fixed

- **The learning rate fell to its floor during training** (3e-4 to 2.3e-6 in a 90-second humanoid run). The KL that
  sets the rate and stops an update early was measured on the mirrored copies of the samples too. A mirrored
  sample's action was not drawn from the policy at the mirrored observation, so once the policy was no longer
  mirror-symmetric (after a few dozen updates) the estimate on those rows read many times the real change: 0.0093
  against 0.0005 on the collected rows at the end of the run. The KL and clip fraction are now measured on the
  collected rows only; the mirrored rows still count in the losses.
- **Gradient spikes from mirrored samples.** With the rate held, some mirrored rows reached probability ratios of
  10¹⁰ within one update. PPO's clipped objective does not bound the pull of a sample with a negative advantage, so
  one such row took over its minibatch's step: gradient norms reached 363 times their recent median and the
  supervisor rolled the run back. The policy loss is now dual-clipped (bound 3), and the log-ratio is capped at 20
  so it cannot overflow.

### Measured (humanoid, 64 environments, seed 0, the same 90-second configuration)

- The learning rate settles at 1.8e-5 to 2.6e-5 instead of sliding to 2.3e-6.
- Velocity-tracking reward per step over updates 400 to 499: 0.523 before, 0.565 after. Mean return over updates
  450 to 499: 192 before, 209 after.
- No supervisor action and no gradient-norm spike (worst 2 times the median of the previous 20 updates). With the KL
  fix alone there were 7 spikes and a rollback.
- How the cause was found: with the rate pinned at 1e-12 the measured KL is exactly 0, so the CPU rollout and the
  GPU update agree; from the run's late checkpoint, at a pinned 2.3e-6, the KL was 0.006 with or without fresh
  optimiser moments, and 95% of it came from the mirrored rows. After the fix the same measurement reads 0.0002 to
  0.0005.

### Known limits

- One seed per configuration. The run before the fix was made earlier under a heavier machine load, so the runs are
  compared per update, not per second (500 updates before, 753 after).
- The policy now changes faster, and both runs after the KL fix once failed the standing check during the walking
  stage and stepped back a stage; the run before the fix, which barely changed, did not. No run passes evaluation.
- The policy drifts far from mirror-symmetric despite the mirrored samples. No test checks the mirror maps against
  the physics, so a wrong sign or pairing would go unnoticed.
- The starting log-std (-1.2) and the 1e-6 rate floor were chosen while the KL was mismeasured and have not been
  re-checked.
- The limits listed under 0.1.0-alpha.3 still apply.

## 0.1.0-alpha.3 — 2026-12-07

### New

- **A modelled human body on the stage.** Human-shaped characters are drawn with a realistic male or female body
  (face, hands with fingers, feet with toes, muscle forms), fitted to the character's own bone lengths, joint widths,
  limb thickness and soles, and moved with its skeleton every frame. The bodies come from the Blender Studio's Human
  Base Meshes bundle (public domain, CC0); `Resources/Bodies/PROVENANCE.md` says how they were made.
- **Settings > Viewport > Body:** Male (the default), Female, or the body generated from the character's collision
  shapes. Characters of other shapes always get the generated body.

### Fixed

- The stage drew training and evaluation runs as capsules and boxes instead of a body: it refused any character
  description that includes MuJoCo's world body, which those streams do. Only the demo recordings got a body.

### Measured

- On the five built-in humanoids the fitted body stands within 4 mm of the collision soles and reaches the top of the
  head shapes. The reference humanoid faces along another axis, so it gets the generated body.

### Known limits

- The body is one skin colour: eyes included, no per-side colour.
- The hands are open, as in the base mesh; they do not curl.
- Checked in offscreen renders and the running app on the built-in humanoid with a demo recording. Choosing the body
  in Settings was checked by setting the preference and relaunching, not by switching while the app ran.
- The limits listed under 0.1.0-alpha.1 still apply, except the README and the primitive-shape figure.

## 0.1.0-alpha.2 — 2026-12-07

### New

- **The figure on the stage is a human body instead of capsules and boxes.** The app builds one continuous body
  mesh for the character (tapered limbs, muscle masses, a trunk, a head, hands and feet) from its collision shapes
  and joint layout, and moves it with the skeleton every frame. It is sized from the character's own shapes, so
  other proportions get their own body. A character it cannot read is drawn as its collision shapes, as before.
  Selecting a body shows its collision shapes glowing through the skin.
- **README** rewritten for the native app and command-line tool.

### Changed

- **Evaluation tab:** one line per scenario with its score and result, which opens to its measurements. Failed
  scenarios start open, and the report says how many scenarios passed.

### Known limits

- The body is a sculpted figure, not a scanned human: mitten hands, no face, one colour. Its forms are an artist's
  simplification of anatomy.
- It has been checked on the built-in humanoid only, not on the other built-in characters.
- The limits listed under 0.1.0-alpha.1 still apply, except the README and the primitive-shape figure.

## 0.1.0-alpha.1 — 2026-12-07

The first snapshot of the native rewrite. The Python worker and the earlier SwiftUI shell are kept under
`Reference/` as the behaviour to match for mechanics; nothing in the product uses Python any more.

Requires macOS 27 on Apple silicon. Build with `swift build`, test with `swift test`. There is no signed app
download yet.

### New

- **Native Swift training core** (`NeuralBipedKit`). MuJoCo 3.17's C library is the only third-party dependency.
  - Characters are described by data, with no fixed joint count: an MJCF builder, a registry of built-in characters
    (a corrected humanoid built from anthropometric data and four variants, a realistic humanoid with rolling feet,
    shoe contact, self-collision and soft joint limits, and the reference humanoid).
  - A threaded vector environment over MuJoCo, with optional natural-gait reward terms, a gait phase clock and
    muscle-like actuation.
  - PPO on MPSGraph, with mirror augmentation, observation normalisation and a learning rate that follows the
    measured policy change.
  - Training runs with preflight checks, checkpoints and resume, a curriculum (assisted standing, assisted walking,
    walking), and a supervisor that watches run health and can lower the learning rate, roll back to a checkpoint
    or stop the run.
  - An evaluation suite (stand, walk, turn, robustness) with gait naturalness metrics, used to judge the policy
    while it trains.
  - Policy export to Core ML and ONNX.
- **`neural-biped` command-line tool**: `train`, `evaluate`, `export`, `benchmark`, `inspect` and `demo`.
- **Neural Biped Studio, the macOS app**: a sidebar of projects and runs, a RealityKit 3D stage with floating glass
  controls, an inspector (setup, training charts and run health, evaluation, export), a training queue, settings
  and menus.
- **Interface sounds**: eleven cues generated with ElevenLabs. Prompts and settings are in
  `Resources/Sounds/PROVENANCE.md`.
- **Compute benchmark and hardware preset**: `neural-biped benchmark --save` measures this Mac and stores a
  recommended thread count, which new runs use (`--threads` overrides it).

### Fixed

Found in 90-second smoke runs and an audit of the training code.

- The learning rate fell to its floor, because it was adjusted after every minibatch. It is now set once per update.
- The supervisor stopped healthy runs: one lucky update was read as a collapse afterwards. Collapse is now judged on
  reward per step, against medians and the run's own noise, with a settling period after any environment restart.
- A promotion to the final curriculum stage was undone, because the first whole-suite scores were compared with the
  previous stage's score.
- The balance assist could not come down gradually, and it made a character that already stands unaided worse. It
  now comes down in steps, and is left off when the untrained policy does not need it.
- A policy was sent back a stage for failing scenarios it had not been promoted on.
- Every environment reached its time limit on the same step. First time limits are now spread out.
- Each learning-rate change rebuilt the trainer and restarted every episode. Rollbacks pushed the rate below its
  configured minimum.
- A paused run showed as "Interrupted" in the app after 20 seconds.
- Resuming a run started with `--no-evaluator` added an evaluator.

### Measured (M5, 4 + 6 cores, humanoid, 256×256 network)

- Rollout inference is fastest on the CPU. The Neural Engine is slower, mainly because loading new weights after
  each update takes 180 to 420 ms.
- Physics is the bottleneck, and all ten cores collect faster than the four performance cores (64,100 against
  52,200 samples a second in a training run).
- Another job was running on the machine, so the absolute numbers are low; the ordering held across three runs.

### Known limits

- **No run has passed evaluation.** Only 90-second runs have been made. A default run ends in the assisted-walking
  stage: the policy stands for 10 s and survives the walking scenarios, but does not yet walk.
- The gait reference bands were entered from memory and are unverified. Nothing has been trained with the natural
  preset or the realistic humanoid.
- The interface sounds have not been auditioned, and the app has not had an accessibility pass.
- The stage draws the character as primitive shapes: no skinned mesh or contact shadows yet.
- The benchmark and hardware preset are command-line only.
- One dry run aborted inside MPSGraph and has not recurred; the cause is unknown.

The plan and the detail behind each item are in [docs/ROADMAP.md](docs/ROADMAP.md).
