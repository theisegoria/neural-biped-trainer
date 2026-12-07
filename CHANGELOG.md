# Release notes

Newest first. Each entry is also published as a GitHub release. Versions before 1.0 are development snapshots:
they build and pass their tests, but no training run has yet produced a policy that passes evaluation.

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
