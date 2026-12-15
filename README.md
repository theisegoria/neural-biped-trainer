# Neural Biped Studio

A native macOS app and command-line tool for training neural controllers that make physically simulated bipeds
stand, walk and turn. The physics is MuJoCo; the learning is PPO on Apple's MPSGraph; the result is a policy
exported to Core ML and ONNX for use in a game or other host.

The app and trainer are written in Swift. MuJoCo’s C library is the only third-party runtime dependency.

> **Development prerelease.** Train, Resume, Evaluate and Export have been exercised from the macOS app with a native checkpoint. The [seed-0 baseline](docs/BASELINE.md) records the measured walking and turning results. See [release notes](CHANGELOG.md) and the [roadmap](docs/ROADMAP.md).

## Requirements

- A Mac with Apple silicon, running macOS 27.
- Xcode 27 (Swift 6) to build.

## Build and test

Open `Neural Biped Studio.xcodeproj` and select the **Neural Biped Studio** scheme to build and run the native app.
The project embeds its training helper, MuJoCo, modeled bodies, Metal skinning shader, package resources, and Icon Composer
app icon. The scheme includes the UI tests and Swift package tests; **Neural Biped Helper** runs the command-line tool.

To build and launch the same Xcode scheme from the command line:

```bash
./script/build_and_run.sh
```

Use `--build-only` to compile without launching, or `--verify`, `--debug`, `--logs`, or `--telemetry` for diagnostics.
The script preserves running processes: quit the app before launching a rebuilt copy. Build products go to
`build/xcode/Build/Products/Debug/`. The checked-in project opens without XcodeGen; after adding source files,
regenerate it with `xcodegen generate` (the script also regenerates when XcodeGen is available).

For the Swift package and command-line tests:

```bash
swift build
```

```bash
swift test
```

Tests that use the GPU or the Neural Engine are skipped unless `NBS_GPU_TESTS=1` or `NBS_ANE_TESTS=1` is set in the
environment.

To build the app bundle into `build/Neural Biped Studio.app` (release, ad hoc signed, with the training helper and
MuJoCo inside):

```bash
Scripts/make-app.sh
```

Debug and Release default to local ad hoc signing with hardened runtime disabled. Hardened library validation
requires the app, helper, and MuJoCo to share a real Team ID; ad hoc signing cannot provide it. A distribution
build needs an installed **Developer ID Application** certificate. For Xcode, set `CODE_SIGN_IDENTITY` to that
identity, `DEVELOPMENT_TEAM` to its team, and `ENABLE_HARDENED_RUNTIME=YES` for all targets. For the bundle script,
use `HARDENED=1 SIGN_IDENTITY="Developer ID Application: Name (TEAMID)" Scripts/make-app.sh`; it signs all three
components with that identity. No library-validation bypass entitlement is used. Notarization is a separate
step, and there is no signed download yet.

## The app

Neural Biped Studio shows projects and their runs in a sidebar, the character on a 3D stage, and an inspector with
the run's setup, training charts and run health, evaluation results and export. Runs can be queued. The app starts
and controls training through the `neural-biped` helper, so a run keeps going if the app is closed.

The default humanoid uses Blender Studio’s male Human Base Mesh in matte gray on a metered studio floor. Settings also offers the female mesh and a procedural body for other character shapes. The fixed lights cast a body shadow,
and a soft shadow under each foot follows the height and orientation of its collision shape. Live views and
recordings use the same simulated joints, Metal skinning shader and camera. The optional overlays show foot
contacts, center of mass, and commanded and measured movement.

To see the app with data in every state without training anything, write a demo library and open that folder as the
app's library:

```bash
swift run neural-biped demo --out ~/NeuralBipedDemo --library
```

## The command line

```text
neural-biped <command> [options]

  train      Train a policy in a run folder, or resume one.
  evaluate   Run the evaluation suite on a checkpoint or an exported policy.
  export     Write a policy bundle (Core ML, ONNX) from a checkpoint.
  benchmark  Measure this Mac: physics, inference on CPU, GPU and Neural Engine, updates.
  inspect    Describe a character, a run folder, a checkpoint or a policy bundle.
  demo       Write demo run folders for every state the app shows, without training.
  version    Print the version.
```

Each command prints its options with `--help`.

### Train

```bash
swift run -c release neural-biped train --run runs/first --character humanoid --budget-minutes 30
```

This creates the run folder with default settings, checks the setup with a short dry run, then trains until the
policy passes evaluation, the budget ends, or the run is stopped. `--resume` continues a run from its last
checkpoint. The exit status is 0 when the run passed or finished, 2 when the supervisor stopped it, and 3 when the
dry run failed.

While it trains:

- A **curriculum** moves the policy through stages (standing, then walking) as it passes each one. A character
  that cannot stay up at first gets a balance assist, which is withdrawn in steps; one that can is trained
  without it.
- The policy is **judged on the evaluation suite** as it goes (standing, walking, turning, and staying up when
  pushed), with the assist off.
- A **supervisor** watches the run's health. It can lower the learning rate, roll back to an earlier checkpoint, or
  stop a run that cannot be saved, and it records what it did and why in `interventions.jsonl`.

A run folder holds `run.json` (settings), `status.json`, `metrics.jsonl`, `interventions.jsonl`, `log.txt`,
`preflight.json`, `checkpoints/` and `evaluations/`.

### Replay a Neural Motion take

Export **Biped reference motion** in Neural Motion Studio. The command-line equivalent is
`neural-motion biped Examples/Sample.nmotionproject --out Switchback.nbref`.
Use the resulting file with an existing Studio library and a new replay folder.

```sh
neural-biped reference Switchback.nbref --out Library/Switchback
```

Select **Switchback** in that library. The importer maps parent-local rest rotations and each
leg chain onto the bundled humanoid. It projects rotation onto the target hinges in order,
respects their limits, starts each take at the origin and keeps the vertical movement relative
to the humanoid’s standing height. Source +Z forward and +Y up become +X forward and +Z up.
The recording uses kinematic poses sampled at 60 Hz. The original contact labels stay in
`reference.nbref`. The stage’s contact marks come from the posed model. The app blocks training
in a replay folder. Keep the reference private when it contains a personal recording.

To try stride matching during a **new** training run, add `--reference Switchback.nbref` to
`neural-biped train` with the bundled humanoid. The importer finds a complete left–right–left
contact cycle within one clip, samples 16 phases and saves the hip and knee guide in `run.json`.
On forward commands, the closest pose and velocity match in either support order scales the
velocity reward by 0.7 to 1.0. This gives no physical assistance. It adds no policy inputs.
The evaluator removes the guide. Keep the same unassisted acceptance criteria for every arm.
The effect on learning is experimental.

### Evaluate and export

```bash
swift run -c release neural-biped evaluate --run runs/first --checkpoint best
```

```bash
swift run -c release neural-biped export --run runs/first --checkpoint best --out Policies/first
```

Export checks the Core ML model against the trained network, then runs the evaluation suite through it. If either
fails, the bundle is marked failed and the command exits 1 unless `--allow-failing` is given. The bundle contains
`policy.mlpackage` (Core ML), `policy.onnx`, `policy.json` (the manifest: observation and action layouts,
normalisation, the character) and `validation.json`. Only the actor is exported; the critic is used in training
alone.

### Characters

Built-in characters: `humanoid`, `humanoid-realistic` (rolling feet, shoe contact, self-collision, soft joint
limits), `humanoid-minimal`, `humanoid-fingered`, `humanoid-heavy`, and `reference-humanoid` (the original
prototype's model). `--character` also takes a character description file, and nothing in the core assumes a
particular joint count.

```bash
swift run neural-biped inspect humanoid
```

### Benchmark

```bash
swift run -c release neural-biped benchmark --quick --save
```

Measures physics and inference on this Mac and, with `--save`, stores the recommended thread count as this Mac's
hardware preset, which new runs then use (`--threads` overrides it). On the M5 it was measured on, collecting
experience is fastest on the CPU with all cores; the GPU is used for the learning update. The numbers are in the
roadmap.

## Layout

```text
Sources/NeuralBipedKit      the library: Core, Character, Physics, Environment, Learning, Formats, Training, Evaluation
Sources/NeuralBipedStudio   the app
Sources/neural-biped        the command-line tool and training helper
Tests/                      Swift Testing suites and fixtures
Vendor/MuJoCo               MuJoCo 3.17.0 as an xcframework (arm64)
Resources/Sounds            interface sounds, with their provenance
Resources/Bodies            the weighted human meshes and their provenance
Resources/NeuralBipedStudio.icon  editable Icon Composer document
Reference/                  the original Python worker and SwiftUI shell, kept as the behaviour to compare against
docs/ROADMAP.md             the plan, decisions and measurements
```

## Acknowledgements

Physics by [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache License 2.0); see [NOTICE](NOTICE). The
human bodies on the stage come from the [Blender Studio](https://studio.blender.org)'s Human Base Meshes bundle (CC0).
The interface sounds were generated with ElevenLabs.
