# Neural Biped Studio

A native macOS app and command-line tool for training neural controllers that make physically simulated bipeds
stand, walk and turn. The physics is MuJoCo; the learning is PPO on Apple's MPSGraph; the result is a policy
exported to Core ML and ONNX for use in a game or other host.

Everything is Swift. MuJoCo's C library is the only third-party dependency.

> **Status: 0.1.0-alpha.3, a development snapshot.** It builds and its tests pass, but no training run has yet
> produced a policy that passes evaluation: only 90-second runs have been made, after which the policy stands and
> stays up but does not yet walk. See [CHANGELOG.md](CHANGELOG.md) for what works and what does not, and
> [docs/ROADMAP.md](docs/ROADMAP.md) for the plan.

## Requirements

- A Mac with Apple silicon, running macOS 27.
- Xcode 27 (Swift 6) to build.

## Build and test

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

There is no signed download yet.

## The app

Neural Biped Studio shows projects and their runs in a sidebar, the character on a 3D stage, and an inspector with
the run's setup, training charts and run health, evaluation results and export. Runs can be queued. The app starts
and controls training through the `neural-biped` helper, so a run keeps going if the app is closed.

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

### Evaluate and export

```bash
swift run -c release neural-biped evaluate --policy runs/first --character humanoid
```

```bash
swift run -c release neural-biped export --policy runs/first --character humanoid --out Policies/first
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
Resources/Bodies            the modelled human bodies drawn on the stage, with their provenance
Reference/                  the original Python worker and SwiftUI shell, kept as the behaviour to compare against
docs/ROADMAP.md             the plan, decisions and measurements
```

## Acknowledgements

Physics by [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache License 2.0); see [NOTICE](NOTICE). The
human bodies on the stage come from the [Blender Studio](https://studio.blender.org)'s Human Base Meshes bundle (CC0).
The interface sounds were generated with ElevenLabs.
