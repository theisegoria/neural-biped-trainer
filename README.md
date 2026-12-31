# Neural Biped Studio

A native macOS app and command-line tool for training neural controllers that make physically simulated bipeds
stand, walk and turn. The physics is MuJoCo; the learning is PPO on Apple's MPSGraph; the result is a policy
exported to Core ML and ONNX for use in a game or other host.

The app and trainer are written in Swift. MuJoCo’s C library is the only third-party runtime dependency.

See [Preview a body, choose terrain and check an exported policy](docs/TERRAIN.md) for the setup preview, sensor contract and reproducible checks.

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

To time the action and torque jitter calculation, run
`NBS_GAIT_TIMING=1 swift test -c release --filter jitterTransformTiming`.
It compares Accelerate against the direct Fourier transform on identical batches of 64 channels,
including setup time. Each batch uses the exact episode length so an early stop keeps the original
frequency bins. The test reports median elapsed time over seven runs after warm-up.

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
components with that identity. No library-validation bypass entitlement is used.

### Check a Mac distribution build

Use the **Neural Biped Studio** scheme in Xcode to archive and export for Developer ID. Keep the helper
inside the app so it can load MuJoCo and the bundled character resources. From the matching source checkout,
run the first check on your signed Xcode export. After notarization, run the second check on the installed copy.

```bash
Scripts/check-distribution.sh "/path/to/export/Neural Biped Studio.app"
Scripts/check-distribution.sh --notarized "/Applications/Neural Biped Studio.app"
```

Both checks verify the signatures, resources, Japanese interface strings and notices, read the humanoid and create a temporary demo run.
The second also checks the stapled ticket and Gatekeeper. Neither starts training or submits a build.
Demo recordings illustrate the interface. See the [measured baseline](docs/BASELINE.md) for walking results.

## The app

Neural Biped Studio shows projects and their runs in a sidebar, the character on a 3D stage, and an inspector with
the run's setup, training charts and run health, evaluation results and export. Runs can be queued. The app starts
and controls training through the `neural-biped` helper, so a run keeps going if the app is closed.

If an older queued job has no `project.json`, Studio marks it **Needs Review** and runs the other
jobs in order. Pause the queue and choose **Review…** to require the restored settings or allow the
default character and settings for that folder. Both choices keep the job’s overrides. An unreadable
project file still blocks training.

Setup checks the draft’s `run.json` before saving or starting training. If another editor changes
the file or training has already started, Studio leaves the file alone. Reselect the run to review
its current settings. Native drafts with fields that Setup cannot preserve remain read-only.

The default **Studio mannequin** marks the character’s left side in orange and right side in blue.
**Settings → Viewport → Body** also offers Blender Studio’s male and female meshes and a procedural
mannequin. Studio remembers your choice. Body styles affect only the display. Other skeletons use their
collision shapes.

Fixed lights cast a body shadow on the metered floor. Soft shadows follow the height and orientation
of each foot collider. Live views and recordings share the Metal skinning shader and camera. The stage
overlays show foot contacts, center of mass, and commanded and measured movement.

### Review a motion and create a training draft

1. Export **Biped reference motion** in Neural Motion Studio. Choose **File → Import Motion Reference…**
   (⇧⌘I) in Neural Biped Studio and open the `.nbref` file. Studio copies it into a new project.
2. In **Setup**, scrub the left and right foot contacts. **Show stride start** jumps to the highlighted
   cycle. If you see **Replay only**, check for a moving left–right–left contact cycle within one take.
3. Choose **Create stride draft** to make a separate, editable humanoid run. Its `run.json` stores
   16 hip and knee samples, so you can move the draft without the recording. Review the settings
   before choosing **Train**. The original replay stays read-only.

**Replay follows recorded poses.** To check whether the policy can walk or turn on its own, use
**Evaluate** on a trained checkpoint. Evaluation removes the stride guide and balance assistance.
See the [unassisted results](docs/BASELINE.md) for the measured limits.

The optional **Gait clock** in **Setup** works with or without a reference stride. It adds two phase
inputs per foot (130 inputs instead of 126 on the humanoid). The clock follows commanded speed.
Mirroring exchanges left and right phase inputs along with the foot contacts. Evaluation retains
the clock, and exported bundles carry its settings for use away from the original run.

### Demo library

To explore the app without training, generate a demo library and open that folder in Studio.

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

Automatic checkpoint cleanup verifies each numbered archive against its recorded update and health
before counting it toward the recovery window. Folders, links, damaged archives and nonstandard
backup names are excluded from cleanup. The trainer still writes to its exact update filenames,
so keep personal backups outside the checkpoints directory. When you resume an earlier update,
snapshots ahead of the current update stay outside the recovery window and the supervisor skips
them when rolling back.

### Replay a Neural Motion take

For the same [reference workflow](#review-a-motion-and-create-a-training-draft) from the command line,
export a take and import it into a new replay folder in an existing Studio library.

```sh
neural-motion biped Examples/Sample.nmotionproject --out Switchback.nbref
neural-biped reference Switchback.nbref --out Library/Switchback
```

Select **Switchback** in that library. The importer maps parent-local rest rotations and each
leg chain onto the bundled humanoid. It projects rotation onto the target hinges in order,
respects their limits, starts each take at the origin and keeps the vertical movement relative
to the humanoid’s standing height. Source +Z forward and +Y up become +X forward and +Z up.
The recording uses kinematic poses sampled at 60 Hz. The original contact labels stay in
`reference.nbref`. The stage’s contact marks come from the posed model. Keep the reference,
recording and recording index together when moving a replay. Studio checks both files against
the index before playback, inspection and draft creation. If they differ, import the original
`.nbref` again to create a separate replay. Older replays without recorded hashes still open,
but Studio cannot verify that their files belong together. The app blocks training in a replay
folder. Keep the reference private when it contains a personal recording.

To try stride matching during a **new** training run, add `--reference Switchback.nbref` to
`neural-biped train` with the bundled humanoid. The importer looks for two left touchdowns
18–150 frames apart with a right touchdown between them, all within one clip. A foot already
on the ground must lift and land again to count. The importer checks hip and knee flexion
at every 60 Hz transition through the second left landing. A change over 60 radians per
second on the source or a bundled target disqualifies that cycle, even between guide phases.
The importer also skips cycles that freeze or lose the required hip separation after applying
any bundled target’s joint limits. The first usable cycle supplies the highlighted review
range, 16 phases of the hip and knee guide in `run.json` and any newly generated reference
starting poses.

When you combine `--reference` with `--config`, the new guide replaces the old one.
Existing `referenceInitialisation.joints` and `referenceInitialisation.frames` stay in place.
To switch both the guide and starting poses, remove both fields from a copy of the
configuration while keeping the reference initialisation probability.
On forward commands, the closest pose and velocity match in either support order scales the
velocity reward by 0.7 to 1.0. This gives no physical assistance. It adds no policy inputs.
The evaluator removes the guide. Keep the same unassisted acceptance criteria for every arm.
The effect on learning is experimental.

### Evaluate and export

```bash
swift run -c release neural-biped evaluate --run runs/first --checkpoint best
```

The gait report uses the horizontal path of the centre of mass after warmup for both
`gait.froude` and `gait.costOfTransport`. A return leg adds to the distance travelled.
Each episode starts a new path. Earlier reports used the distance between endpoints,
so rerun evaluations before comparing results for turns or changes of direction.

```bash
swift run -c release neural-biped export --run runs/first --checkpoint best --out Policies/first
```

Export checks the Core ML model against the trained network, then runs the evaluation suite through it. If either
fails, the bundle is marked failed and the command exits 1 unless `--allow-failing` is given. The bundle contains
`policy.mlpackage` (Core ML), `policy.onnx`, `policy.json` (the manifest: observation and action layouts,
normalisation, the character) and `validation.json`. Only the actor is exported; the critic is used in training
alone.

Use `neural-biped evaluate --policy Policies/first/policy.nbpolicy` to evaluate the standalone
archive with its exported settings. A renamed copy still uses its embedded manifest and leaves
nearby training runs untouched. Keep the manifest intact and store the archive outside the run's
checkpoint slots. Use the whole bundle for `--engine coreml`.

Keep personal files outside the policy bundle. Re-export checks the contents of the Core ML package
and refuses to replace unexpected folders, links or extra files. Choose a new output folder if you
have added notes, a separate weights file or other assets to the bundle.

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

### Matched trials and run timelines

Three standard-library Python scripts in `Scripts/` compare training configurations. The method and the results
are in [the baseline report](docs/BASELINE.md).

```bash
python3 Scripts/walk-trials.py runs/flat-1024/control-0/run.json runs/trials/rsi --arm rsi --reference build/Switchback.nbref
python3 Scripts/compare-trials.py runs/trials/control runs/trials/rsi
python3 Scripts/run-timeline.py runs/flat-1024/control-0 --out runs/timelines/flat-1024-control-0
```

- `walk-trials.py` writes one arm's seed-0 and seed-1 configurations from a baseline `run.json` and, with `--run`,
  trains and reviews them one at a time with a single helper (`--helper`, by default `.build/release/neural-biped`).
  The arms are `control`, `recovery`, `tracking`, `exploration`, `imitation`, `narrowtracking`, `holdpromotion`,
  `natural` and `rsi`; `imitation` and `rsi` need `--reference`. It never overwrites a run folder, resumes a pair
  with `--resume-pair`, and refuses to start while another helper or Studio is running.
- `compare-trials.py` compares an arm's pair with the control's seed by seed. An arm wins only if it is better on
  both seeds on the first rule metric that differs.
- `run-timeline.py` writes `timeline.csv` and `timeline.md` for a finished run from its own logs: the stage, learning
  rate, KL, log-std, episode length, reward terms, evaluations and interventions around each promotion and step back.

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

Physics by [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache License 2.0). See [NOTICE](NOTICE). The
optional male and female bodies come from [Blender Studio](https://studio.blender.org)’s Human Base Meshes bundle (CC0).
The interface sounds were generated with ElevenLabs.
