# Solo checkpoint · 27 December 2026

The owner resumed the [two-studio roadmap](https://chatgpt.com/space/page_2bb2f1172e8c819186dac15dca5645d9) on 27 December. Work solo on main. Biped advanced from the 24 December checkpoint `1834f61` to `82dca69`. Preserve the separate pre-existing edit to CLAUDE.md. The companion checkout is Neural Motion Studio, with its own docs/RESUME.md. See [terrain and export instructions](TERRAIN.md).

## Campaign status

All four Standard trials closed with status 0 and independent reviews. Training used 7,212.14 seconds of the 24-hour allowance, leaving 21 h 59 min 48 s including the protected 15 h for qualification. Training is on hold below 40 GB free. The trial helper from `4f4a85e` is frozen for matched comparisons. Newer gait definitions require fresh calibration and evaluation reports before qualification.

1. Check free space with `df -Pk .`, active processes, shared GPU ownership and `runs/campaign-v1/training.jsonl`. Reconcile missing closure entries before launching. Preserve unfinished evidence.
2. Keep one GPU job at a time. The immutable helper is `build/campaign/flat-v1/neural-biped`, SHA-256 `0be0199d8117b6a6b3f7fc28c59aa58acf505ac72c4b4b328a8f3f4620a69e2f`. The control uses `runs/flat-1024/control-0/run.json`, 1,024 environments and six threads. Recovery changes only restoration at demotion. Neither uses promotion restoration or early stopping on success.
3. The completed comparison and scorecard are under `build/validation/resumed/paired` and `build/validation/resumed/by-speed.json`. Reproduce with fresh output names. Qualification exits 1 for an unqualified candidate. This reproduces the December 24 reviews with their original calibration. Keep the updated calibration separate.

```sh
python3 Scripts/run-timeline.py runs/campaign-v1/recovery/seed-1
python3 Scripts/compare-trials.py runs/campaign-v1/control runs/campaign-v1/recovery \
    --out build/validation/resumed/repeat-paired
python3 Scripts/qualification.py --pair runs/campaign-v1/control runs/campaign-v1/recovery \
    --frozen build/validation/solo/calibration/frozen.json --out build/validation/resumed/repeat-original.json
```

## What the completed runs establish

| Final checkpoint | Updates | Samples | Stand, s | Slow and fast progress, m | Complete strides | Heading left and right, rad | Passed |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| Control 0 | 1,269 | 31,186,944 | 1.25 | −0.311, −0.476 | 0, 0 | +0.400, +0.868 | 0/16 |
| Control 1 | 1,428 | 35,094,528 | 1.57 | −0.279, −0.487 | 0, 4 | −1.620, −1.223 | 0/16 |
| Recovery 0 | 1,710 | 42,024,960 | 6.35 | −0.341, +0.111 | 1, 2 | +0.717, −0.078 | 0/16 |
| Recovery 1 | 1,782 | 43,794,432 | 10.00 | +0.097, +0.105 | 2, 3 | +0.012, +0.112 | 2/16 |

All four best checkpoints occurred at update 75. Each stood for 10 s and passed 2/16, with zero complete forward strides. Recovery improved the final scenario count on seed 1 alone. The paired verdict is **no result**. Standard flat failed physics. The remaining 29 combinations lack physics evidence. All 30 lack qualified human and video evidence.

Both pairs promoted at update 50. The first loss of standing occurred at 175 on seed 0 (9.09 s) and 225 on seed 1 (9.85 s). The first demotions were at 275 and 325 respectively. The recovery runs had five and four demotions. All nine restorations returned to 10 s of standing for the next three evaluations, but walking still failed. See `runs/campaign-v1/{control,recovery}/seed-{0,1}-timeline/timeline.csv` and the corresponding intervention logs.

The next isolated hypothesis is delayed promotion. The dry run in `build/validation/resumed/holdpromotion` changes only the consecutive standing passes from two to four relative to control. Check actual promotion times because the existing episode-length fallback still applies. Do not expand training to other bodies, courses or defaults until Standard passes. A changed build or input layout needs a fresh matched control.

## Viewport checks

The 27 December comparison uses the renderer at `82dca69` as its baseline. The SwiftPM executable had been rebuilt since 24 December. Results live in `build/validation/resumed/`. The initial `course-views/` set is invalid. Reusing a renderer across models with identical revision numbers retained a previous body and surface. In particular, the Realistic stair descent showed rough terrain and cut off the boots. Keep those failures for comparison.

After rebinding on model changes, 20 scene and terrain tests passed. The corrected `verified-views/` set and labeled `terrain-review.png` cover five characters and six conditions. Each capture checks the scene body names, every body position, terrain geometry and visible shell margins. Setup and the review now use the same camera. The floor and course share one tiled metre grid. A separate UV channel controls the fade, and a single directional light casts the long shadow. Gentle grades remain subtle from the entrance.

`baseline-stage/` and `updated-stage/` contain the matched 1920 × 1080 offscreen runs. Recompute `render-delta.json` from that evidence directory with `python3 compare-render.py baseline-stage updated-stage`. The script checks the recording hash, mesh vertex count, selected packet numbers and sample counts. See `playback-review.png` for frames 0, 60 and 119 of the two movies. These show an unsuccessful forward command.

| Mode | Baseline p95, ms | Updated p95, ms |
| --- | ---: | ---: |
| Playback | 4.550 | 5.097 |
| Playback with overlays | 4.507 | 3.886 |
| Orbit | 4.145 | 4.097 |
| Orbit with overlays | 4.069 | 3.487 |
| Paused | 4.365 | 3.810 |
| Paused with overlays | 3.895 | 3.640 |

Each mode includes 120 wall-time samples after 24 warmup frames. Neither run exceeded 16.67 ms in those samples. Clean playback regressed in this single pair. Repeat before drawing a performance conclusion. This excludes window presentation and concurrent training. Check GPU ownership and storage before repeating with new output names.

```sh
export NBS_GPU_TESTS=1
export NBS_PROFILE_RECORDING="$PWD/runs/campaign-v1/control/review-0/best/locomotion.nbframes"
export NBS_PROFILE_POSES=0,601,801,1080
NBS_PROFILE_FOLDER="$PWD/build/validation/resumed/current-stage" \
    swift test -c release -j 3 --no-parallel --filter StagePlaybackProfileTests
NBS_VIEWPORT_REVIEW="$PWD/build/validation/resumed/new-views" \
    swift test -c release -j 3 --no-parallel --filter renderCourseEntrances
```

Inspect the actual stills and movie. Use packet numbers, since the profile fixture's default descriptive labels may not fit this recording. The 30 setup views are reset poses. No movement, video or human-reference gate has been met. The new seed 983 recordings below include the index hashes. Use RecordedPolicyReplayTests for simulation, export and reference captures. Preserve failures and original timing. Calibrated sole clearance and compatible independent slope and stair takes are still missing. Keep the confirmation data separate.

## Release and standalone exports

The M5 Mac ran macOS 27.3 (26C62) and Xcode 27.3 (27C47). The Release app built locally and passed deep, strict signature verification. The bundled helper SHA-256 is `a5620a79ecfe68f34041dcbdba0af3c163b1857ef78f5b58c45e789d71b78a30`. This helper is for evaluation. Keep the campaign helper separate.

Evidence below is relative to `build/validation/resumed/`. Keep the local scripts and models with it.

- Both SwiftPM Release suites passed, with 227 and 398 tests reported and 28 GPU tests skipped in the CPU run. All 71 Python tests passed including the later replay checks. See `full-cpu.log`, `python-replay-2.log` and `release-1.log`.
- Six mirrored normalisation measurements had medians of 0.218 ms per explicit batch and 0.0856 ms with column statistics. In `interactions.json`, 180 requests had p95 scheduling and dispatch times of 4.094 and 0.347 ms, with no training in progress. Repeat with active training and a visible window.
- All ten untrained sensor fixtures, five bodies at both precisions, passed numerical checks across 1,185 route rows. Every nonflat route had nonzero sensor input. Maximum errors, rounded up, were 0.00000217 for Core ML Float32, 0.01423 for Float16 and 0.00000215 for ONNX. All ten failed movement. See `sensor-exports/results.json` and `build/solo-exports/resumed-fixtures`.
- Recalculation of the same six calibration files changed ankle lift. See `calibration/frozen.json`. Four flat takes have sufficient strides. Both rough takes remain incomplete. Do not compare the old checkpoint reports to this new calibration.

### Recovery seed 1, update 1,782

`check-recovery-exports.py` copies the latest reviewed checkpoint and unaided configuration into a fresh folder. It checks the checkpoint against the original run, exports both precisions and opens each copied bundle standalone. The earlier `resumed-trial` attempt stopped when Core ML could not create a temporary working folder. The completed attempt is in `recovery-u1782/` with matching models in `build/solo-exports/recovery-u1782/`. The CLI and independent verifier both return 1 for the rejected motion. Use a fresh name for a repeat.

```sh
.venv/evo_motion_py311/bin/python -B build/validation/resumed/check-recovery-exports.py repeat-u1782
python3 -B build/validation/resumed/audit-recovery-exports.py repeat-u1782
```

All 15 recording indexes matched the body, checkpoint, engine, source, report and recording bytes. The three suites used evaluation seed 983 with eight episodes, recording episode 0. Both native copies reproduced all three original reports and packet streams exactly. Core ML CPU and ONNX Runtime used 64 synthetic vectors per precision plus the indicated route rows.

| Precision | Route rows | Max Core ML error | Max ONNX error | Locomotion passes on Core ML |
| --- | ---: | ---: | ---: | --- |
| Float32 | 244 | 0.00000179 | 0.00000167 | Stand only |
| Float16 | 253 | 0.011936 | 0.00000167 | Stand and push |

The checkpoint and both native copies passed only stand. Float16 changed the push verdict and recorded 6,865 packets versus 6,844 for the other paths in locomotion. Neither forward speed nor either signed turn passed on any path. Numerical tolerances passed. No export qualifies. See `recovery-u1782/audit.json`, the per-precision `independent.txt` and the three reports per engine. The earlier seed 1 campaign review uses different evaluation starts.

### Matched replay and reward breakdown

Under `seed983-replay/`, the three directories `simulation`, `float32/coreml` and `float16/coreml` each contain the two full MP4s, receipt and audit. Each shows 481 frames from 0 through 8 seconds. The six videos passed source, packet, command and decoded timestamp checks. All three paths match the initial body transforms, camera, environment, episode and scenario seed for each speed. Run `zsh build/validation/resumed/audit-pairs.zsh` to verify again.

The two `*-review.png` sheets sample 0, 2, 4, 6 and 8 seconds in those three rows. Both feet and the full body remain visible. The torso leans back slightly and the body settles in place. There is no sustained forward gait. No independent reference was paired with these failures. The photos and movies do not certify a candidate.

| Simulation, episode 0 | Commanded distance | Pelvis displacement | Pelvis displacement in final 6 s | Mean tracking reward | Mean net reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slow | 4 m | 8.95 cm | 0.82 cm | 0.384 | 1.429 |
| Fast | 8 m | 10.12 cm | 0.78 cm | 0.023 | 1.064 |

The pelvis measure is horizontal endpoint separation. This differs from forward displacement averaged over all eight episodes, which was 5.93 cm and 9.94 cm. Both foot origins varied by less than 5.4 mm vertically across all six examples. These are body positions, not calibrated shoe clearance. The mean weighted terms in `rewards.json` omit the initial reset. Yaw tracking, uprightness, height and survival together contributed about 1.08 per step in both episodes. The near-stationary policy still earns a large fraction of the possible reward. This observation does not prove a cause. The `narrowtracking` arm changes the shared width for both planar speed and yaw. Account for that when testing turns. See `travel.py`, `rewards.py` and `seed983-replay/travel.json`.

## M5 backend comparison

On 27 December the bundled Release helper ran three independent benchmark processes under the shared machine lock. Each used 1,024 Standard environments, six physics threads, 24 rollout steps, 126 observations, two 256-wide hidden layers, 37 actions and 12,288 rows per update minibatch. All measured Core ML outputs stayed within the benchmark tolerances. The numbers below are medians. Collection includes the physics loop and charges one model refresh per rollout.

| Backend requested | Batch, ms | Refresh, ms | Collection, samples/s | Range across three processes |
| --- | ---: | ---: | ---: | ---: |
| Accelerate CPU | 0.687 | 0.152 | 61,069 | 50,270–61,886 |
| Core ML CPU | 0.525 | 64.629 | 52,676 | 51,700–52,734 |
| Core ML CPU and GPU | 0.873 | 131.712 | 44,716 | 42,625–44,787 |
| Core ML CPU and Neural Engine, Float16 | 0.313 | 61.360 | 52,584 | 32,227–53,134 |

The Neural Engine configuration gave the fastest inference. Refresh took 361.45 ms on its first measurement and 61.36 and 58.75 ms on the repeats. This benchmark uses the same test weights. Training would publish different weights. The plan assigned the three linear operations to the Neural Engine, with other operations split across CPU and Neural Engine. No hardware dispatch trace was taken. The MPSGraph update measured 13.29 ms per synthetic minibatch at the median. There is no separate measurement of M5 GPU neural accelerator utilisation.

Keep Accelerate for training collection and the GPU for updates. Accelerate won two runs, Core ML CPU the third. This compares deterministic collection and synthetic updates separately. It cannot predict training convergence or establish throughput for stochastic training. The older `build/validation/solo/ane-under-load.json` used different load and omitted the GPU. Retain it separately.

The three reports and logs are in `build/validation/resumed/compute/`. Recalculate the table with `python3 -B build/validation/resumed/compare-compute.py`. Repeat the following with fresh destinations and the shared GPU reserved.

```sh
NBS_GPU_TESTS=1 NBS_ANE_TESTS=1 "$cli" benchmark --character humanoid \
    --counts 1024 --seconds 0.6 --threads 6 --minibatch-rows 12288 --out "$newReport"
```

## Isolated launch

The last successful Release verification and full CPU test run predate the window receipt change. The standalone check script passed type checking. I withdrew the queued recheck while it was still waiting for the shared machine. It started no build, app or tests. No Studio job remains queued from this session. Rebuild from this checkpoint before testing the new window receipt. Keep the saved Release and replay results associated with the original helper hash above.

The external probes under `isolated-launch*` created a fresh library and saw the test process exit. The compositor exposed only a 123 × 128 surface. The accessibility query returned the application role instead of usable window geometry. Neither observation verified the size of the editor.

The opt-in `Scripts/check-window.swift` test launches the app twice with an empty temporary library under a new output directory. The second process uses the first process's library. Each must publish its own PID, appearance and content size from AppKit, then quit normally. The script refuses to start if the same bundle identifier is open. This tests launch and relaunch, without checking user documents or certifying visible pixels.

After checking free space and obtaining the shared machine reservation, run from the repository root with both Studios closed.

```sh
set -e
xcodebuild -project "Neural Biped Studio.xcodeproj" -scheme "Neural Biped Studio" \
    -configuration Release -jobs 3 -destination 'platform=macOS,arch=arm64' \
    -derivedDataPath "$PWD/build/xcode" -quiet build
app="$PWD/build/xcode/Build/Products/Release/Neural Biped Studio.app"
codesign --verify --deep --strict "$app"
swift Scripts/check-window.swift "$app" "$PWD/build/validation/resumed/native-window-repeat"
swift test -c release -j 3 --no-parallel
```

The receipt is enabled only when `NBS_VERIFY_WINDOW=1` and the explicit `NBS_LIBRARY_PATH` names a private `nbs-window-test-*` directory. No export, deletion or quit command is exposed by the application. The external test requests a normal quit only for its own newly launched instance.

## Remaining work

- Exercise isolated Release windows, relaunch, document recovery and export. Keep original documents and the frozen training helper unchanged. Repeat the GPU tests one job at a time.
- Compare live editing and unattended training once storage permits another matched trial. Keep the protected qualification time intact.
- Git excludes local runs, caches, copied models and build evidence. These files are needed for the resumption above. No private cloud destination for these repositories was specified or verified. No public release or push was requested.
