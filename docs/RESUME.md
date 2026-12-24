# Solo checkpoint · 24 December 2026

The owner paused the [two-studio roadmap](https://chatgpt.com/space/page_2bb2f1172e8c819186dac15dca5645d9). Resume only when requested, working solo. Start on main. The starting Biped revision was `4f4a85e`. Preserve the separate pre-existing edit to CLAUDE.md. The companion checkout is Neural Motion Studio, with its own docs/RESUME.md. See [terrain and export instructions](TERRAIN.md).

## Check the last job first

At 02:46 UTC the fourth and last scheduled job, Standard recovery seed 1, was running under `runs/campaign-v1/recovery/seed-1`. It started at 02:39:42 UTC with a 30-minute limit, a checkpoint every ten updates or 120 seconds and an automatic independent review at exit. This job has no viewer server. No interrupt was sent and no further run is queued. Its actual outcome must be read from disk. Do not start another GPU job, rerun the pair, change its files or clean its build folder while it is active.

1. Check free space with `df -Pk .`, processes, `runs/campaign-v1/training.jsonl`, the last status.json, `recovery/summary-1.json` and `recovery/review-1/results.json`. Missing closure of a ledger entry requires reconciliation before another launch. Preserve unfinished evidence.
2. The campaign allows up to 24 active training hours including failed attempts. Protect 15 hours for qualification. Three closed jobs consumed 5,409.55 seconds. Use the ledger for the fourth. Keep one GPU job at a time and at least 40 GB free before training. The immutable helper is `build/campaign/flat-v1/neural-biped`, SHA-256 `0be0199d8117b6a6b3f7fc28c59aa58acf505ac72c4b4b328a8f3f4620a69e2f`. The control uses `runs/flat-1024/control-0/run.json`, 1,024 environments and six threads. Recovery changes only restoration at demotion. Neither uses promotion restoration or early stopping on success.
3. If the fourth job and its review completed, run the commands below. Use fresh output names if results already exist. Qualification exits 1 for an unqualified candidate.

```sh
python3 Scripts/run-timeline.py runs/campaign-v1/recovery/seed-1
python3 Scripts/compare-trials.py runs/campaign-v1/control runs/campaign-v1/recovery \
    --out build/validation/solo/paired
python3 Scripts/qualification.py --pair runs/campaign-v1/control runs/campaign-v1/recovery \
    --frozen build/validation/solo/calibration/frozen.json --out build/validation/solo/qualification.json
```

## What the completed runs establish

| Final checkpoint | Updates | Samples | Stand, s | Slow and fast progress, m | Complete strides | Heading left and right, rad | Passed |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| Control 0 | 1,269 | 31,186,944 | 1.25 | −0.311, −0.476 | 0, 0 | +0.400, +0.868 | 0/16 |
| Control 1 | 1,428 | 35,094,528 | 1.57 | −0.279, −0.487 | 0, 4 | −1.620, −1.223 | 0/16 |
| Recovery 0 | 1,710 | 42,024,960 | 6.35 | −0.341, +0.111 | 1, 2 | +0.717, −0.078 | 0/16 |

All three best checkpoints occurred at update 75. Each stood for 10 s and passed 2/16, with zero complete forward strides. Seed 0 lost standing stability after promotion, despite rising training return. At update 175 standing survival first dropped to 9.09 s, then recovered briefly before falling to 6.65 s at 225. Recovery restored the update-25 policy with fresh Adam moments at update 275. It stood again and regressed again. See each seed's timeline.csv and interventions.jsonl. Compare at common updates and inspect the second recovery seed before deciding on the next isolated test. Do not expand training to other bodies, courses or defaults until Standard passes the approved gate. A changed build or input layout needs a fresh matched control.

## First rendering work on resumption

Preserve the existing SwiftPM Release test executable until the before capture. It predates the viewport changes. Verify that it is still available before using it. The current Debug tests already include the new preview. After the GPU is idle, check the validation budget, then use identical packet indices for both captures.

```sh
export NBS_GPU_TESTS=1
export NBS_PROFILE_RECORDING="$PWD/runs/campaign-v1/control/review-0/best/locomotion.nbframes"
export NBS_PROFILE_POSES=0,601,801,1080
NBS_PROFILE_FOLDER="$PWD/build/validation/solo/before-stage" \
    swift test -c release -j 3 --skip-build --no-parallel --filter StagePlaybackProfileTests
NBS_PROFILE_FOLDER="$PWD/build/validation/solo/after-stage" \
    swift test -c release -j 3 --no-parallel --filter StagePlaybackProfileTests
NBS_VIEWPORT_REVIEW="$PWD/build/validation/solo/course-views" \
    swift test -c release -j 3 --no-parallel --filter renderCourseEntrances
```

Inspect the actual stills and movie. Use packet numbers, since the profile fixture's default descriptive labels may not fit this recording. The 30 setup views are reset poses. No movement, video or human-reference gate has been met. Repeat the evaluation with the rebuilt CLI to include the new index hashes. Use RecordedPolicyReplayTests for simulation, export and reference captures. Preserve failures and original timing. Calibrated sole clearance and compatible independent slope and stair takes are still missing. Keep the confirmation data separate.

## Local checks and remaining work

- Swift CPU checks passed for the 30 neutral setups, camera and shading (26 tests), index and export handling (35 tests), and mirrored statistics and terrain sensors (15 tests). All 62 Python script tests passed. See `build/validation/solo/{setup-preview3,record-source-3,mirror-moments,scripts-settings-2}.log`. The newest changes still need the full Swift, Xcode Release, signature and isolated UI passes. Use the build-only script option `--build-only`. Do not replace the frozen helper.
- The earlier signed Release tool produced `build/validation/solo/probes-3/results.json`. Ten untrained sensor fixtures across all five bodies and two precisions passed numerical comparisons and failed movement as expected. Maximum errors were 0.00000217 for Core ML Float32, 0.01423 for Float16 and 0.00000215 for ONNX. The real Standard update-75 exports, reports and paired recordings are in `build/solo-exports/trial-export-2` and `build/validation/solo/trial-export-2`. The earlier trial-export-1 recordings and probes-1 and probes-2 reports preserve the debugging history.
- On the local M5, PPO updates use MPSGraph. The under-load diagnostic `build/validation/solo/ane-under-load.json` preferred the Neural Engine for three linear layers. With a model refresh every 24 steps, the measured collection proxy was about 23,613 samples/s versus 24,455 for Accelerate. A device plan does not establish actual dispatch. Keep the existing backend. Once idle, repeat with both NBS_GPU_TESTS and NBS_ANE_TESTS set to 1, 1,024 environments, six threads and 12,288 minibatch rows. Measure the full trainer separately. Time the new mirror optimisation with NBS_NORMALIZER_TIMING=1 and the timeMirroredMoments test. Compare idle timedSessionInteractions with active-interactions.json.
- Git excludes local runs, caches, copied models and build evidence. These files are needed for the resumption above. No private cloud destination for these repositories was specified or verified. No public release or push was requested.
