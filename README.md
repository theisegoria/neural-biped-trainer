# Neural Biped Trainer

Neural Biped Trainer is a standalone macOS workbench and Python worker for
training neural humanoid and biped animation policies. The native app is a
macOS 26 SwiftUI + Metal interface with Liquid Glass surfaces, a full humanoid
readiness gate, live MuJoCo visualizer stream support, Apple Silicon hardware
profiles, and policy export/validation tooling.

The source keeps the internal package path `tools/evo_motion_trainer` so the
native app, Python worker, scripts, and tests all use the same module namespace:
`tools.evo_motion_trainer`.

## Build The App

```sh
cd tools/evo_motion_trainer/macos
./script/build_and_run.sh --build-only
./script/build_and_run.sh
```

## Test

```sh
cd tools/evo_motion_trainer/macos
swift test

cd ../../..
tools/evo_motion_trainer/scripts/bootstrap_worker_env.sh
.venv/evo_motion_py311/bin/python -m pytest tools/evo_motion_trainer/tests/test_worker_smoke.py
```

The Python worker requires Python 3.11 and optional Apple Silicon MPS support
for real training. See `tools/evo_motion_trainer/README.md` for worker commands,
policy bundle layout, and runtime integration notes.
