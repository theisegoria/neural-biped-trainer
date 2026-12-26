# Preview, train and verify a body

## Inspect the starting pose

Select a project or an editable draft. In **Setup**, choose Standard, Minimal, Heavy, Realistic or Fingered. Choose **Terrain** and a layout seed. The **Setup pose** label means the viewport shows a single neutral MuJoCo reset with no policy and no simulated steps. Changing rewards does not rebuild the pose. Camera, body style and diagnostics are independent of training.

Choose **All surfaces** to train a single policy with six kinds of workers. Use **Preview surface** to inspect an entrance. During a live mixed run **Watch surface** switches the displayed worker. It leaves the controller, rewards and training course assignments alone. The first six workers have stable assignments in this order.

| Worker | Surface | Geometry |
| --- | --- | --- |
| 0 | Flat | Level plane |
| 1 | Uneven crossing | Seeded field with level approaches |
| 2 and 3 | Uphill and downhill | 3.2 m incline with a rise or fall of 0.28 to 0.60 m |
| 4 and 5 | Stairs up and down | Six 0.32 m treads with 0.09 to 0.16 m risers |

Each directed course begins after a 0.8 to 1.4 m approach. Downhill and descending starts are elevated. The original plane lies below the route. **Rough** retains the older height field. The viewport uses the physics triangle split and stair boxes. The brighter strips identify the edges of the treads. They add no collision geometry. A large grid square is 1 m, with 0.25 m subdivisions. The follow camera tracks the supporting surface so that a fall remains visible. Inspect a foot or a riser in side view.

## Host observation contract

**Sense ground heights** is required on the new courses. It can also be enabled on a new flat run. A checkpoint trained without these inputs keeps its existing layout. Start a separate run to change the layout. Read the ordered observation segments, action names, character hash, environment and clock from the exported policy manifest. Two bodies can have the same action count.

Version 1 adds 35 Float32 values in metres at the end of the observation, after any gait clock inputs. In physics coordinates +Z is up. Let p be the root's horizontal position and f its unit horizontal forward direction. Left is (-f.y, f.x). For each forward offset in the outer loop and left offset in the inner loop, sample the height of the supporting surface at p + forward × f + left × (-f.y, f.x). Subtract ground height at p. Pass the differences in metres into the policy, which applies its own normalisation. A flat plane produces exactly 35 zeros.

| Index | Offsets in metres |
| --- | --- |
| Row | −0.24, 0, 0.24, 0.48, 0.72, 0.96, 1.20 |
| Column | −0.30, −0.15, 0, 0.15, 0.30 |

Mirror by reversing each five-element row. Do not negate heights. Use `TerrainSurface.samples(at:heading:)` and `TerrainSensing.validate(samples:)` to check inputs. Refuse unknown versions, missing or nonfinite values. The mapped action order and sensor dimensions must match the body. Adding a sensor supplies information. Traversal still needs to be learned and verified.

## Transfer and export

Use the helper embedded in the local Release app. Use new output directories. Replace the example paths with your files.

```sh
cli="build/xcode/Build/Products/Release/Neural Biped Studio.app/Contents/MacOS/neural-biped"
"$cli" reference walk.nbref --character humanoid-minimal --out replay
"$cli" reference walk.nbref --character humanoid-minimal --draft draft
"$cli" reference-metrics walk.nbref > walk.metrics.json
```

The replay preserves the take. The separate draft requires a complete stride and embeds the mapping for that character. A recording with no complete stride can still be replayed. The five registry keys are `humanoid`, `humanoid-minimal`, `humanoid-heavy`, `humanoid-realistic` and `humanoid-fingered`.

`reference-metrics` sums elapsed time inside each take. Two frames contribute one 1/60-second interval to time and speed. A single frame contributes neither, and changing takes adds no travel. The source hip range follows continuous turns within a take, so a small rotation through ±π counts as a small movement. These measurements use the original recording before any joint limits are applied.

Both `reference-metrics` and the evaluation gait analyser count a step between consecutive single-foot landings on opposite sides. When both feet land on the same sample, the order is unknown. The intervals into and out of that landing are excluded from step measurements. The strikes still count toward each foot's stride, stance and support measures. A take with only simultaneous landings has no measured step asymmetry. Recompute affected comparisons before using older reports for qualification.

The recording and the simulated gait report measure `gait.measured.ankleLift` over the middle third of each complete swing lasting at least three frames. Count toe-off as phase zero and touchdown as phase one. Include samples from ⅓ through ⅔, rounding the edges inward. A five-frame swing contributes offsets 2 and 3. Lift is the minimum ankle height above the line between the last planted sample and touchdown, divided by leg length.

The simulation also reports `gait.swingClearance` over the same swing phases, relative to the foot's median stance height after warmup. A landing on the first analysed frame counts as a strike, but only later landings have a pre-impact speed inside the analysis window. Regenerate affected reference metrics, calibrations and evaluation reports before comparing with older runs.

For a sensor-enabled run, choose evaluation and layout seeds withheld from training. Repeat for the other precision. Use each engine with the same suite, seeds and episode number. For a legacy flat checkpoint omit the layout seed. The commands below show an example for one episode of one suite.

```sh
"$cli" export --run "$RUN" --checkpoint latest --precision float32 --out bundle \
  --evaluation-seed 983 --layout-seed 215 --episodes 8 --json
"$cli" evaluate --policy bundle --engine coreml --suite locomotion --episodes 8 \
  --evaluation-seed 983 --layout-seed 215 --record-episode 0 \
  --record export.nbframes --out export.json
"$cli" evaluate --run "$RUN" --checkpoint latest --suite locomotion --episodes 8 \
  --evaluation-seed 983 --layout-seed 215 --record-episode 0 \
  --record simulation.nbframes --out simulation.json
python3 Scripts/formats/verify-export.py bundle
```

Exit 1 means a completed check rejected the candidate. Read both `validation.json` and `evaluation.json`. The Python verifier needs NumPy, ONNX and ONNX Runtime. It verifies the converted graph on the original 64 vectors and on actual route observations. Also run `natural-locomotion` and `signed-turns`. The 16 original movement scenarios remain mandatory. A sensing policy also faces five directed courses. Each requires at least seven of eight traversals with a stable exit, speed changes and no fall or reset. The signed suite measures both turn directions separately.

## Evidence

`Scripts/review-checkpoints.py` reopens copies of best and latest with assistance, reference stride and reference starting poses removed. Keep the source configuration and intervention log. `Scripts/compare-trials.py` checks the effective settings and checkpoint bytes, including the settings allowed to differ for each comparison. `Scripts/qualification.py` produces a 30-row scorecard. Only rows passing physics, independent human motion and reviewed matched video with a confirmed paired improvement can qualify.

Keep the recording, its adjacent `.index.json` and the evaluation report together. The index stores the episode, scenario seed and terrain. New CLI evaluations add role, engine, body, report, source and recording hashes and available training metadata. The replay capture writes packet indices and presentation timestamps. It includes the terminal frame. A reference is a kinematic replay. Never use a reference or setup view as proof of balance. A missing independent reference, unmeasured sole clearance or an unmatched video leaves that check unverified.
