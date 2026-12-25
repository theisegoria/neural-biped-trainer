# Can the seed-0 humanoid walk and turn?

**No.** The best checkpoint stayed upright through the forward-walking tests but barely moved. The final checkpoint fell in both walking tests and both signed turn tests. Neither checkpoint produced sustained unassisted locomotion.

## Run and checks

The native trainer ran for 1,800.19 seconds on an Apple M5, macOS 27.2.1, with 64 environments on four physics threads, a 24-step rollout and seed 0. It completed 7,056 PPO updates and collected 10,838,016 environment samples. Preflight found that the untrained humanoid could stand unaided. The trainer left balance assistance off for the entire run. Evaluation also disabled assistance. Builds and tests ran on the same Mac, so the elapsed time measures this session’s throughput.

Training used the alpha.6 locomotion gates. After training, we preserved the weights and evaluated both the trainer-selected best (update 150) and final (update 7,056) checkpoints. Each full evaluation used eight seeded episodes per scenario. A separate probe changed only the sign of the turn command and kept the same initial seeds. All clips replay the recorded physics transforms of episode zero.

| Unassisted check | Best checkpoint | Final checkpoint |
| --- | ---: | ---: |
| Original evaluator | 3 / 16 passed | 0 / 16 passed |
| Corrected evaluator | 1 / 16 passed (stand) | 0 / 16 passed |
| Stand, mean survival out of 10 s | 9.13 s | 1.10 s |
| Slow walk, 0.50 m/s target, mean planar error | 0.500 m/s | 0.775 m/s |
| Fast walk, 1.00 m/s target, mean planar error | 0.997 m/s | 1.216 m/s |
| Slow / fast walk, mean survival out of 8 s | 8.00 / 8.00 s | 0.71 / 0.88 s |
| Complete slow / fast strides pooled across eight episodes | 1 / 0 | 0 / 2 |

In the best checkpoint’s recorded slow walk, the pelvis moved **1.3 cm backward** along its starting heading over eight seconds. The command called for 4 m forward. In the fast walk it advanced **5.5 cm** out of 8 m commanded.

| Turn on the spot, target ±0.48 rad/s for 8 s | Mean absolute yaw-rate error | Mean survival | Passed |
| --- | ---: | ---: | --- |
| Best, left | 0.482 rad/s | 8.00 s | No |
| Best, right | 0.483 rad/s | 6.83 s | No |
| Final, left | 1.400 rad/s | 1.61 s | No |
| Final, right | 1.528 rad/s | 0.99 s | No |

The best checkpoint’s recorded left turn rotated 0.233 radians (13°) out of 3.84 commanded (220°). The turn error limit was 0.24 rad/s.

## What the baseline exposed

The original evaluator also passed the best checkpoint on sidestepping and command changes. A 0.240 m/s sidestep passed with 0.238 m/s of tracking error. The revised evaluator caps constant-motion error at half the requested magnitude while retaining the character-scaled absolute limit. Mixed commands now check each active direction and interval completion. Evaluating the same saved weights removed both false positives.

The curriculum promoted at updates 50 and 350, then demoted at 275 and 925. All subsequent standing evaluations failed. The supervisor continued training because its numerical-health checks could remain healthy while task performance declined. On demotion the trainer retains the current weights and optimizer. Its single best checkpoint is ranked by curriculum stage and pass fraction.

**Next experiment.** Keep an independently evaluated standing checkpoint. After a sustained regression, compare restoring that checkpoint with the current demotion behavior under the same seed and time budget. Record standing retention, actual directional progress and complete strides. If standing is retained and walking still stalls, compare locomotion reward and exploration settings one at a time. A second seed is needed before generalizing a result from this run.

## Reproduce and inspect

The [release evidence archive](https://github.com/theisegoria/neural-biped-trainer/releases/download/v0.1.0-alpha.9/seed-0-baseline.zip) contains the native settings, both checkpoints, metrics, reports, indexed recordings and the signed-turn probe. Open the archive’s parent folder as a Studio library after extraction. Select **Humanoid seed 0** and use the scenario menu above the replay scrubber.

To repeat the training conditions, build the alpha.6 helper and run the following command against a fresh run directory. Use the current helper to apply the corrected motion checks to the resulting weights.

```sh
neural-biped train --run runs/repeat --character humanoid --seed 0 --environments 64 --threads 4 --budget-minutes 30
neural-biped evaluate --run runs/repeat --checkpoint best --episodes 8
neural-biped evaluate --run runs/repeat --checkpoint latest --episodes 8
```

The [best slow walk](https://github.com/theisegoria/neural-biped-trainer/releases/download/v0.1.0-alpha.9/best-slow-walk.mp4), [best left turn](https://github.com/theisegoria/neural-biped-trainer/releases/download/v0.1.0-alpha.9/best-turn.mp4) and [final slow walk](https://github.com/theisegoria/neural-biped-trainer/releases/download/v0.1.0-alpha.9/final-slow-walk.mp4) show the actor at simulation speed. A failed episode’s recording ends at the last live frame before the simulator resets.

## Restore-on-demotion A/B

Use the same native humanoid configuration for both arms. Copy a baseline run.json to control.json, remove checkpoints.recoverVerifiedPromotions and leave demotion.restoreStageBest absent. In recovery.json change only restoreStageBest to true in each existing curriculum demotion rule. Set budget.stopOnPass to false in both. Each seed needs both arms. Write to fresh run folders.

```sh
for seed in 0 1; do
  for arm in control recovery; do
    swift run -c release neural-biped train --run "runs/stage-best/$arm-$seed" --config "$arm.json" --seed "$seed" --threads 4 --budget-minutes 30
  done
done
```

Evaluate best and latest with `Scripts/review-checkpoints.py`. Record standing survival, forward displacement, complete strides, left and right signed heading changes, pass counts, updates and samples. Compare the final checkpoint within each seed. The earlier verified-promotion experiment saves the weights at promotion. This variant saves the first checkpoint to reach each higher independent stage score. Both restore learning parameters and normalisers with fresh Adam moments.

### Seed 0 result (13 December 2026)

One seed only, at commit b764339, native humanoid, 4 threads, 30 minutes per arm, run one after the other on a base M5. Seed 1 has not been run, so this is an observation and not a comparison.

| | Control | Recovery (`restoreStageBest`) |
| --- | ---: | ---: |
| Updates | 12,138 | 10,071 |
| Samples | 18,643,968 | 15,469,056 |
| Samples per second | 6,487 | 5,582 |
| Promotions to assisted walking | 2 | 31 |
| Steps back to assisted standing | 2 | 30 |
| Final stage | assisted standing | assisted walking |
| Best checkpoint (update) | 75 | 75 |
| Scenarios passed, best | stand | stand |
| Scenarios passed, latest | none | none |

Final (latest) checkpoint, assistance off, from `Scripts/review-checkpoints.py`:

| Measure | Control | Recovery |
| --- | ---: | ---: |
| Stand: mean survival of 10 s | 1.14 s (0 of 8 episodes) | 4.61 s (25%) |
| Slow walk: mean survival of 8 s | 1.14 s (0%) | 5.94 s (62.5%) |
| Slow walk: forward displacement | 0.27 m | 0.14 m |
| Slow walk: complete strides | 1 | 5 |
| Fast walk: forward displacement | 0.14 m | 0.15 m |
| Turn left: heading change | 0.43 rad (survival 1.61 s) | -0.09 rad (survival 7.23 s) |
| Turn right: heading change | -0.83 rad (survival 1.59 s) | 0.15 rad (survival 6.10 s) |

The best checkpoint is from update 75 in both arms and behaves the same: it stands for the full 10 s and does not walk (0.015 m in the slow walk, no strides). After that the control arm stepped back twice, stayed in assisted standing and ended with a policy that falls within about a second. The recovery arm restored the stage-best weights at each of its 30 steps back and was promoted again each time; its final policy stays up longer but still passes no scenario and does not walk. Neither arm meets the Phase 1 exit. The recovery arm ran 14% fewer samples per second, so the arms did not see the same number of samples.

## Batch size (14 December 2026)

The 30-minute baseline runs above used 64 environments: 1,536 samples an update, in four minibatches of 384 rows.
Their metrics show the KL-adaptive learning rate at 2.6e-5 by update 10 and near 3e-6 for most of the run, gradient
norms above 1,000, and about 6,500 samples a second overall against 52,000 for collection alone.

Four-minute runs, built-in humanoid, seed 0, default curriculum, on the development M5 while other work used the
machine (so the sample counts are lower bounds and not a clean throughput measurement):

| Environments (threads) | Samples | Updates | Learning rate at the end | Gradient norm at the end | Stage reached | Last evaluation |
|---|---|---|---|---|---|---|
| 64 (4) | 1.86 million | 1,217 | 1.8e-5 | 152 | assisted-standing | 0 of 1 |
| 1,024 (10) | 4.18 million | 170 | 8.9e-5 | 21 | assisted-walking | 1 of 5 |

The larger batch is now the default (`RunConfiguration.defaultEnvironmentCount`). Not done: other counts (256, 512,
2,048), a second seed, equal thread counts, and a 30-minute run at the new default. Neither four-minute run walks.

The dry run's memory check used to count the whole arena MuJoCo reserves for each environment (16.7 GB for 1,024
humanoids) and refused this size under the default budget; the process peaked at 0.97 GB. The estimate now counts
three times the arena a hundred steps use, and gives 1.07 GB.

## Matched trials at 1,024 environments

Use a fresh output directory per pair and the same built Release helper for the entire comparison.
The input is the unmodified humanoid control’s `run.json`. Each pair uses seeds 0 and 1, preserves
the thread count and caps training at 30 minutes per seed. The standard comparison uses six physics
threads. Keep one GPU job active. Omitting `--run` writes just the two proposed configurations.

```sh
python3 Scripts/walk-trials.py runs/flat-1024/control-0/run.json runs/control-pair --arm control --run
python3 Scripts/walk-trials.py runs/flat-1024/control-0/run.json runs/recovery-pair --arm recovery --run
```

Compare each further arm directly with control. The tracking arm increases only the linear tracking
weight by 50%. Exploration doubles the Gaussian entropy bonus. Imitation keeps the control settings
and requires an additional `--reference Switchback.nbref`. Avoid carrying a modified arm's settings
into the other experiments. Results in `summary-0.json` and `summary-1.json` include both checkpoints,
wall time and samples per second. Each evaluation uses eight episodes per scenario.

The experiment view checks each compared seed against the summaries in the current library.
This includes the optional confirmation seed through 18446744073709551615. Report keys and
filenames must use the same unsigned decimal spelling the scripts write, without leading zeros
or signs. An invalid key prevents Studio from showing a verdict. New
`comparison.json` files identify the exact bytes of each `summary-N.json` with `summarySHA256`.
Older reports use the saved run and checkpoint figures. If a summary changes or goes missing,
Studio shows the current arm rows and hides the old verdict. Run `Scripts/compare-trials.py` again
to update the report. When the control is outside the library, Studio labels the saved rows and
withholds the verdict until both experiments are available. The library checks summaries only.
The comparison script verifies the actual checkpoint files and effective settings.

The flat-ground check requires standing, slow and fast forward tracking, complete strides and both
turn directions at the original thresholds. The full locomotion suite remains the export gate.
Retain negative results and never infer reproducibility from a single run.

## December 15 control

The Release helper built at `444f0a5` ran the native humanoid with seed 0, 1,024 environments, six
physics threads and the standard command ranges. Balance assistance was off from the start.
It processed 40,083,456 samples in 1,631 updates and 1,800.16 seconds, averaging 22,267 samples/s.
Other compilation and software tests shared the machine. Use the throughput as a run observation.
This run predates the new stride-matching objective.

The trainer promoted to walking after update 50, then stepped back at update 275. It did not regain
standing. The supervisor reported action saturation late in the run. The checkpoint review used eight
episodes per scenario, with assistance off for locomotion, natural locomotion and signed turns.

| Check | Best, update 75 | Final, update 1,631 |
|---|---:|---:|
| Scenarios passed | 2 of 16 (stand and push) | 0 of 16 |
| Standing survival, seconds | 10.00 | 1.21 |
| Slow forward displacement, metres | 0.058 | −0.274 |
| Fast forward displacement, metres | 0.069 | −0.587 |
| Slow / fast complete strides | 0 / 0 | 0 / 2 |
| Left / right heading change, radians | −0.015 / 0.035 | 0.173 / 1.028 |

Neither checkpoint walked or turned on command. Run control and recovery with the same helper and
both seeds before comparing reward or exploration changes. The new reference objective also needs a
matched trial. The 360-frame Switchback replay showed a 7.50 m kinematic path with a maximum root
mapping error below 0.000001 m. That path came from the imported poses.

## Retention timeline (December 2026)

`Scripts/run-timeline.py` rebuilt a per-update timeline of three finished runs from their own logs. The runs
are the December 15 control (`runs/flat-1024/control-0`, 24,576 samples an update) and the two December 13
runs (`runs/stage-best/control-0` and `recovery-0`, 1,536 samples an update). Each finding below names the
columns it rests on.

The stage comes from `log.txt`. Three things are not logged per update: action saturation, the minimum and
maximum log-std, and the assist strength. Each `timeline.md` lists what is missing. All three runs logged
`assist-not-needed` at the start, so the "assisted" stages trained without assistance. Evaluations
every 25 updates cover only the current stage's scenarios: stand in assisted-standing, five scenarios in
assisted-walking.

### December 15 control

- **Standing held before promotion.** The stand scenario passed at the first two evaluations: update 25
  (614,400 samples) and update 50 (1,228,800). Two passes in a row is the default promotion rule, so the run
  promoted after update 50. Standing was held for one evaluation interval past its first pass (25 updates,
  614,400 samples), and the run had 1,228,800 samples in all before promotion. Columns: `eval.stand.passed`,
  `samples`, `curriculumEvent`.
- **The walking stage, updates 51 to 275.** Stand kept passing through update 200 (survival 1.0, except
  0.875 at 175). Slow walking never passed: forward displacement was 0.06 to 0.15 m per episode. Stand
  survival then fell to 0.5 at updates 225 and 250 and to 0.25 at 275, and the run stepped back after the
  275 evaluation. Over the same stretch, training episodes grew longer (106 steps at update 55, 337 at 270)
  and returns rose (111 to 449). The evaluation of standing declined while the training numbers improved.
  Columns: `eval.stand.survivalFraction`, `eval.walk-forward-slow.*`, `meanEpisodeLength`, `meanReturn`.
- **After the step back.** Stand passed once more, at update 325, and failed all 52 later evaluations. Training
  episode length fell from 268 steps (update 300) to 150 (500), 92 (800) and 59 (1,631); return fell from
  396 to 49. Training performance declined steadily over the remaining 1,355 updates, all in the easier stage.
- **Saturation came after the step back, not before.** The only `action-saturation` interventions are
  at updates 1,385 to 1,396 (50% of actions at their limits), about 1,100 updates after the step back. The
  supervisor's saturation signal did not rise before it. A rise below the intervention threshold would
  not show, because saturation is not logged per update.
- **Learning rate, updates 50 to 400.** It was 8.89e-5 from update 4 to update 170 and did not change at the
  promotion. From update 171 to 363 it moved between 3.95e-5 and 5.93e-5 in steps of ×2/3 and ×3/2: it rose
  to 5.93e-5 at update 272, three updates before the step back, as it had at 217 and 238. From 363 it was
  3.95e-5. It then fell to 2.63e-5 by 500, 1.17e-5 at 800 and 3.5e-6 at the end (282 changes in all). It
  did not spike at either event. Column: `learningRate`.
- **Log-std, updates 50 to 400.** It declined steadily: −1.205 at update 50, −1.224 at 100, −1.256 at 200,
  −1.275 at 275, −1.309 at 400 and −1.472 at the end. There was no jump at either event, and exploration
  narrowed slowly rather than collapsing. Column: `meanLogStd`, derived from the logged entropy (exact
  formula in `timeline.md`).
- **Gradient norm rose while the learning rate fell.** It was 3.9 at update 50, 9.5 at 100, 35 at 200, 46
  at 275, 59 at 400, 137 at 800 and 431 at the end. Value loss was about 0.07 around the step back. These
  are observations only; the logs do not show what drives them. Columns: `gradientNorm`, `valueLoss`.

### December 13 runs, 64 environments

- **Promotion took 16 times fewer samples.** Both runs passed stand at updates 25 and 50 and promoted
  after update 50, at 76,800 samples (38,400 after the first pass), against 1,228,800 on December 15. The
  promotion rule counts evaluations, not samples.
- **The learning rate dropped at once.** It fell from 2e-4 to 2.63e-5 within the first six updates
  (five ×2/3 steps), whereas on December 15 it held at 8.89e-5 until update 170.
- **control-0.** It stepped back after update 275 (stand survival 0 at 225), promoted again after 350,
  and stepped back after 925 (survival 0.875, 0.625 and 0.25 at updates 850 to 900). Stand never passed
  after 850, so the run made no further promotion in 12,138 updates. Its 59 `action-saturation`
  interventions start at update 3,412, long after the last step back.
- **recovery-0.** It had 61 curriculum events: promotion followed by step back, over and over. After each
  step back the restored stage-best checkpoint shows up in the logs: log-std returns to about −1.200 and
  episode length to about 93 within 25 updates, where control-0 carried on from where it was. All 30
  step backs were followed by a promotion 50 updates later. Before every one of them, stand survival
  was below 1.0 in at least one of the three evaluations leading up to it (for example 0.875, 0.625
  and 0 at updates 475 to 525). There were no saturation
  interventions. The run ended in assisted-walking and never reached the walking stage.

### What changed first

Around every step back in the three runs, the order is the same:

1. The stand evaluation's survival declines over one to three evaluations (25 to 75 updates). Training
   episode length over the 25 updates before the step back stays within about 10% of the 25 before
   that, or rises.
2. The step back follows.
3. What follows depends on the run. On December 15, training episode length fell from 303 to 224 over
   the next 25 updates and kept falling. In the December 13 control it changed little (138 before
   and after the step back at 275; 146 and 137 at 925). In the recovery run it dropped to about 93,
   because the stage-best checkpoint was restored.

Log-std shows no change at the events. Neither does the learning rate, apart from its usual movements: on
December 15 it rose three updates before the step back, one of seven such rises between updates 171 and
363. Saturation interventions came 1,000 or more updates later, or never. This holds for all 33 step backs
(1, 2 and 30): the lowest ratio of the two 25-update episode-length means is 0.92.

The data does not show why standing degrades during the walking stage. It shows three things:
- standing degrades there before the training numbers do;
- the supervisor's signals do not register the decline;
- at 1,024 environments, promotion comes after many more samples and the learning rate stays higher for
  longer than at 64 environments.

### Standing-still share of the reward

The NBU-04 test (`StandingStillRewardShareTests`) holds the standard humanoid at its standing pose for one
second under each scenario's command and records the weighted terms. A perfect step earns 2.10 before
penalties: linear tracking 1.0, yaw tracking 0.5, and uprightness, height and alive 0.2 each.
Standing still also pays −0.032 a step in `jointLimit`.

| Scenario | Command (forward, lateral, yaw) | σ 0.5: earned | Share | σ 0.25: earned | Share |
|---|---|---:|---:|---:|---:|
| stand | (0, 0, 0) | 2.100 | 100% | 2.100 | 100% |
| walk forward slow | (0.50, 0, 0) | 1.463 | 70% | 1.117 | 53% |
| walk forward fast | (1.00, 0, 0) | 1.118 | 53% | 1.100 | 52% |
| walk backward | (−0.24, 0, 0) | 1.899 | 90% | 1.508 | 72% |
| sidestep | (0, 0.24, 0) | 1.894 | 90% | 1.498 | 71% |
| turn left or right | (0, 0, ±0.48) | 1.799 | 86% | 1.612 | 77% |

σ is `trackingSigma` (default 0.5; the `narrowtracking` arm uses 0.25). Evaluation reports do not log reward
terms, so the best checkpoints' evaluation episodes cannot be split by term. The training rollouts of the
December 15 run, averaged over 25 updates, were:

| Term | Standing, 26–50 | Walking, 176–200 | Walking, 251–275 | Standing, 1,607–1,631 |
|---|---:|---:|---:|---:|
| linearVelocityTracking | 0.604 | 0.660 | 0.638 | 0.476 |
| yawRateTracking | 0.119 | 0.213 | 0.190 | 0.104 |
| alive | 0.198 | 0.199 | 0.199 | 0.197 |
| uprightness | 0.184 | 0.193 | 0.195 | 0.174 |
| height | 0.161 | 0.187 | 0.186 | 0.156 |
| footSlip | −0.048 | −0.012 | −0.010 | −0.086 |
| energy | −0.043 | −0.018 | −0.017 | −0.115 |
| jointLimit | −0.013 | −0.034 | −0.036 | −0.026 |
| actionRate | −0.008 | −0.007 | −0.008 | −0.056 |
| feetAirTime | 0.000 | −0.020 | −0.019 | 0.000 |
| All terms | 1.155 | 1.362 | 1.318 | 0.823 |

These are means per step over each update's rollouts, under the training command ranges rather than the
suite's fixed commands. In the assisted-walking stage, linear tracking earned 0.64 to 0.66 a step while the
slow-walk evaluation moved 0.06 to 0.15 m per episode. That is in line with the table above: a policy that barely
moves still collects most of the tracking reward at σ 0.5. It is not proof that this is why the policy
stayed in place.
