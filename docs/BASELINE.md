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
