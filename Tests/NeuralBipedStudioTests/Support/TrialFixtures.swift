import Foundation

/// Files written by `Scripts/walk-trials.py` and `Scripts/compare-trials.py` with the fake helper of
/// `Scripts/tests/support.py`, copied byte for byte except that the temporary folder is written as `/trials`:
/// a control pair, a recovery pair trained with `FAKE_PASS=1` and compared with it, and a tracking pair trained with
/// `FAKE_CHECKPOINTS=0 FAKE_TRAIN_EXIT=1`, whose review failed.
enum TrialFixtures {
    /// `control/summary-0.json`.
    static let controlSummary = #"""
{
  "arm": "control",
  "best": {
    "checkpoint": "00a3d1303af03136638207dfdf96f21fb2d89db08c69bed2e4d3aeed8bfd65d5",
    "flatPass": false,
    "forward": [
      0.2,
      0.2
    ],
    "heading": [
      0.5,
      0.5
    ],
    "passed": 1,
    "strides": [
      0.0,
      0.0
    ],
    "survival": 10.0,
    "update": 50
  },
  "finalStage": "walking",
  "latest": {
    "checkpoint": "e7314ae3d34e9daf3b85825ca3f2122696c8e657cb7e87832881bcc170920a11",
    "flatPass": false,
    "forward": [
      0.2,
      0.2
    ],
    "heading": [
      0.5,
      0.5
    ],
    "passed": 1,
    "strides": [
      0.0,
      0.0
    ],
    "survival": 10.0,
    "update": 100
  },
  "provenance": {
    "baseline": "/trials/run.json",
    "baselineSHA256": "ae39b92c518fd6c3ba635194f0230c40c7ebf7090679aef2e93c1d069c53c15c",
    "configuration": "/trials/control/seed-0.json",
    "endedAt": "2026-12-21T10:09:29+11:00",
    "freeBytesAfter": 18159611904,
    "freeBytesBefore": 18159849472,
    "gitDirty": false,
    "gitHead": "71b24babf9a5ef0a07d573c69cacc23cd7a4c138",
    "helper": "/trials/neural-biped",
    "helperSHA256": "60c7332fb1cdaac46146ce39801fcbcd0c8387498b2080002d42b27cb8079c9c",
    "reference": null,
    "referenceSHA256": null,
    "startedAt": "2026-12-21T10:09:29+11:00"
  },
  "runState": "finished",
  "samples": 24576,
  "samplesPerSecond": 2457.6,
  "seconds": 10.0,
  "seed": 0,
  "trainExitStatus": 0,
  "updates": 100
}
"""#

    /// `recovery/summary-0.json`.
    static let recoverySummary = #"""
{
  "arm": "recovery",
  "best": {
    "checkpoint": "00a3d1303af03136638207dfdf96f21fb2d89db08c69bed2e4d3aeed8bfd65d5",
    "flatPass": true,
    "forward": [
      1.5,
      1.5
    ],
    "heading": [
      0.5,
      0.5
    ],
    "passed": 16,
    "strides": [
      4.0,
      4.0
    ],
    "survival": 10.0,
    "update": 50
  },
  "finalStage": "walking",
  "latest": {
    "checkpoint": "e7314ae3d34e9daf3b85825ca3f2122696c8e657cb7e87832881bcc170920a11",
    "flatPass": true,
    "forward": [
      1.5,
      1.5
    ],
    "heading": [
      0.5,
      0.5
    ],
    "passed": 16,
    "strides": [
      4.0,
      4.0
    ],
    "survival": 10.0,
    "update": 100
  },
  "provenance": {
    "baseline": "/trials/run.json",
    "baselineSHA256": "ae39b92c518fd6c3ba635194f0230c40c7ebf7090679aef2e93c1d069c53c15c",
    "configuration": "/trials/recovery/seed-0.json",
    "endedAt": "2026-12-21T10:09:30+11:00",
    "freeBytesAfter": 18159120384,
    "freeBytesBefore": 18159300608,
    "gitDirty": false,
    "gitHead": "71b24babf9a5ef0a07d573c69cacc23cd7a4c138",
    "helper": "/trials/neural-biped",
    "helperSHA256": "60c7332fb1cdaac46146ce39801fcbcd0c8387498b2080002d42b27cb8079c9c",
    "reference": null,
    "referenceSHA256": null,
    "startedAt": "2026-12-21T10:09:30+11:00"
  },
  "runState": "finished",
  "samples": 24576,
  "samplesPerSecond": 2457.6,
  "seconds": 10.0,
  "seed": 0,
  "trainExitStatus": 0,
  "updates": 100
}
"""#

    /// `failed/summary-1.json`: training exited with status 1 and left no checkpoints to review.
    static let unreviewedSummary = #"""
{
  "arm": "tracking",
  "finalStage": "walking",
  "provenance": {
    "baseline": "/trials/run.json",
    "baselineSHA256": "ae39b92c518fd6c3ba635194f0230c40c7ebf7090679aef2e93c1d069c53c15c",
    "configuration": "/trials/failed/seed-1.json",
    "endedAt": "2026-12-21T10:09:31+11:00",
    "freeBytesAfter": 18159960064,
    "freeBytesBefore": 18158907392,
    "gitDirty": false,
    "gitHead": "71b24babf9a5ef0a07d573c69cacc23cd7a4c138",
    "helper": "/trials/neural-biped",
    "helperSHA256": "60c7332fb1cdaac46146ce39801fcbcd0c8387498b2080002d42b27cb8079c9c",
    "reference": null,
    "referenceSHA256": null,
    "startedAt": "2026-12-21T10:09:31+11:00"
  },
  "reviewError": "FileNotFoundError: [Errno 2] No such file or directory: '/trials/failed/seed-1/checkpoints/best.nbcheckpoint' (review-checkpoints.py exit status 1; see /trials/failed/review-1.log)",
  "runState": "finished",
  "samples": 24576,
  "samplesPerSecond": 2457.6,
  "seconds": 10.0,
  "seed": 1,
  "trainExitStatus": 1,
  "updates": 100
}
"""#

    /// `recovery/comparison.json`, recovery against control.
    static let comparison = #"""
{
  "arm": "/trials/recovery",
  "armName": "recovery",
  "control": "/trials/control",
  "decision": {
    "metric": "flat pass",
    "observations": [],
    "reason": "better on both seeds on flat pass (seed 0: arm yes vs control no; seed 1: arm yes vs control no)",
    "verdict": "beats control"
  },
  "rule": [
    "flat pass",
    "scenarios passed",
    "standing survival (s)",
    "slow-walk forward displacement (m)",
    "complete strides (slow + fast walk)"
  ],
  "ruleCheckpoint": "final (latest)",
  "seeds": {
    "0": {
      "arm": {
        "arm": "recovery",
        "best": {
          "fastForward": 1.5,
          "fastStrides": 4.0,
          "flatPass": true,
          "headingLeft": 0.5,
          "headingRight": 0.5,
          "passed": 16,
          "slowForward": 1.5,
          "slowStrides": 4.0,
          "strides": 8.0,
          "survival": 10.0,
          "update": 50
        },
        "final": {
          "fastForward": 1.5,
          "fastStrides": 4.0,
          "flatPass": true,
          "headingLeft": 0.5,
          "headingRight": 0.5,
          "passed": 16,
          "slowForward": 1.5,
          "slowStrides": 4.0,
          "strides": 8.0,
          "survival": 10.0,
          "update": 100
        },
        "run": {
          "reviewError": null,
          "samples": 24576,
          "samplesPerSecond": 2457.6,
          "seconds": 10.0,
          "source": "summary",
          "trainExitStatus": 0,
          "unappliedSettings": null,
          "updates": 100
        }
      },
      "control": {
        "arm": "control",
        "best": {
          "fastForward": 0.2,
          "fastStrides": 0.0,
          "flatPass": false,
          "headingLeft": 0.5,
          "headingRight": 0.5,
          "passed": 1,
          "slowForward": 0.2,
          "slowStrides": 0.0,
          "strides": 0.0,
          "survival": 10.0,
          "update": 50
        },
        "final": {
          "fastForward": 0.2,
          "fastStrides": 0.0,
          "flatPass": false,
          "headingLeft": 0.5,
          "headingRight": 0.5,
          "passed": 1,
          "slowForward": 0.2,
          "slowStrides": 0.0,
          "strides": 0.0,
          "survival": 10.0,
          "update": 100
        },
        "run": {
          "reviewError": null,
          "samples": 24576,
          "samplesPerSecond": 2457.6,
          "seconds": 10.0,
          "source": "summary",
          "trainExitStatus": 0,
          "unappliedSettings": null,
          "updates": 100
        }
      }
    },
    "1": {
      "arm": {
        "arm": "recovery",
        "best": {
          "fastForward": 1.5,
          "fastStrides": 4.0,
          "flatPass": true,
          "headingLeft": 0.5,
          "headingRight": 0.5,
          "passed": 16,
          "slowForward": 1.5,
          "slowStrides": 4.0,
          "strides": 8.0,
          "survival": 10.0,
          "update": 50
        },
        "final": {
          "fastForward": 1.5,
          "fastStrides": 4.0,
          "flatPass": true,
          "headingLeft": 0.5,
          "headingRight": 0.5,
          "passed": 16,
          "slowForward": 1.5,
          "slowStrides": 4.0,
          "strides": 8.0,
          "survival": 10.0,
          "update": 100
        },
        "run": {
          "reviewError": null,
          "samples": 24576,
          "samplesPerSecond": 2457.6,
          "seconds": 10.0,
          "source": "summary",
          "trainExitStatus": 0,
          "unappliedSettings": null,
          "updates": 100
        }
      },
      "control": {
        "arm": "control",
        "best": {
          "fastForward": 0.2,
          "fastStrides": 0.0,
          "flatPass": false,
          "headingLeft": 0.5,
          "headingRight": 0.5,
          "passed": 1,
          "slowForward": 0.2,
          "slowStrides": 0.0,
          "strides": 0.0,
          "survival": 10.0,
          "update": 50
        },
        "final": {
          "fastForward": 0.2,
          "fastStrides": 0.0,
          "flatPass": false,
          "headingLeft": 0.5,
          "headingRight": 0.5,
          "passed": 1,
          "slowForward": 0.2,
          "slowStrides": 0.0,
          "strides": 0.0,
          "survival": 10.0,
          "update": 100
        },
        "run": {
          "reviewError": null,
          "samples": 24576,
          "samplesPerSecond": 2457.6,
          "seconds": 10.0,
          "source": "summary",
          "trainExitStatus": 0,
          "unappliedSettings": null,
          "updates": 100
        }
      }
    }
  }
}
"""#

    /// `control/seed-0.json`, the run configuration (compacted).
    static let configuration = #"""
{"budget": {"maximumMinutes": 30, "maximumSamples": 100000000}, "character": {"builtIn": {"name": "humanoid", "options": {}}}, "curriculum": [{"assist": {"end": 0.3, "start": 1}, "name": "assisted-standing", "promotion": {"consecutivePasses": 2, "fallback": {"consecutiveUpdates": 5, "minimumMeanEpisodeLength": 600}}}, {"assist": {"end": 0, "start": 0.3}, "demotion": {"consecutiveEvaluations": 3, "scoreBelow": 0.25}, "name": "assisted-walking", "promotion": {"consecutivePasses": 2}}, {"assist": {"end": 0, "start": 0}, "demotion": {"consecutiveEvaluations": 3, "scoreBelow": 0.25}, "name": "walking", "promotion": {"consecutivePasses": 2}}], "environment": {"rewardShaping": {"airTimeMinimumCommand": 0.1, "airTimeTarget": 0.3, "heightSigmaFraction": 0.1, "softJointLimit": 0.9, "trackingSigma": 0.5}, "rewardWeights": {"alive": 0.2, "energy": 0.02, "footSlip": 0.1, "linearVelocityTracking": 1, "yawRateTracking": 0.5}}, "environmentCount": 1024, "evaluation": {"everyUpdates": 25}, "ppo": {"network": {"actionCount": 37, "entropyCoefficient": 0.001, "observationCount": 126}, "seed": 0}, "schema": "neural-biped-run/1", "seed": 0, "threadCount": 8}
"""#

    /// `control/seed-0/status.json`, as the fake helper writes it.
    static let status = #"""
{"elapsedSeconds": 10.0, "totalSteps": 24576, "updateIndex": 100, "state": "finished", "curriculumStage": "walking"}
"""#

    /// The summary of seed `index` derived from a seed-0 fixture (walk-trials writes the same shape for every seed).
    static func summary(_ text: String, seed index: Int) -> String {
        text.replacingOccurrences(of: "\"seed\": 0", with: "\"seed\": \(index)")
            .replacingOccurrences(of: "seed-0.json", with: "seed-\(index).json")
    }

    /// Writes a pair folder as walk-trials.py leaves it: `seed-N.json` for every seed in `configured`, and for every
    /// seed in `summaries` its run folder (`run.json`, `status.json`), `review-N/`, the two logs and `summary-N.json`.
    static func writePair(at folder: URL, configured: [Int] = [0, 1], summaries: [Int: String], started: [Int] = []) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        func write(_ text: String, _ name: String, in parent: URL? = nil) throws {
            try Data((text + "\n").utf8).write(to: (parent ?? folder).appendingPathComponent(name))
        }
        for seed in configured { try write(configuration, "seed-\(seed).json") }
        for seed in Set(started).union(summaries.keys) {
            let run = folder.appendingPathComponent("seed-\(seed)", isDirectory: true)
            try fm.createDirectory(at: run, withIntermediateDirectories: true)
            try write(configuration, "run.json", in: run)
            try write(status, "status.json", in: run)
            try write("fake train", "seed-\(seed).log")
        }
        for (seed, text) in summaries {
            let review = folder.appendingPathComponent("review-\(seed)", isDirectory: true)
            try fm.createDirectory(at: review, withIntermediateDirectories: true)
            try write("{}", "results.json", in: review)
            try write("", "review-\(seed).log")
            try write(text, "summary-\(seed).json")
        }
    }
}
