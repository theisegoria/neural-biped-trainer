"""Tests for Scripts/run-timeline.py: the log-std derivation, the stage parsing and a synthetic run folder."""
import contextlib
import csv
import io
import json
import math
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from support import load

timeline = load("run-timeline")
STAGES = ("assisted-standing", "assisted-walking", "walking")


def stamp(message):
    return f"2026-12-13T11:24:37 {message}"


def progress(update, stage):
    return stamp(f"update {update}  samples {update * 1536}  return 92.07  length 88  8540 samples/s  lr 2.63e-05  "
                 f"stage {stage}  health healthy")


class LogStdTests(unittest.TestCase):
    def test_mean_log_std_inverts_the_summed_gaussian_entropy(self):
        # ActorCriticGraph.swift: entropy = Σ logStd + A·(½ + ln√(2π)).
        log_std = [-1.2, -0.7, -1.5]
        entropy = sum(value + 0.5 + 0.5 * math.log(2 * math.pi) for value in log_std)
        self.assertAlmostEqual(timeline.mean_log_std(entropy, len(log_std)), sum(log_std) / len(log_std), places=12)

    def test_real_initial_entropy(self):
        # Update 1 of runs/stage-best/control-0 logs entropy 8.10324478149414 with 37 actions; initialLogStd is -1.2.
        self.assertAlmostEqual(timeline.mean_log_std(8.10324478149414, 37), -1.2, places=3)

    def test_non_finite_entropy_gives_nan(self):
        self.assertTrue(math.isnan(timeline.mean_log_std(float("nan"), 37)))


class StageParsingTests(unittest.TestCase):
    LOG = [
        stamp("Dry run for /tmp/run…"),
        stamp('Started: 64 environments, 126 observations, 37 actions, mirror symmetry on, stage "assisted-standing"; '
              'evaluator "locomotion".'),
        progress(1, "assisted-standing"),
        progress(20, "assisted-standing"),
        stamp("Evaluation at update 25 (stage assisted-standing): 100% of 1 scenarios passed."),
        stamp('Curriculum: Promoted from "assisted-standing" to "assisted-walking".'),
        progress(30, "assisted-walking"),
        stamp("Supervisor: value-loss-exploding → Rolled back to update-000020.nbcheckpoint (run update 20) with "
              "learning rate 1e-05, ceiling 0.005 and fresh optimiser moments."),
        progress(40, "assisted-standing"),
        stamp("Evaluation at update 50 (stage assisted-standing): 100% of 1 scenarios passed."),
        stamp('Curriculum: Promoted from "assisted-standing" to "assisted-walking".'),
        stamp("Evaluation at update 75 (stage assisted-walking): 20% of 5 scenarios passed."),
        stamp('Curriculum: Stepped back from "assisted-walking" to "assisted-standing" after a regression.'),
        progress(80, "assisted-standing"),
        stamp('Curriculum: Promoted from "assisted-standing" to "assisted-walking" on training statistics '
              '(weaker than evaluation).'),
        progress(90, "assisted-walking"),
        stamp("Evaluation at update 100 (whole suite): 0% of 16 scenarios passed."),
    ]

    def parse(self):
        return timeline.parse_log(self.LOG, "walking", rollback_updates=[33])

    def test_events_are_dated_to_their_evaluation(self):
        events = self.parse()["events"]
        self.assertEqual([(e["update"], e["kind"], e["exact"]) for e in events],
                         [(25, "promoted", True), (50, "promoted", True), (75, "stepped back", True),
                          (81, "promoted", False)])
        self.assertTrue(events[3]["byFallback"])
        self.assertFalse(events[0]["byFallback"])

    def test_stage_during_each_update(self):
        parsed = self.parse()
        lookup = timeline.stage_lookup(parsed["changes"])
        expected = {1: "assisted-standing", 25: "assisted-standing", 26: "assisted-walking", 33: "assisted-walking",
                    34: "assisted-standing", 50: "assisted-standing", 51: "assisted-walking", 75: "assisted-walking",
                    76: "assisted-standing", 81: "assisted-standing", 82: "assisted-walking"}
        for update, stage in expected.items():
            with self.subTest(update=update):
                self.assertEqual(lookup(update)[0], stage)
        self.assertEqual(lookup(26)[1], True)
        self.assertEqual(lookup(82)[1], False)
        # The whole-suite evaluation names the final stage, which the log never reached: it is flagged.
        self.assertEqual(lookup(100)[0], "walking")
        self.assertTrue(parsed["warnings"])
        self.assertEqual(parsed["scopes"][100], "whole suite")
        self.assertEqual(parsed["scopes"][25], "stage assisted-standing")

    def test_resumed_log(self):
        lines = [stamp('Resumed at update 400 (614400 samples) in stage "assisted-walking"; environments restart their '
                       'episodes.'), progress(410, "assisted-walking")]
        lookup = timeline.stage_lookup(timeline.parse_log(lines, "walking")["changes"])
        self.assertEqual(lookup(401), ("assisted-walking", True))
        self.assertEqual(lookup(400), (None, False))


class RunFolderTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="run-timeline-"))
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        self.run = self.folder / "control-0"
        (self.run / "evaluations").mkdir(parents=True)
        (self.run / "checkpoints").mkdir()
        (self.run / "run.json").write_text(json.dumps({
            "ppo": {"network": {"actionCount": 2}},
            "curriculum": [{"name": name} for name in STAGES]}))
        log_std = -1.0
        records = []
        for update in range(1, 61):
            records.append({"schema": "neural-biped-metrics/1", "updateIndex": update, "totalSteps": update * 100,
                            "wallTimeSeconds": update * 0.5, "meanReturn": "nan" if update == 1 else 10.0 + update,
                            "meanEpisodeLength": 50.0, "policyLoss": 0.01, "valueLoss": 1.0, "approximateKL": 0.01,
                            "clipFraction": 0.2, "entropy": 2 * (log_std + 0.5 * math.log(2 * math.pi * math.e)),
                            "learningRate": 3e-4, "gradientNorm": 1.0,
                            "rewardTerms": {"alive": 0.2, "linearVelocityTracking": 0.5, "energy": -0.01},
                            "collectSamplesPerSecond": 1000.0, "updateSamplesPerSecond": 5000.0})
        lines = [json.dumps(r, sort_keys=True) for r in records]
        (self.run / "metrics.jsonl").write_text("\n".join(lines) + "\n" + '{"torn": ')
        (self.run / "interventions.jsonl").write_text("\n".join(json.dumps(r) for r in [
            {"schema": "neural-biped-intervention/1", "timeSeconds": 0.1, "updateIndex": 30, "signal": "action-saturation",
             "action": "watch", "detail": "Most actions are at their limits."}]) + "\n")
        (self.run / "log.txt").write_text("\n".join([
            stamp('Started: 64 environments, 10 observations, 2 actions, mirror symmetry on, stage "assisted-standing"; '
                  'evaluator "locomotion".'),
            progress(1, "assisted-standing"), progress(20, "assisted-standing"),
            stamp("Evaluation at update 25 (stage assisted-standing): 100% of 1 scenarios passed."),
            stamp('Curriculum: Promoted from "assisted-standing" to "assisted-walking".'),
            progress(30, "assisted-walking"), progress(60, "assisted-walking")]) + "\n")
        (self.run / "evaluations" / "update-000025.json").write_text(json.dumps({
            "schema": "neural-biped-evaluation/1", "suite": "locomotion", "passed": True,
            "scenarios": [{"name": "stand", "passed": True, "note": "",
                           "metrics": {"meanSurvivalSeconds": 10.0, "survivalFraction": 1.0, "score": 0.9}}]}))
        header = json.dumps({"schema": "neural-biped-checkpoint/1", "progress": {
            "updatesPerformed": 20, "curriculum": {"stageIndex": 0, "assist": 0.75}}}).encode()
        (self.run / "checkpoints" / "update-000020.nbcheckpoint").write_bytes(
            struct.pack("<4sIQQQ", b"NBTA", 1, 4, len(header), 0) + b"\0\0\0\0" + header)

    def main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()):
            timeline.main([*argv])

    def test_writes_csv_and_markdown_outside_the_run(self):
        out = self.folder / "timelines" / "control-0"
        self.main(str(self.run), "--out", str(out))
        with (out / "timeline.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 60)
        self.assertEqual(rows[0]["meanReturn"], "nan")
        self.assertAlmostEqual(float(rows[0]["meanLogStd"]), -1.0, places=5)
        self.assertEqual((rows[24]["stage"], rows[25]["stage"]), ("assisted-standing", "assisted-walking"))
        self.assertEqual(rows[24]["curriculumEvent"], "promoted assisted-standing -> assisted-walking")
        self.assertEqual(rows[24]["eval.passFraction"], "1")
        self.assertEqual(rows[24]["eval.stand.meanSurvivalSeconds"], "10")
        self.assertEqual(rows[24]["eval.scope"], "stage assisted-standing")
        self.assertEqual(rows[19]["assist"], "0.75")
        self.assertEqual(rows[18]["assist"], "")
        self.assertIn("action-saturation/watch", rows[29]["interventions"])
        self.assertEqual(rows[0]["reward.alive"], "0.2")
        markdown = (out / "timeline.md").read_text()
        self.assertIn("## Update 25: promoted assisted-standing → assisted-walking", markdown)
        self.assertIn("- 25 (stage assisted-standing): 1/1 passed; stand survival 10 s", markdown)
        self.assertIn("action-saturation", markdown)
        self.assertEqual(sorted(p.name for p in self.run.iterdir()),
                         ["checkpoints", "evaluations", "interventions.jsonl", "log.txt", "metrics.jsonl", "run.json"])

    def test_default_output_is_beside_the_run(self):
        self.main(str(self.run))
        self.assertTrue((self.folder / "control-0-timeline" / "timeline.csv").exists())

    def test_output_inside_the_run_is_refused(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.main(str(self.run), "--out", str(self.run / "timeline"))


if __name__ == "__main__":
    unittest.main()
