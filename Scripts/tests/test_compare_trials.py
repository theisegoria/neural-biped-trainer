"""Tests for Scripts/compare-trials.py on synthetic walk-trials summaries."""
import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from support import base_run, load

compare = load("compare-trials")


def checkpoint(passed=3, flat=False, survival=5.0, slow=0.2, strides=(0.0, 0.0), update=100):
    if flat and strides == (0.0, 0.0):
        strides = (1.0, 1.0)
    return {"update": update, "checkpoint": "0" * 64, "passed": passed, "flatPass": flat, "survival": survival,
            "forward": [slow, 0.1], "strides": list(strides), "heading": [0.4, -0.4]}


def summary(seed, arm, final, best=None, **run):
    value = {"seed": seed, "arm": arm, "seconds": 1800.0, "samplesPerSecond": 20000.0, "latest": final,
             "best": best or final, "runState": "finished", "progress": 1, "stopReason": "Time budget reached",
             "body": "humanoid", "provenance": {key: "a" * 64 for key in
                    ("helperSHA256", "baselineSHA256", "effectiveSHA256")}}
    value.update(run)
    return value


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="compare-trials-"))
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        self.control, self.arm = self.folder / "control", self.folder / "arm"
        self.control.mkdir()
        self.arm.mkdir()

    def write(self, folder, seed, value):
        if "effectiveSHA256" in value.get("provenance", {}):
            directory = folder / f"seed-{seed}"
            (directory / "checkpoints").mkdir(parents=True, exist_ok=True)
            cfg = compare.walk.configuration(base_run(), value["arm"], seed)
            data = json.dumps(cfg).encode()
            (directory / "run.json").write_bytes(data)
            value["provenance"]["effectiveSHA256"] = hashlib.sha256(data).hexdigest()
            for key in ("best", "latest"):
                payload = key.encode()
                (directory / "checkpoints" / f"{key}.nbcheckpoint").write_bytes(payload)
                value[key] = dict(value[key], checkpoint=hashlib.sha256(payload).hexdigest())
        (folder / f"summary-{seed}.json").write_text(json.dumps(value))

    def compare(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            decision = compare.main([str(self.control), str(self.arm), *extra])
        return decision, out.getvalue()

    def pairs(self, control_finals, arm_finals, arm_name="natural"):
        for seed, final in enumerate(control_finals):
            if final is not None:
                self.write(self.control, seed, summary(seed, "control", final, trainExitStatus=0, updates=100,
                                                       samples=39_000_000))
        for seed, final in enumerate(arm_finals):
            if final is not None:
                self.write(self.arm, seed, summary(seed, arm_name, final, trainExitStatus=0, updates=100, samples=39000000))

    def test_better_on_both_seeds_on_the_first_differing_metric_beats_control(self):
        self.pairs([checkpoint(passed=3), checkpoint(passed=4)], [checkpoint(passed=5), checkpoint(passed=6)])
        decision, printed = self.compare()
        self.assertEqual((decision["verdict"], decision["metric"]), ("beats control", "scenarios passed"))
        self.assertIn("| control | 0 | final | 100 | 3 |", printed)
        self.assertTrue((self.arm / "comparison.json").exists() and (self.arm / "comparison.md").exists())
        report = json.loads((self.arm / "comparison.json").read_text())
        self.assertEqual(report["decision"]["verdict"], "beats control")

    def test_flat_pass_comes_first(self):
        self.pairs([checkpoint(passed=9), checkpoint(passed=9)],
                   [checkpoint(passed=5, flat=True), checkpoint(passed=5, flat=True)])
        self.assertEqual(self.compare()[0]["metric"], "flat pass")

    def test_report_identifies_the_exact_summary_bytes_for_each_seed_and_side(self):
        self.pairs([checkpoint()] * 3, [checkpoint(flat=True)] * 3)
        self.compare("--confirmation-seed", "2")
        report = json.loads((self.arm / "comparison.json").read_bytes())
        for seed in (0, 1, 2):
            for side, root in (("control", self.control), ("arm", self.arm)):
                digest = hashlib.sha256((root / f"summary-{seed}.json").read_bytes()).hexdigest()
                self.assertEqual(report["seeds"][str(seed)][side].get("summarySHA256"), digest)

    def test_one_seed_win_is_no_result_with_an_observation(self):
        self.pairs([checkpoint(passed=3), checkpoint(passed=4, survival=5.0)],
                   [checkpoint(passed=5), checkpoint(passed=4, survival=9.0)])
        decision, _ = self.compare()
        self.assertEqual((decision["verdict"], decision["metric"]), ("no result", "scenarios passed"))
        self.assertTrue(any("One-seed win" in text for text in decision["observations"]))

    def test_later_metric_decides_when_earlier_ones_are_equal(self):
        self.pairs([checkpoint(slow=0.2), checkpoint(slow=0.3)], [checkpoint(slow=0.5), checkpoint(slow=0.6)])
        self.assertEqual(self.compare()[0]["metric"], "slow-walk forward displacement (m)")

    def test_strides_sum_both_walks(self):
        self.pairs([checkpoint(strides=(1, 1)), checkpoint(strides=(0, 2))],
                   [checkpoint(strides=(2, 1)), checkpoint(strides=(3, 0))])
        decision, _ = self.compare()
        self.assertEqual((decision["verdict"], decision["metric"]),
                         ("beats control", "complete strides (slow + fast walk)"))

    def test_control_better_on_both_seeds_is_no_result(self):
        self.pairs([checkpoint(survival=9.0), checkpoint(survival=9.0)], [checkpoint(survival=4.0), checkpoint(survival=4.0)])
        decision, _ = self.compare()
        self.assertEqual(decision["verdict"], "no result")
        self.assertTrue(any("better on all paired seeds" in text for text in decision["observations"]))

    def test_equal_pairs_are_no_result(self):
        self.pairs([checkpoint(), checkpoint()], [checkpoint(), checkpoint()])
        self.assertEqual(self.compare()[0]["verdict"], "no result")

    def test_missing_seed_is_shown_and_is_no_result(self):
        self.pairs([checkpoint(), checkpoint()], [checkpoint(passed=9), None])
        decision, printed = self.compare()
        self.assertEqual(decision["verdict"], "no result")
        self.assertIn("| arm | 1 | final | missing |", printed)

    def test_unreviewed_seed_is_no_result(self):
        self.pairs([checkpoint(), checkpoint()], [checkpoint(passed=9), checkpoint(passed=9)])
        self.write(self.arm, 1, {"seed": 1, "arm": "natural", "trainExitStatus": 1, "reviewError": "no checkpoint"})
        decision, printed = self.compare()
        self.assertEqual(decision["verdict"], "no result")
        self.assertIn("not reviewed", printed)
        self.assertIn("no checkpoint", printed)

    def test_non_finite_metric_is_no_result(self):
        self.pairs([checkpoint(), checkpoint()], [checkpoint(survival="nan"), checkpoint(survival="nan")])
        self.assertEqual(self.compare()[0]["verdict"], "no result")

    def test_old_summaries_take_samples_and_updates_from_status(self):
        self.pairs([checkpoint(), checkpoint()], [checkpoint(), checkpoint()])
        self.write(self.arm, 0, summary(0, "natural", checkpoint(), trainExitStatus=2))
        (self.arm / "seed-0" / "status.json").write_text(json.dumps({"updateIndex": 77, "totalSteps": 1234}))
        _, printed = self.compare()
        self.assertIn("| arm | 0 | 2 | 77 | 1,234 |", printed)

    def test_failed_stale_or_mismatched_runs_cannot_win(self):
        self.pairs([checkpoint()]*2, [checkpoint(passed=5)]*2)
        for change in (dict(trainExitStatus=2), dict(runState="stopped"), dict(progress=0.4),
                       dict(updates=101), dict(body="humanoid-heavy"), dict(unappliedSettings=["x"]),
                       dict(changedSettings=["threadCount"]), dict(provenance={}), dict(seed=4)):
            row = summary(1, "natural", checkpoint(passed=5), trainExitStatus=0, updates=100, samples=200)
            row.update(change)
            self.write(self.arm, 1, row)
            self.assertEqual(self.compare()[0]["verdict"], "no result", change)

    def test_confirmation_preserves_the_full_unsigned_seed(self):
        self.pairs([checkpoint()] * 2, [checkpoint(flat=True)] * 2)
        for seed in (2**63, 2**64 - 1):
            for folder, name, flat in ((self.control, "control", False), (self.arm, "natural", True)):
                self.write(folder, seed, summary(seed, name, checkpoint(flat=flat), trainExitStatus=0,
                                                updates=100, samples=39_000_000))
            self.assertTrue(self.compare("--confirmation-seed", str(seed))[0]["confirmed"])
            report = json.loads((self.arm / "comparison.json").read_bytes())
            self.assertEqual(set(report["seeds"]), {"0", "1", str(seed)})

    def test_confirmation_needs_unused_matched_seed(self):
        self.pairs([checkpoint()]*3, [checkpoint(flat=True)]*3)
        self.assertFalse(self.compare()[0]["confirmed"])
        self.assertTrue(self.compare("--confirmation-seed", "2")[0]["confirmed"])
        self.write(self.arm, 2, summary(2, "natural", checkpoint(), trainExitStatus=2))
        self.assertFalse(self.compare("--confirmation-seed", "2")[0]["confirmed"])

    def test_rehashed_effective_configuration_still_has_to_match_the_experiment(self):
        self.pairs([checkpoint()]*2, [checkpoint(passed=5)]*2, arm_name="recovery")
        self.assertEqual(self.compare()[0]["verdict"], "beats control")
        path, report = self.arm / "seed-1/run.json", self.arm / "summary-1.json"
        changed, row = json.loads(path.read_bytes()), json.loads(report.read_bytes())
        changed["environment"]["rewardWeights"]["alive"] += 0.5
        path.write_text(json.dumps(changed))
        row["provenance"]["effectiveSHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report.write_text(json.dumps(row))
        decision, _ = self.compare()
        self.assertEqual(decision["verdict"], "no result")
        self.assertIn("rewardWeights.alive", decision["reason"])
        row["arm"] = "unknown"
        report.write_text(json.dumps(row))
        self.assertEqual(self.compare()[0]["verdict"], "no result")

    def test_out_folder(self):
        self.pairs([checkpoint(), checkpoint()], [checkpoint(), checkpoint()])
        self.compare("--out", str(self.folder / "elsewhere"))
        self.assertTrue((self.folder / "elsewhere" / "comparison.md").exists())
        self.assertFalse((self.arm / "comparison.md").exists())


if __name__ == "__main__":
    unittest.main()
