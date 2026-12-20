"""Tests for Scripts/compare-trials.py on synthetic walk-trials summaries."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from support import load

compare = load("compare-trials")


def checkpoint(passed=3, flat=False, survival=5.0, slow=0.2, strides=(0.0, 0.0), update=100):
    return {"update": update, "checkpoint": "0" * 64, "passed": passed, "flatPass": flat, "survival": survival,
            "forward": [slow, 0.1], "strides": list(strides), "heading": [0.4, -0.4]}


def summary(seed, arm, final, best=None, **run):
    value = {"seed": seed, "arm": arm, "seconds": 1800.0, "samplesPerSecond": 20000.0, "latest": final,
             "best": best or final}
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
        (folder / f"summary-{seed}.json").write_text(json.dumps(value))

    def compare(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            decision = compare.main([str(self.control), str(self.arm), *extra])
        return decision, out.getvalue()

    def pairs(self, control_finals, arm_finals, arm_name="natural"):
        for seed, final in enumerate(control_finals):
            if final is not None:
                self.write(self.control, seed, summary(seed, "control", final, trainExitStatus=0, updates=1600,
                                                       samples=39_000_000))
        for seed, final in enumerate(arm_finals):
            if final is not None:
                self.write(self.arm, seed, summary(seed, arm_name, final, trainExitStatus=2))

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
        self.assertTrue(any("better on both seeds" in text for text in decision["observations"]))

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
        (self.arm / "seed-0").mkdir()
        (self.arm / "seed-0" / "status.json").write_text(json.dumps({"updateIndex": 77, "totalSteps": 1234}))
        _, printed = self.compare()
        self.assertIn("| arm | 0 | 2 | 77 | 1,234 |", printed)

    def test_out_folder(self):
        self.pairs([checkpoint(), checkpoint()], [checkpoint(), checkpoint()])
        self.compare("--out", str(self.folder / "elsewhere"))
        self.assertTrue((self.folder / "elsewhere" / "comparison.md").exists())
        self.assertFalse((self.arm / "comparison.md").exists())


if __name__ == "__main__":
    unittest.main()
