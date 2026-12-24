"""Tests for Scripts/walk-trials.py with a fake training helper. Run from the repository root:
python3 -m unittest discover -s Scripts/tests -v"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import base_run, clean_environment, load, write_fake_helper, SCRIPTS

walk = load("walk-trials")
REAL_BASELINE = SCRIPTS.parent / "runs" / "flat-1024" / "control-0" / "run.json"


class PairTestCase(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="walk-trials-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.folder, ignore_errors=True))
        self.helper = write_fake_helper(self.folder)
        self.baseline = self.folder / "run.json"
        self.baseline.write_text(json.dumps(base_run()))
        self.reference = self.folder / "walk.nbref"
        self.reference.write_bytes(b"reference")
        self.output = self.folder / "pair"
        self.calls = self.folder / "calls.txt"
        patches = [mock.patch.object(walk, "MINIMUM_FREE_BYTES", 0), mock.patch.object(walk, "_pgrep", return_value=[])]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def main(self, *extra, arm="control", environment=None, reference=False):
        argv = [str(self.baseline), str(self.output), "--arm", arm, "--helper", str(self.helper), *extra]
        if reference:
            argv += ["--reference", str(self.reference)]
        values = {"FAKE_CALLS": self.calls, **(environment or {})}
        with mock.patch.dict(os.environ, clean_environment(**values), clear=True), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            walk.main(argv)
        return out.getvalue()

    def summary(self, seed):
        return json.loads((self.output / f"summary-{seed}.json").read_text())

    def train_calls(self):
        return [line for line in self.calls.read_text().splitlines() if line.startswith("train")] if self.calls.exists() else []


class ExitStatusTests(PairTestCase):
    def test_supervisor_stop_still_produces_a_reviewed_summary(self):
        self.main("--run", environment={"FAKE_TRAIN_EXIT": 2})
        for seed in (0, 1):
            summary = self.summary(seed)
            self.assertEqual(summary["trainExitStatus"], 2)
            self.assertNotIn("reviewError", summary)
            self.assertEqual(summary["latest"]["update"], 100)
            self.assertEqual(summary["best"]["update"], 50)
            self.assertFalse(summary["latest"]["flatPass"])
            self.assertEqual((summary["samples"], summary["updates"]), (24576, 100))
            provenance = summary["provenance"]
            for key in ("helper", "helperSHA256", "gitHead", "gitDirty", "startedAt", "endedAt",
                        "freeBytesBefore", "freeBytesAfter"):
                self.assertIn(key, provenance)
            self.assertEqual(provenance["helper"], str(self.helper.resolve()))
            self.assertEqual(len(provenance["helperSHA256"]), 64)
            self.assertRegex(provenance["startedAt"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")

    def test_failure_without_checkpoints_writes_a_review_error(self):
        self.main("--run", environment={"FAKE_TRAIN_EXIT": 1, "FAKE_CHECKPOINTS": 0})
        summary = self.summary(0)
        self.assertEqual(summary["trainExitStatus"], 1)
        self.assertIn("best.nbcheckpoint", summary["reviewError"])
        self.assertNotIn("best", summary)
        self.assertTrue((self.output / "summary-1.json").exists())

    def test_repeated_scenario_invalidates_review(self):
        self.main("--run", "--seeds", "2", environment={"FAKE_DUPLICATE": 1})
        self.assertIn("Invalid locomotion", self.summary(2)["reviewError"])

    def test_confirmation_and_ledger(self):
        ledger = self.folder / "campaign"
        self.main("--run", "--campaign", str(ledger), "--seeds", "2")
        self.assertEqual([self.summary(2)["seed"], len(self.train_calls())], [2, 1])
        self.assertGreater(json.loads(ledger.read_text().splitlines()[1])["seconds"], 0)

    def test_held_out_seeds_cannot_be_reused_or_omitted_in_qualification(self):
        for args in [("--evaluation-seed", "0"), ("--evaluation-seed", "13", "--layout-seed", "13"),
                     ("--layout-seed", "34"), ("--qualification", "--campaign", str(self.folder / "ledger"))]:
            with self.assertRaises(SystemExit):
                self.main("--run", *args)
        self.assertFalse(self.calls.exists())

    def test_spent_pilot_allowance_stops_before_launch(self):
        ledger = self.folder / "campaign"
        ledger.write_text('{"job": "a"}\n{"job": "a", "seconds": 32000}\n')
        with self.assertRaises(SystemExit):
            self.main("--run", "--campaign", str(ledger))
        self.assertEqual(self.train_calls(), [])

    def test_character_mismatch_stops_before_launch(self):
        with self.assertRaises(SystemExit):
            self.main("--body", "humanoid-minimal", "--run")
        self.assertEqual(self.train_calls(), [])

    def test_passing_review_reports_a_flat_pass(self):
        self.main("--run", environment={"FAKE_PASS": 1})
        self.assertTrue(self.summary(0)["latest"]["flatPass"])
        self.assertEqual(self.summary(0)["latest"]["passed"], 16)

    def test_wrong_turn_direction_invalidates_a_nominal_flat_pass(self):
        self.main("--run", "--seeds", "0", environment={"FAKE_PASS": 1, "FAKE_WRONG_TURN": 1})
        self.assertFalse(self.summary(0)["latest"]["flatPass"])

    def test_dry_run_failure_stops_and_names_the_log(self):
        with self.assertRaises(SystemExit) as stop:
            self.main("--run", environment={"FAKE_TRAIN_EXIT": 3})
        self.assertIn(str(self.output / "seed-0.log"), str(stop.exception.code))
        self.assertFalse((self.output / "summary-0.json").exists())
        self.assertEqual(len(self.train_calls()), 1)

    def test_helper_that_drops_a_key_is_reported(self):
        self.main("--run", arm="rsi", reference=True, environment={"FAKE_DROP_KEY": "referenceInitialisation"})
        self.assertEqual(self.summary(0)["unappliedSettings"], ["environment.referenceInitialisation"])

    def test_helper_that_keeps_the_keys_reports_nothing(self):
        self.main("--run", arm="natural")
        self.assertNotIn("unappliedSettings", self.summary(0))


class ResumeTests(PairTestCase):
    def test_existing_folder_is_refused_without_resume_pair(self):
        self.main()
        with self.assertRaises(SystemExit):
            self.main()

    def test_matching_folder_resumes_and_skips_the_finished_seed(self):
        self.main("--run")
        first = (self.output / "summary-0.json").read_bytes()
        # Seed 1 never started: remove what it left.
        for name in ("summary-1.json", "seed-1.log", "review-1.log"):
            (self.output / name).unlink()
        for name in ("seed-1", "review-1"):
            __import__("shutil").rmtree(self.output / name)
        self.calls.unlink()
        self.main("--run", "--resume-pair")
        self.assertEqual((self.output / "summary-0.json").read_bytes(), first)
        self.assertEqual(len(self.train_calls()), 1)
        self.assertIn("--run " + str(self.output / "seed-1"), self.train_calls()[0])
        self.assertTrue((self.output / "summary-1.json").exists())

    def test_folder_with_another_configuration_is_refused(self):
        self.main()
        (self.output / "seed-1.json").write_text((self.output / "seed-1.json").read_text().replace('"seed": 1', '"seed": 7'))
        with self.assertRaises(SystemExit):
            self.main("--run", "--resume-pair")
        self.assertEqual(self.train_calls(), [])

    def test_folder_of_another_arm_is_refused(self):
        self.main()
        with self.assertRaises(SystemExit):
            self.main("--resume-pair", arm="tracking")

    def test_started_seed_without_summary_is_refused_then_moved_aside(self):
        self.main()
        (self.output / "seed-0").mkdir()
        (self.output / "seed-0" / "log.txt").write_text("partial")
        (self.output / "seed-0.log").write_text("partial")
        with self.assertRaises(SystemExit) as stop:
            self.main("--run", "--resume-pair")
        self.assertIn("--discard-incomplete", str(stop.exception.code))
        self.assertEqual(self.train_calls(), [])
        self.main("--run", "--resume-pair", "--discard-incomplete")
        moved_runs = list(self.output.glob("seed-0.incomplete-*"))
        self.assertEqual(len(moved_runs), 2, moved_runs)
        folder = next(p for p in moved_runs if p.is_dir())
        self.assertEqual((folder / "log.txt").read_text(), "partial")
        log = next(p for p in moved_runs if p.is_file())
        self.assertEqual(log.suffix, ".log")
        self.assertEqual(log.read_text(), "partial")
        self.assertTrue((self.output / "summary-0.json").exists())
        self.assertTrue((self.output / "summary-1.json").exists())

    def test_discard_incomplete_needs_resume_pair(self):
        with self.assertRaises(SystemExit):
            self.main("--discard-incomplete")


class BusyTests(PairTestCase):
    def test_run_refuses_when_another_helper_is_running(self):
        def pgrep(arguments):
            return [(424242, "/somewhere/.build/release/neural-biped train --run x")] if arguments[0] == "-fl" else []
        with mock.patch.object(walk, "_pgrep", side_effect=pgrep):
            with self.assertRaises(SystemExit) as stop:
                self.main("--run")
        self.assertIn("424242", str(stop.exception.code))
        self.assertIn("neural-biped train", str(stop.exception.code))
        self.assertEqual(self.train_calls(), [])
        self.assertFalse((self.output / "seed-0.log").exists())

    def test_app_is_named_in_full(self):
        def pgrep(arguments):
            return [(31337, "Neural Biped Stu")] if arguments == ["-x", "Neural Biped Studio"] else []
        with mock.patch.object(walk, "_pgrep", side_effect=pgrep):
            self.assertEqual(walk.busy_processes(), [(31337, "Neural Biped Studio")])

    def test_allow_busy_skips_the_check(self):
        with mock.patch.object(walk, "_pgrep", return_value=[(424242, "neural-biped train")]):
            self.main("--run", "--allow-busy")
        self.assertTrue((self.output / "summary-1.json").exists())

    def test_own_process_chain_is_not_busy(self):
        own = sorted(walk.own_process_chain())
        self.assertIn(os.getpid(), own)
        self.assertIn(os.getppid(), own)
        with mock.patch.object(walk, "_pgrep", return_value=[(pid, "python3 walk-trials.py --helper x/neural-biped")
                                                             for pid in own]):
            self.assertEqual(walk.busy_processes(), [])


class ArmTests(unittest.TestCase):
    EXPECTED = {
        "recovery": ["curriculum[1].demotion.restoreStageBest", "curriculum[2].demotion.restoreStageBest"],
        "tracking": ["environment.rewardWeights.linearVelocityTracking"],
        "exploration": ["ppo.entropyCoefficient"],
        "narrowtracking": ["environment.rewardShaping.trackingSigma"],
        "holdpromotion": ["curriculum[0].promotion.consecutivePasses"],
        "natural": sorted(["environment.gaitClock", "environment.motionShaping", "environment.muscleActuation",
                           "ppo.network.observationCount"]
                          + [f"environment.rewardWeights.{term}" for term in walk.NATURAL_PRESET["rewardWeights"]]),
    }

    def check_arms(self, base):
        for seed in (0, 1):
            control = walk.configuration(base, "control", seed)
            for arm, paths in self.EXPECTED.items():
                with self.subTest(arm=arm, seed=seed):
                    self.assertEqual(walk.differing_paths(walk.configuration(base, arm, seed), control), paths)
            imitation = walk.configuration(base, "imitation", seed)
            self.assertEqual(walk.differing_paths(imitation, control), [])
            rsi = walk.configuration(base, "rsi", seed)
            self.assertEqual(walk.differing_paths(rsi, imitation), ["environment.referenceInitialisation"])
            self.assertEqual(rsi["environment"]["referenceInitialisation"], {"probability": 0.5})

    def test_each_arm_differs_in_exactly_its_key_paths(self):
        self.check_arms(base_run())

    @unittest.skipUnless(REAL_BASELINE.is_file(), "needs runs/flat-1024/control-0/run.json")
    def test_each_arm_differs_in_exactly_its_key_paths_on_the_real_control(self):
        self.check_arms(json.loads(REAL_BASELINE.read_text()))

    def test_values(self):
        base = base_run()
        self.assertEqual(walk.configuration(base, "narrowtracking", 0)["environment"]["rewardShaping"]["trackingSigma"], 0.25)
        stages = walk.configuration(base, "holdpromotion", 0)["curriculum"]
        self.assertEqual([s["promotion"]["consecutivePasses"] for s in stages], [4, 2, 2])
        natural = walk.configuration(base, "natural", 0)
        self.assertEqual(natural["ppo"]["network"]["observationCount"], 130)
        weights = natural["environment"]["rewardWeights"]
        self.assertEqual((weights["footSlip"], weights["energy"], weights["linearVelocityTracking"]), (0, 0, 1))
        self.assertEqual(natural["environment"]["muscleActuation"]["lowPassCutoffHertz"], 8)

    def test_holdpromotion_refuses_without_the_stage(self):
        base = base_run()
        base["curriculum"][0]["name"] = "standing"
        with self.assertRaises(ValueError):
            walk.configuration(base, "holdpromotion", 0)

    def test_arm_identical_to_its_comparison_is_refused(self):
        base = base_run()
        base["curriculum"][0]["promotion"]["consecutivePasses"] = 4
        with self.assertRaises(ValueError):
            walk.configuration(base, "holdpromotion", 0)

    def test_natural_refuses_a_baseline_with_a_gait_clock(self):
        base = base_run()
        base["environment"]["gaitClock"] = dict(walk.NATURAL_PRESET["gaitClock"])
        with self.assertRaises(ValueError):
            walk.configuration(base, "natural", 0)


class ReferenceOptionTests(PairTestCase):
    def test_reference_is_required_for_imitation_and_rsi(self):
        for arm in ("imitation", "rsi"):
            with self.subTest(arm=arm), self.assertRaises(SystemExit):
                self.main(arm=arm)

    def test_reference_is_refused_for_other_arms(self):
        with self.assertRaises(SystemExit):
            self.main(arm="natural", reference=True)

    def test_rsi_prints_its_difference_from_imitation(self):
        printed = self.main(arm="rsi", reference=True)
        self.assertIn("differs from the imitation arm at: environment.referenceInitialisation", printed)


class PathTests(unittest.TestCase):
    def test_numbers_compare_by_value_and_booleans_do_not_equal_numbers(self):
        self.assertEqual(walk.differing_paths({"a": 1}, {"a": 1.0}), [])
        self.assertEqual(walk.differing_paths({"a": True}, {"a": 1}), ["a"])
        self.assertEqual(walk.differing_paths({"a": [1, {"b": 2}]}, {"a": [1, {"b": 3}]}), ["a[1].b"])
        self.assertEqual(walk.differing_paths({"a": 1}, {"b": 1}), ["a", "b"])

    def test_extra_keys_written_by_the_helper_still_count_as_applied(self):
        requested = {"environment": {"referenceInitialisation": {"probability": 0.5}}}
        saved = {"environment": {"referenceInitialisation": {"probability": 0.5, "joints": ["hip"], "frames": 40}}}
        self.assertEqual(walk.unapplied_settings(requested, {"environment": {}}, saved), [])
        self.assertEqual(walk.unapplied_settings(requested, {"environment": {}}, {"environment": {}}),
                         ["environment.referenceInitialisation"])


if __name__ == "__main__":
    unittest.main()
