import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from support import load

q = load("qualification")


class QualificationTests(unittest.TestCase):
    def test_no_evidence_is_thirty_unverified_rows(self):
        report = q.scorecard([], 2)
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["rows"]), 30)
        self.assertEqual(len({(row["surface"], row["body"]) for row in report["rows"]}), 30)
        for row in report["rows"]:
            self.assertEqual(list(row["checks"].values()), [q.OPEN]*3)

    def test_failure_is_not_erased_by_another_seed(self):
        self.assertEqual(q.merge([q.PASS, q.OPEN, q.FAIL]), q.FAIL)
        self.assertEqual(q.merge([q.PASS, q.PASS, q.OPEN]), q.OPEN)
        self.assertEqual(q.merge([]), q.OPEN)

    def test_control_also_requires_independent_evidence_on_every_seed(self):
        control, arm = Path("control").resolve(), Path("recovery").resolve()
        def load_pair(folder, seeds):
            return {s: dict(run={"body": "humanoid"}, final={"flatPass": folder == arm}) for s in seeds}

        suites = {"locomotion": {name: {"passed": True} for name in q.review.LOCOMOTION},
                  "signed-turns": {name: {"passed": True} for name in ("turn-left", "turn-right")},
                  "natural-locomotion": {}}
        for missing, reuse in [(None, False), (0, False), (1, False), (2, False), (None, True)]:
            def assess(folder, seed, body):
                return dict(sha256="a" * 64, flat=folder == arm, reports=suites,
                            independent=folder != control or seed != missing,
                            evaluationSeed=(seed + 1) % 3 if reuse else 103, layoutSeed=203)

            with self.subTest(missing=missing, reuse=reuse), patch.object(q.pairs, "load_pair", load_pair), \
                    patch.object(q.pairs, "ineligible", return_value=None), patch.object(q, "assessment", assess):
                if reuse:
                    with self.assertRaisesRegex(ValueError, "overlaps paired"):
                        q.scorecard([(control, arm)], 2)
                    continue
                result = q.scorecard([(control, arm)], 2)
                rows = [r for r in result["rows"] if r["body"] == "humanoid"]
                self.assertEqual([r["pairedWin"] for r in rows], [missing is None] * len(q.CONDITIONS))
                self.assertEqual(rows[0]["checks"]["physics"], q.PASS)

    def test_recording_seeds_are_checked_beyond_the_first_scenario(self):
        # Locomotion increments UInt64 with wraparound. Both turns use identical starts.
        for suite, start, second in [("locomotion", 2**64 - 1, 0), ("signed-turns", 55, 55)]:
            names = sorted(q.review.LOCOMOTION) if suite == "locomotion" else ["turn-left", "turn-right"]
            rows = [dict(name=name, metrics={}, passed=True) for name in names]
            report = dict(suite=suite, passed=True, scenarios=rows)
            segments = [dict(scenario=name, packetCount=1, evaluationSeed=(start + i) % 2**64)
                        for i, name in enumerate(names)]
            segments[1]["evaluationSeed"] = second
            def check():
                q.review.check_suite(suite, report, segments, {}, evaluation_seed=start)
            check()
            for wrong in (None, second + 1, False):
                segments[1]["evaluationSeed"] = wrong
                with self.assertRaisesRegex(ValueError, "evaluation seed"):
                    check()
            segments[1]["evaluationSeed"] = second
            segments.reverse()
            with self.assertRaisesRegex(ValueError, "scenario order"):
                check()

            if suite == "locomotion":
                with self.assertRaisesRegex(ValueError, "layout"):
                    q.review.check_suite(suite, report, segments, {}, layout_seed=203)

    def test_flat_fails_without_strides_and_unrun_stairs_are_unknown(self):
        suites = {"locomotion": {name: {"passed": True} for name in q.review.LOCOMOTION},
                  "signed-turns": {"turn-left": {"passed": True}, "turn-right": {"passed": True}}}
        record = dict(reports=suites, flat=False, independent=True)
        self.assertEqual(q.gate(record, "flat")[0], q.FAIL)
        self.assertEqual(q.gate(record, "stairs-down")[0], q.OPEN)
        record.update(flat=True, independent=False)
        self.assertEqual(q.gate(record, "flat")[0], q.OPEN)
        record.update(independent=True)
        self.assertEqual(q.gate(record, "flat")[0], q.PASS)

    def test_no_substitution_for_reference_foot_clearance(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            values = {q.M+k: 1 for k in (*q.KINEMATICS, "leftStrides", "rightStrides", "speed")}
            files = []
            for i in range(3):
                path = folder / f"{i}.nbref"
                path.write_bytes(str(i).encode())
                path.with_suffix(".metrics.json").write_text(json.dumps(values))
                files.append(("flat", path))
            with self.assertRaises(ValueError):
                q.calibrate([files[0], files[0]])
            frozen = q.calibrate(files[:2])
            take = folder / "2.json"
            take.write_text(json.dumps(q.calibrate([files[2]])["sources"][0]))
            self.assertEqual(q.human(values, "flat", frozen, take)[0], q.OPEN)
            self.assertEqual(q.human({**values, q.M + "hipRange": 3}, "flat", frozen, take)[0], q.FAIL)
            self.assertEqual(q.human({**values, q.M + "speed": 2}, "flat", frozen, take)[0], q.OPEN)
            self.assertEqual(q.human(values, "rough", frozen, take)[0], q.OPEN)
            with self.assertRaises(ValueError):
                q.human(values, "flat", q.calibrate(files), take)

    def test_flat_uses_independent_speed_matched_takes_and_reports_missing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files, natural = [], {}
            for name, speed in [("walk-forward-slow", 0.2), ("walk-forward-fast", 0.4)]:
                path = root / name
                path.mkdir()
                metrics = {q.M+k: 1 for k in (*q.KINEMATICS, "leftStrides", "rightStrides", "shoeClearance")}
                metrics[q.M+"speed"] = speed
                natural[name] = {"metrics": metrics}
                for stem in ["calibration1", "calibration2", "take"]:
                    clip = path / (stem + ".nbref")
                    clip.write_bytes((name + stem).encode())
                    clip.with_suffix(".metrics.json").write_text(json.dumps(metrics))
                    if stem == "take":
                        descriptor = q.calibrate([("flat", clip)])["sources"][0]
                        (path / "take.json").write_text(json.dumps(descriptor))
                    else:
                        files.append(("flat", clip))
            frozen = q.calibrate(files)
            def check():
                return q.movement_checks(natural, {"surface": "flat"}, frozen, root)
            result = check()
            self.assertEqual(result["human"][0], q.PASS)
            self.assertEqual(result["video"][0], q.OPEN)
            self.assertEqual(len({r["referenceSHA256"] for r in result["scenarios"].values()}), 2)
            fast = root / "walk-forward-fast"
            (fast / "take.json").rename(root / "take.json")
            result = check()
            self.assertEqual(result["human"][0], q.OPEN)
            self.assertEqual(result["scenarios"]["walk-forward-slow"]["human"][0], q.PASS)
            self.assertIn("missing", result["scenarios"]["walk-forward-fast"]["human"][1])
            del natural["walk-forward-fast"]
            self.assertEqual(check()["human"][0], q.OPEN)
            natural["walk-forward-slow"]["metrics"][q.M+"ankleDrift"] = 3
            self.assertEqual(check()["human"][0], q.FAIL)

    def test_legacy_rough_scenario_is_not_a_course_crossing(self):
        for passed in (True, False):
            record = dict(reports={"locomotion": {"rough": dict(passed=passed, metrics={})}}, independent=True)
            self.assertEqual(q.gate(record, "rough")[0], q.OPEN)

    def test_course_requires_a_real_exit(self):
        names = sorted(q.review.LOCOMOTION) + list(q.CONDITIONS[1:])
        def row(name):
            measurements = {"course.episodes": 8, "course.successes": 8, "course.entryX": 1, "course.exitX": 4}
            for i in range(8):
                for key, value in dict(passed=1, failedOrReset=0, leftCourse=0, stableExitSeconds=0.6,
                                       forwardMetres=5, startX=0, startHeading=0).items():
                    measurements[f"course.episode{i}.{key}"] = value
            return dict(name=name, metrics=measurements, passed=True)
        scenarios = [row(name) for name in names]
        report = dict(suite="locomotion", passed=True, scenarios=scenarios)
        segments = [dict(scenario=name, packetCount=3) for name in names]
        def check():
            q.review.check_suite("locomotion", report, segments, {"terrainSensing": {"version": 1}})
        check()
        for segment in segments:
            if segment["scenario"] in q.CONDITIONS[1:]:
                segment["terrain"] = {"seed": 203}
        def check_layout(**environment):
            q.review.check_suite("locomotion", report, segments, {"terrainSensing": {"version": 1}, **environment},
                                 layout_seed=203)
        check_layout()
        with self.assertRaisesRegex(ValueError, "overlaps training"):
            check_layout(terrain={"seed": 203})
        segments[-1]["terrain"]["seed"] = 204
        with self.assertRaisesRegex(ValueError, "layout"):
            check_layout()
        segments[-1].pop("terrain")
        with self.assertRaisesRegex(ValueError, "layout"):
            check_layout()
        for key, value in [("startHeading", 1.2), ("forwardMetres", 0.05), ("leftCourse", 1),
                           ("stableExitSeconds", float("nan")), ("failedOrReset", 1)]:
            damaged = scenarios[-1]["metrics"]
            field = "course.episode7." + key
            saved = damaged[field]
            damaged[field] = value
            with self.assertRaises(ValueError):
                check()
            damaged[field] = saved
