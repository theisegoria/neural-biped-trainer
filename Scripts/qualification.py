#!/usr/bin/env python3
"""Collect evidence for every body and surface. Never promote or modify a model.

Use --pair CONTROL CANDIDATE for each body. Both are walk-trials output directories.
Only the independent latest-checkpoint reviews count. The paired training verdict,
held-out data and all three checks must agree before a row can qualify.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pairs = script("compare-trials")
walk = script("walk-trials")
review = script("review-checkpoints")
CONDITIONS = ("flat", "rough", "ramp-up", "ramp-down", "stairs-up", "stairs-down")
SUITES = ("locomotion", "natural-locomotion", "signed-turns")
CHECKS = ("physics", "human", "video")
KINEMATICS = ("ankleDrift", "strideTime", "stepAsymmetry", "ankleLift", "hipRange")
VISUAL = ("posture", "slipping", "clearance", "transitions", "recovery")
PASS, FAIL, OPEN = "passed", "failed", "unverified"
M = "gait.measured."


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def merge(statuses):
    return FAIL if FAIL in statuses else PASS if statuses and all(v == PASS for v in statuses) else OPEN


def valid(value):
    return type(value) in (int, float) and math.isfinite(value)


def usable(metrics):
    return (all(valid(metrics.get(M + k)) for k in ("leftStrides", "rightStrides", "speed", *KINEMATICS))
            and min(metrics[M + k] for k in ("leftStrides", "rightStrides")) >= 1 and metrics[M + "speed"] > 0)


def calibrate(entries):
    # Calibration is isolated from all simulation outputs and the unopened confirmation set.
    result = {"schema": "biped-reference-calibration/1", "speedFraction": 0.15, "sources": []}
    seen = set()
    for condition, name in entries:
        require(condition in CONDITIONS, "Unknown reference surface")
        path = Path(name)
        checksum = digest(path)
        require(checksum not in seen, "Duplicate reference")
        seen.add(checksum)
        measurements = path.with_suffix(".metrics.json")
        metrics = read(measurements)
        result["sources"].append(dict(surface=condition, source=path.name, sha256=checksum,
                                      metricsSHA256=digest(measurements), metrics=metrics, usable=usable(metrics)))
    return result


def human(metrics, condition, frozen, held_out):
    """Compare dimensionless measurements only within the calibrated speed range."""
    if not frozen or not usable(metrics):
        return OPEN, "No complete measured cycles on both sides or no calibration"
    sources = frozen["sources"]
    speed = metrics[M + "speed"]
    pool = [s for s in sources if s["surface"] == condition and usable(s["metrics"])
            and abs(s["metrics"][M + "speed"] / speed - 1) <= frozen["speedFraction"]]
    if len({s["sha256"] for s in pool}) < 2:
        return OPEN, "Fewer than two compatible calibration takes at this speed"
    if not held_out or not held_out.is_file():
        return OPEN, "Independent confirmation take missing"
    reference = read(held_out)
    clip = held_out.with_suffix(".nbref")
    measurement = held_out.with_suffix(".metrics.json")
    require(reference["surface"] == condition and digest(clip) == reference["sha256"]
            and digest(measurement) == reference["metricsSHA256"], "Reference identity mismatch")
    require(reference["sha256"] not in {s["sha256"] for s in sources}, "Reference reused from calibration")
    measured = read(measurement)
    if not usable(measured) or abs(measured[M + "speed"] / speed - 1) > frozen["speedFraction"]:
        return OPEN, "Unmatched confirmation speed or incomplete reference"
    failed = []
    for name in KINEMATICS:
        values = [s["metrics"][M + name] for s in pool]
        if not min(values) <= measured[M + name] <= max(values):
            return OPEN, "Calibration does not cover the independent reference for " + name
        if not min(values) <= metrics[M + name] <= max(values):
            failed.append(name)
    if failed:
        return FAIL, "Outside calibrated range for " + ", ".join(failed)
    # Ankle lift cannot certify sole clearance on its own. Require a separate
    # measured, surface-relative trace in both sources with a calibrated interval.
    clearance = M + "shoeClearance"
    values = [s["metrics"].get(clearance) for s in pool]
    if not all(valid(x) for x in [*values, measured.get(clearance), metrics.get(clearance)]):
        return OPEN, "Ankle lift measured but actual shoe clearance unsupported"
    if not min(values) <= measured[clearance] <= max(values):
        return OPEN, "Confirmation clearance outside calibration"
    if not min(values) <= metrics[clearance] <= max(values):
        return FAIL, "Shoe clearance outside calibrated range"
    return PASS, "Matched independent kinematics and clearance"


def visual(folder, identity, reference):
    """Require a human review attached to three exact, distinct clips and their common shot."""
    if not folder or not (folder / "review.json").is_file():
        return OPEN, "Matched recordings and review missing"
    receipt = read(folder / "review.json")
    require(receipt["identity"] == identity and receipt.get("reviewer", "").strip(), "Wrong or unsigned review")
    hashes, shots = set(), []
    for role in ("simulation", "export", "reference"):
        clip = folder / (role + ".mp4")
        sidecar = folder / (role + ".json")
        item = read(sidecar)
        require(item["role"] == role and item["identity"] == identity, "Clip provenance mismatch")
        require(digest(sidecar) == receipt["manifests"][role] and digest(clip) == item["sha256"]
                and clip.stat().st_size > 0, "Changed clip or manifest")
        if role == "reference":
            require(reference and reference.is_file() and item["sourceSHA256"] == read(reference)["sha256"],
                    "Reference clip does not match the independent take")
        hashes.add(item["sha256"])
        shot = item["shot"]
        require(all(shot.get(k) is not None for k in ("camera", "start", "commands", "terrain", "episode")),
                "Missing shot details")
        shots.append(shot)
    require(len(hashes) == 3 and shots[0] == shots[1] == shots[2], "Duplicate or unmatched views")
    marks = [receipt["checks"].get(k) for k in VISUAL]
    return merge(marks), "Recorded posture, slipping, clearance, transitions and recovery review"


def movement_checks(natural, identity, frozen, folder):
    """Use the measured speed of each command and retain its individual result."""
    surface = identity["surface"]
    scenarios = ("walk-forward-slow", "walk-forward-fast") if surface == "flat" else (surface,)
    results = {}
    for name in scenarios:
        # Do not silently fall back to a shared take when a speed-specific file is missing.
        directory = folder / name if folder and surface == "flat" else folder
        reference = directory / "take.json" if directory else None
        shot = dict(identity, scenario=name) if surface == "flat" else identity
        if name not in natural:
            missing = (OPEN, "Scenario absent from evaluation")
            results[name] = dict(human=missing, video=missing)
            continue
        measurements = natural[name]["metrics"]
        movement = human(measurements, surface, frozen, reference)
        video = visual(directory, shot, reference)
        results[name] = dict(human=movement, video=video, speed=measurements.get(M + "speed"))
        if reference and reference.is_file():
            results[name]["referenceSHA256"] = read(reference)["sha256"]

    def aggregate(key):
        return (merge([r[key][0] for r in results.values()]),
                [f"{name}: {r[key][1]}" for name, r in results.items()])

    return dict(human=aggregate("human"), video=aggregate("video"), scenarios=results)


def assessment(folder, seed, body):
    summary = read(folder / f"summary-{seed}.json")
    run = folder / f"seed-{seed}"
    training = read(run / "run.json")
    record = folder / f"review-{seed}"
    result = read(record / "results.json")["latest"]
    evidence = record / "latest"
    actual = read(evidence / "run.json")
    unsigned = actual["environment"]
    require(unsigned.get("assistStrength") == 0 and all(unsigned.get(key) is None for key in
            ("referenceStride", "referenceInitialisation")), "Evaluation assistance present")
    require(actual["character"] == training["character"] and actual["seed"] == training["seed"] == seed
            and training["character"]["builtIn"]["name"] == body == summary["body"], "Run or body mismatch")
    expected = dict(training["environment"], assistStrength=0)
    for key in ("referenceStride", "referenceInitialisation"):
        expected.pop(key, None)
    require(actual == dict(training, environment=expected), "Review changed the environment or policy settings")
    sha = digest(run / "checkpoints" / "latest.nbcheckpoint")
    require(sha == digest(evidence / "checkpoints" / "latest.nbcheckpoint") == result["checkpointSHA256"]
            == summary["latest"]["checkpoint"], "Checkpoint mismatch")
    recomputed = walk.summarise(result)
    require(recomputed == summary["latest"], "Summary does not match independent review")
    reports = {}
    for suite in SUITES:
        path = evidence / (suite + ".json")
        recording = evidence / (suite + ".nbframes")
        index = recording.with_suffix(".nbframes.index.json")
        report, segments = read(path), read(index)["segments"]
        require(recording.stat().st_size > 0, "Empty recording")
        review.check_suite(suite, report, segments, unsigned, evaluation_seed=result.get("evaluationSeed"),
                           layout_seed=result.get("layoutSeed"))
        require(report["scenarios"] == result["suites"][suite]["scenarios"], "Changed evaluation")
        if "evidence" in result:
            for file in (recording, path, index):
                require(result["evidence"][suite][file.name] == digest(file), "Changed report or recording")
        reports[suite] = {s["name"]: s for s in report["scenarios"]}
    independent = (result.get("helperSHA256") == summary["provenance"]["helperSHA256"]
                   and result.get("evaluationSeed") is not None and result.get("evaluationSeed") != seed
                   and result.get("layoutSeed") is not None and result["layoutSeed"] not in
                   (training["environment"].get("trainingCourseSeed"), seed, result["evaluationSeed"])
                   and "evidence" in result)
    return dict(sha256=sha, flat=recomputed["flatPass"], reports=reports, independent=independent,
                evaluationSeed=result.get("evaluationSeed"), layoutSeed=result.get("layoutSeed"))


def gate(record, surface):
    suites = record["reports"]
    rows = suites["locomotion"]
    if surface != "flat" and (surface not in rows or "course.successes" not in rows[surface]["metrics"]):
        return OPEN, "Course absent from the policy layout"
    if surface == "flat":
        failed = [name for name in sorted(review.LOCOMOTION) if not rows[name]["passed"]]
        failed += [name for name, row in suites["signed-turns"].items() if not row["passed"]]
        if failed or not record["flat"]:
            return FAIL, "Failed " + (", ".join(failed) if failed else "travel, signed heading or complete strides")
    elif not rows[surface]["passed"]:
        return FAIL, f'{int(rows[surface]["metrics"]["course.successes"])}/8 traversals, movement gate failed'
    if not record["independent"]:
        return OPEN, "Fresh assessment and layout provenance required"
    return PASS, "Unaided held-out physics passed"


def scorecard(comparisons, seed, frozen=None, evidence=None):
    bodies = {}
    for left, right in comparisons:
        control, arm = Path(left).resolve(), Path(right).resolve()
        seeds = (0, 1, seed)
        a, b = pairs.load_pair(control, seeds), pairs.load_pair(arm, seeds)
        present = tuple(s for s in seeds if a[s] and b[s])
        require(present, "No reviewed pairs")
        reason = pairs.ineligible(a, b, present)
        require(not reason, reason)
        body = b[present[0]]["run"]["body"]
        require(body in walk.BODIES and body not in bodies, "Duplicate or unknown body")
        records = {}
        controls_independent = True
        for s in present:
            baseline = assessment(control, s, body)
            controls_independent = controls_independent and baseline["independent"]
            records[s] = assessment(arm, s, body)
            require(all(baseline[k] == records[s][k] for k in ("layoutSeed", "evaluationSeed")), "Unmatched assessments")
            require(all(records[s][k] not in present for k in ("layoutSeed", "evaluationSeed")),
                    "Assessment seed overlaps paired training")
        outcome = pairs.decide({s: a[s]["final"] for s in present}, {s: b[s]["final"] for s in present}, present)
        confirmed = (present == seeds and controls_independent and outcome["verdict"] == "beats control"
                     and all(r["flat"] and r["independent"] for r in records.values()))
        bodies[body] = (confirmed, records)
    rows = []
    for body in walk.BODIES:
        confirmed, records = bodies.get(body, (False, {}))
        for surface in CONDITIONS:
            reviews = []
            for s, item in records.items():
                identity = dict(body=body, surface=surface, trainingSeed=s, checkpointSHA256=item["sha256"],
                                evaluationSeed=item["evaluationSeed"], layoutSeed=item["layoutSeed"])
                folder = evidence / body / surface / str(s) if evidence else None
                physics = gate(item, surface)
                natural = item["reports"]["natural-locomotion"]
                reviews.append(dict(identity=identity, physics=physics,
                                    **movement_checks(natural, identity, frozen, folder)))
            marks = {key: merge([r[key][0] for r in reviews] + ([] if len(reviews) == 3 else [OPEN]))
                     for key in CHECKS}
            rows.append(dict(body=body, surface=surface, checks=marks, pairedWin=confirmed, evidence=reviews,
                             qualified=confirmed and all(v == PASS for v in marks.values())))
    return {"schema": "biped-qualification/1", "confirmationSeed": seed, "rows": rows,
            "passed": all(r["qualified"] for r in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibrate", action="append", nargs=2, metavar=("SURFACE", "FILE"))
    parser.add_argument("--pair", action="append", nargs=2, metavar=("CONTROL", "CANDIDATE"))
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--confirmation-seed", type=int, default=2)
    args = parser.parse_args()
    if args.calibrate:
        if args.pair or args.frozen or args.evidence:
            parser.error("Freeze calibration in a separate run before evaluating candidates.")
        output = calibrate(args.calibrate)
    else:
        if not 2 <= args.confirmation_seed < 2**64:
            parser.error("Use a fresh confirmation seed.")
        output = scorecard(args.pair or [], args.confirmation_seed,
                           read(args.frozen) if args.frozen else None, args.evidence)
        if args.frozen:
            output["calibrationSHA256"] = digest(args.frozen)
    with args.out.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not args.calibrate:
        for key in CHECKS:
            print(key, {v: sum(row["checks"][key] == v for row in output["rows"]) for v in (PASS, FAIL, OPEN)})
        raise SystemExit(0 if output["passed"] else 1)
