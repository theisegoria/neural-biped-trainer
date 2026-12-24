#!/usr/bin/env python3
"""Judge best and latest without replacing a live run's reports, recordings or checkpoints."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


LOCOMOTION = frozenset("""
    stand walk-forward-slow walk-forward-fast walk-backward sidestep turn command-changes push
    low-friction high-friction added-mass observation-noise action-delay-1 action-delay-2
    weak-actuators strong-actuators
""".split())
COURSES = frozenset(("rough", "ramp-up", "ramp-down", "stairs-up", "stairs-down"))


def check_report(suite, report, environment):
    for row in report["scenarios"]:
        if not all(type(v) in (int, float) and math.isfinite(v) for v in row["metrics"].values()):
            raise ValueError("Invalid evaluation measurement")
    expected = {"turn-left", "turn-right"} if suite == "signed-turns" else set(LOCOMOTION)
    if suite != "signed-turns" and environment.get("terrainSensing") is not None:
        expected.update(COURSES)
        for row in report["scenarios"]:
            if row["name"] in expected - LOCOMOTION:
                m = row["metrics"]
                if m.get("course.episodes") != 8 or any(f"course.episode{i}.passed" not in m for i in range(8)):
                    raise ValueError("Missing course episode evidence")
                for i in range(8):
                    prefix = f"course.episode{i}."
                    if any(m.get(prefix + key) not in (0, 1) for key in ("passed", "failedOrReset", "leftCourse")):
                        raise ValueError("Invalid course outcome")
                    if (abs(m[prefix + "startHeading"]) > 0.10001 or m[prefix + "startX"] >= m["course.entryX"]
                            or not 0 < m["course.entryX"] < m["course.exitX"]):
                        raise ValueError("Invalid course approach")
                    crossed = (not m[prefix + "failedOrReset"] and not m[prefix + "leftCourse"]
                               and m[prefix + "stableExitSeconds"] >= 0.5
                               and m[prefix + "forwardMetres"] >= m["course.exitX"])
                    if bool(m[prefix + "passed"]) != crossed:
                        raise ValueError("A fall, missed crossing or unstable exit cannot pass")
                passed = sum(m[f"course.episode{i}.passed"] for i in range(8))
                if m.get("course.successes") != passed or (row["passed"] and passed < 7):
                    raise ValueError("Inconsistent course success count")
    elif suite != "signed-turns" and environment.get("terrain") is not None:
        expected.add("rough")
    names = [row["name"] for row in report["scenarios"]]
    if (report["suite"] != suite or len(names) != len(expected) or set(names) != expected
            or any(type(row["passed"]) is not bool for row in report["scenarios"])
            or report["passed"] != all(row["passed"] for row in report["scenarios"])):
        raise ValueError(f"Invalid {suite} report. Expected {sorted(expected)}, got {names}")
    return expected


def check_suite(suite, report, segments, environment, *, evaluation_seed=None, layout_seed=None):
    expected = check_report(suite, report, environment)
    if len(segments) != len(expected) or {row["scenario"] for row in segments if row["packetCount"] > 0} != expected:
        raise ValueError(f"Incomplete {suite} recording")
    for name, seed in (("evaluation", evaluation_seed), ("layout", layout_seed)):
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError(f"Invalid {name} seed")
    if evaluation_seed is not None:
        # EvaluationSuite.selectSeeds increments UInt64 with wraparound, except for matched turns.
        for i, (row, segment) in enumerate(zip(report["scenarios"], segments)):
            actual = segment.get("evaluationSeed")
            wanted = evaluation_seed if suite == "signed-turns" else (evaluation_seed + i) % 2**64
            if segment["scenario"] != row["name"] or type(actual) is not int or actual != wanted:
                raise ValueError(f"Unexpected evaluation seed or scenario order for {suite} {row['name']}")
    if layout_seed is not None and suite != "signed-turns":
        if layout_seed in (environment.get("trainingCourseSeed"), (environment.get("terrain") or {}).get("seed")):
            raise ValueError("The held-out layout overlaps training")
        courses = {row["scenario"]: row["terrain"].get("seed") for row in segments if row.get("terrain")}
        if courses.keys() != COURSES or any(type(seed) is not int or seed != layout_seed for seed in courses.values()):
            raise ValueError("Recorded layout differs from the assessment request")


def review(helper, source, output, selection, evaluation_seed=None, layout_seed=None):
    folder = output / selection
    config = json.loads((source / "run.json").read_text())
    flags = []
    if evaluation_seed is not None:
        flags.extend(("--evaluation-seed", str(evaluation_seed)))
    if layout_seed is not None:
        if not config["environment"].get("terrainSensing"):
            raise ValueError("A layout assessment needs a sensor policy")
        trained = config["environment"].get("trainingCourseSeed")
        if layout_seed in (trained, (config["environment"].get("terrain") or {}).get("seed")):
            raise ValueError("The held-out layout overlaps training")
        flags.extend(("--layout-seed", str(layout_seed)))
    if "file" in config["character"]:
        character_path = Path(config["character"]["file"]["path"])
        config["character"]["file"]["path"] = str((source / character_path).resolve())
    # Alter only the isolated review. Training help is preserved in the source and in the audit.
    environment = config["environment"]
    training = {key: environment.get(key) for key in ("assistStrength", "referenceInitialisation")}
    training["referenceStride"] = environment.pop("referenceStride", None) is not None
    environment.pop("referenceInitialisation", None)
    environment["assistStrength"] = 0
    checkpoints = folder / "checkpoints"
    checkpoints.mkdir(parents=True)
    write_json(folder / "run.json", config)
    checkpoint = checkpoints / (selection + ".nbcheckpoint")
    shutil.copyfile(source / "checkpoints" / checkpoint.name, checkpoint)
    data = checkpoint.read_bytes()
    magic, version, table_size, header_size, _ = struct.unpack_from("<4sIQQQ", data)
    if magic != b"NBTA" or version != 1:
        raise ValueError("Unknown tensor archive format")
    start = 32 + table_size
    header = json.loads(data[start:start + header_size])
    if header["schema"] != "neural-biped-checkpoint/1":
        raise ValueError("Expected a native training checkpoint")
    progress = header["progress"]
    result = {"checkpointSHA256": hashlib.sha256(data).hexdigest(),
              "update": progress["updatesPerformed"], "elapsedSeconds": progress["elapsedSeconds"],
              "training": dict(training, curriculum=progress["curriculum"]),
              "assistDisabled": True, "suites": {}, "helperSHA256": hashlib.sha256(helper.read_bytes()).hexdigest(),
              "evaluationSeed": evaluation_seed, "layoutSeed": layout_seed, "evidence": {}}
    for suite in ("locomotion", "signed-turns", "natural-locomotion"):
        report_file = folder / (suite + ".json")
        recording = folder / (suite + ".nbframes")
        with (folder / (suite + ".log")).open("w") as log:
            completed = subprocess.run(
                [helper, "evaluate", "--run", folder, "--checkpoint", selection, "--suite", suite,
                 "--threads", "4", "--episodes", "8", "--record", recording, "--out", report_file, *flags],
                stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode not in (0, 1):
            raise RuntimeError(f"{selection} {suite} failed to execute. See {log.name}")
        report = json.loads(report_file.read_text())
        segments = json.loads(recording.with_suffix(".nbframes.index.json").read_text())["segments"]
        if completed.returncode != int(not report["passed"]) or not recording.stat().st_size or not segments:
            raise ValueError(f"Incomplete result for {selection} {suite}")
        effective = json.loads((folder / "run.json").read_text())["environment"]
        if effective.get("assistStrength") != 0 or any(effective.get(k) is not None
                for k in ("referenceStride", "referenceInitialisation")):
            raise ValueError("Assistance in evaluation configuration")
        check_suite(suite, report, segments, effective, evaluation_seed=evaluation_seed, layout_seed=layout_seed)
        files = (report_file, recording, recording.with_suffix(".nbframes.index.json"))
        result["evidence"][suite] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        result["suites"][suite] = {"passed": report["passed"],
                                  "passedScenarios": [s["name"] for s in report["scenarios"] if s["passed"]],
                                  "scenarios": report["scenarios"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helper", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path, help="new review folder")
    parser.add_argument("--evaluation-seed", type=int)
    parser.add_argument("--layout-seed", type=int)
    args = parser.parse_args()
    if any(v is not None and not 0 <= v < 2**64 for v in (args.evaluation_seed, args.layout_seed)):
        parser.error("Assessment seeds must be unsigned 64-bit integers.")
    args.output.mkdir(parents=True, exist_ok=False)
    result = {kind: review(args.helper.resolve(), args.run.resolve(), args.output.resolve(), kind, args.evaluation_seed, args.layout_seed)
              for kind in ("best", "latest")}
    write_json(args.output / "results.json", result)


if __name__ == "__main__":
    main()
