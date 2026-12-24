#!/usr/bin/env python3
"""Check native, Core ML and ONNX on all five clocked sensor layouts using untrained fixtures.

First run NBS_SENSOR_FIXTURES=/absolute/fixtures swift test --filter sensorBundleInAStandaloneFolder.
Use this script with the ONNX Python environment, a Release CLI, fixtures, an empty model directory
and a separate evidence directory. Rejection by the movement suite is expected and must be retained.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

NAMES = ("humanoid", "humanoid-minimal", "humanoid-heavy", "humanoid-realistic", "humanoid-fingered")
COURSES = {"rough", "ramp-up", "ramp-down", "stairs-up", "stairs-down"}
spec = importlib.util.spec_from_file_location("review", Path(__file__).resolve().parents[1] / "review-checkpoints.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def verify_reports(folder, exported, original):
    policy = json.loads((folder / "policy.json").read_bytes())
    environment = policy["clockEvaluation"]["environment"]
    played = json.loads((folder / "evaluation.json").read_bytes())
    validation = json.loads((folder / "validation.json").read_bytes())
    if exported["evaluation"]["report"] != played or exported["validation"] != validation:
        raise ValueError("Packaged and command-line evidence differ")
    for report in (original, played):
        review.check_report("locomotion", report, environment)
    for row in original["scenarios"]:
        if row["name"] in COURSES:
            other = next(item["metrics"] for item in played["scenarios"] if item["name"] == row["name"])
            if any(other[key] != value for key, value in row["metrics"].items()
                   if key.endswith((".startHeading", ".startX", ".entryX", ".exitX"))):
                raise ValueError(f"Unmatched native and Core ML starts for {row['name']}")


def run(command, folder, name):
    report = folder / (name + ".json")
    with report.open("x") as output, (folder / (name + ".log")).open("x") as log:
        status = subprocess.run(command, stdout=output, stderr=log).returncode
    if status != 1:
        raise RuntimeError(f"Expected completed movement rejection, got {status}. See {log.name}")
    return json.loads(report.read_bytes())


def check(cli, source, models, evidence):
    verify = Path(__file__).with_name("verify-export.py").resolve()
    models.mkdir(parents=True, exist_ok=False)
    evidence.mkdir(parents=True, exist_ok=False)
    rows = []
    for body in NAMES:
        layout = (source / (body + ".layout")).read_text().strip()
        folder = models / body
        folder.mkdir()
        archive = folder / "untrained.nbpolicy"
        shutil.copyfile(source / body / "policy.nbpolicy", archive)
        for precision in ("float32", "float16"):
            out = folder / precision
            log = evidence / body / precision
            log.mkdir(parents=True)
            flags = ["--episodes", "8", "--threads", "2", "--layout-seed", layout,
                     "--evaluation-seed", "983", "--suite", "locomotion"]
            exported = run([cli, "export", "--policy", archive, "--out", out, "--precision", precision,
                            "--json", *flags], log, "export")
            checked = run([sys.executable, verify, out], log, "runtime")
            native = log / "native-evaluation.json"
            with (log / "native.log").open("x") as stream:
                code = subprocess.run([cli, "evaluate", "--policy", out, "--engine", "native",
                                       "--out", native, *flags], stdout=stream, stderr=stream).returncode
            if code != 1:
                raise RuntimeError(f"Unexpected native result. See {stream.name}")
            original = json.loads(native.read_bytes())
            verify_reports(out, exported, original)
            names = {s["name"] for s in original["scenarios"]}
            if (checked["body"] != body or exported["passed"] or checked["motionPassed"] or original["passed"]
                    or not all(checked[k] for k in ["nativeMatches", "onnxPassed", "coreMLPassed"])
                    or len(original["scenarios"]) != 21 or len(names) != 21 or set(checked["scenarios"]) != names
                    or not COURSES <= names):
                raise ValueError(f"Missing evidence or parity failure in {log}")
            coverage = {name: checked["scenarios"][name]["nonzeroTerrainRows"] for name in sorted(COURSES)}
            if min(coverage.values()) <= 0:
                raise ValueError(f"No nonzero terrain probes in {log}: {coverage}")
            for name in ("evaluation.json", "policy.json", "validation.json"):
                shutil.copyfile(out / name, log / name)
            rows.append(dict(body=body, precision=precision, layout=int(layout), nonzeroRows=coverage,
                             **{key: checked[key] for key in ("maxCoreMLError", "maxONNXError", "routeRows", "motionPassed")}))
            print(body, precision, checked["routeRows"], min(coverage.values()), flush=True)
    summary = {"schema": "neural-biped-fixture-parity/1", "untrained": True, "results": rows}
    (evidence / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cli", "source", "models", "evidence"):
        parser.add_argument(field, type=Path)
    check(**vars(parser.parse_args()))
