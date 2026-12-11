#!/usr/bin/env python3
"""Judge best and latest without replacing a live run's reports, recordings or checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def review(helper, source, output, selection):
    folder = output / selection
    config = json.loads((source / "run.json").read_text())
    if "file" in config["character"]:
        character_path = Path(config["character"]["file"]["path"])
        config["character"]["file"]["path"] = str((source / character_path).resolve())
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
              "assistDisabled": progress["curriculum"].get("assistDisabled", False), "suites": {}}
    for suite in ("locomotion", "signed-turns", "natural-locomotion"):
        report_file = folder / (suite + ".json")
        recording = folder / (suite + ".nbframes")
        with (folder / (suite + ".log")).open("w") as log:
            completed = subprocess.run(
                [helper, "evaluate", "--run", folder, "--checkpoint", selection, "--suite", suite,
                 "--threads", "4", "--episodes", "8", "--record", recording, "--out", report_file],
                stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode not in (0, 1):
            raise RuntimeError(f"{selection} {suite} failed to execute. See {log.name}")
        report = json.loads(report_file.read_text())
        segments = json.loads(recording.with_suffix(".nbframes.index.json").read_text())["segments"]
        if completed.returncode != int(not report["passed"]) or not recording.stat().st_size or not segments:
            raise ValueError(f"Incomplete result for {selection} {suite}")
        if suite == "locomotion" and len(report["scenarios"]) != 16:
            raise ValueError("The fixed locomotion score requires all 16 scenarios")
        result["suites"][suite] = {"passed": report["passed"],
                                  "passedScenarios": [s["name"] for s in report["scenarios"] if s["passed"]],
                                  "scenarios": report["scenarios"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helper", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path, help="new review folder")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {kind: review(args.helper.resolve(), args.run.resolve(), args.output.resolve(), kind)
              for kind in ("best", "latest")}
    write_json(args.output / "results.json", result)


if __name__ == "__main__":
    main()
