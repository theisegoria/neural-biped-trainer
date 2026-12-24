"""Shared helpers for the Scripts tests: import a hyphenated script as a module, and a fake training helper."""
import copy
import importlib.util
import os
import stat
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]


def load(name):
    """Imports Scripts/<name>.py (hyphenated names allowed) as a fresh module."""
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Stands in for `neural-biped`. `train` writes a minimal run folder (run.json as given, status.json and, unless
# FAKE_CHECKPOINTS=0, best and latest checkpoints with a valid NBTA header) and exits with FAKE_TRAIN_EXIT.
# `evaluate` writes the report, recording and index review-checkpoints.py checks, passing every scenario when
# FAKE_PASS=1 and only "stand" otherwise. FAKE_DROP_KEY drops one environment key from the saved run.json, as a
# helper that predates the key would. Each call is appended to FAKE_CALLS when it is set.
FAKE_HELPER = r'''#!{python}
import json, os, struct, sys
from pathlib import Path

arguments = sys.argv[1:]
def option(name):
    return arguments[arguments.index(name) + 1]
if os.environ.get("FAKE_CALLS"):
    with open(os.environ["FAKE_CALLS"], "a") as calls:
        calls.write(" ".join(arguments) + "\n")

def checkpoint(update):
    header = json.dumps({{"schema": "neural-biped-checkpoint/1", "progress": {{
        "updatesPerformed": update, "elapsedSeconds": 12.5,
        "curriculum": {{"stageIndex": 2, "assist": 0, "assistDisabled": True}}}}}}).encode()
    return struct.pack("<4sIQQQ", b"NBTA", 1, 0, len(header), 0) + header

if arguments[0] == "train":
    run = Path(option("--run"))
    run.mkdir(parents=True)
    config = json.loads(Path(option("--config")).read_text())
    if "--reference" in arguments:
        config["environment"]["referenceStride"] = {{"samples": [1]}}
    config["environment"].pop(os.environ.get("FAKE_DROP_KEY", "-"), None)
    (run / "run.json").write_text(json.dumps(config))
    (run / "status.json").write_text(json.dumps({{"elapsedSeconds": 10.0, "totalSteps": 24576, "updateIndex": 100,
                                                  "state": "finished", "curriculumStage": "walking"}}))
    if os.environ.get("FAKE_CHECKPOINTS", "1") == "1":
        (run / "checkpoints").mkdir()
        (run / "checkpoints" / "best.nbcheckpoint").write_bytes(checkpoint(50))
        (run / "checkpoints" / "latest.nbcheckpoint").write_bytes(checkpoint(100))
    print("fake train")
    sys.exit(int(os.environ.get("FAKE_TRAIN_EXIT", "0")))

if arguments[0] == "evaluate":
    good = os.environ.get("FAKE_PASS", "0") == "1"
    names = ["turn-left", "turn-right"] if option("--suite") == "signed-turns" else [
        "stand", "walk-forward-slow", "walk-forward-fast", "walk-backward", "sidestep", "turn",
        "command-changes", "push", "low-friction", "high-friction", "added-mass", "observation-noise",
        "action-delay-1", "action-delay-2", "weak-actuators", "strong-actuators"]
    if os.environ.get("FAKE_DUPLICATE"):
        names[-1] = names[0]
    scenarios = [{{"name": name, "passed": good or name == "stand",
                   "metrics": {{"meanSurvivalSeconds": 10.0, "meanForwardDisplacementMetres": 1.5 if good else 0.2,
                               "meanHeadingChangeRadians": -0.5 if name == "turn-right" and not os.environ.get("FAKE_WRONG_TURN") else 0.5, "gait.strides": 4.0 if good else 0.0}}}} for name in names]
    passed = all(s["passed"] for s in scenarios)
    Path(option("--out")).write_text(json.dumps({{"schema": "neural-biped-evaluation/1", "suite": option("--suite"),
                                                 "scenarios": scenarios, "passed": passed}}))
    record = Path(option("--record"))
    record.write_bytes(b"frames")
    record.with_suffix(".nbframes.index.json").write_text(json.dumps({{"segments": [{{"scenario": name, "packetCount": 1}} for name in names]}}))
    sys.exit(0 if passed else 1)
sys.exit(64)
'''


def write_fake_helper(folder):
    path = Path(folder) / "neural-biped"
    path.write_text(FAKE_HELPER.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


# The shape of runs/flat-1024/control-0/run.json, cut down to what walk-trials reads and changes.
BASE_RUN = {
    "schema": "neural-biped-run/1",
    "character": {"builtIn": {"name": "humanoid", "options": {}}},
    "seed": 0, "environmentCount": 1024, "threadCount": 8,
    "budget": {"maximumMinutes": 30, "maximumSamples": 100000000},
    "evaluation": {"everyUpdates": 25},
    "environment": {
        "rewardWeights": {"linearVelocityTracking": 1, "yawRateTracking": 0.5, "footSlip": 0.1, "energy": 0.02,
                          "alive": 0.2},
        "rewardShaping": {"trackingSigma": 0.5, "heightSigmaFraction": 0.1, "softJointLimit": 0.9,
                          "airTimeTarget": 0.3, "airTimeMinimumCommand": 0.1},
    },
    "curriculum": [
        {"name": "assisted-standing", "assist": {"start": 1, "end": 0.3},
         "promotion": {"consecutivePasses": 2, "fallback": {"consecutiveUpdates": 5, "minimumMeanEpisodeLength": 600}}},
        {"name": "assisted-walking", "assist": {"start": 0.3, "end": 0},
         "promotion": {"consecutivePasses": 2}, "demotion": {"consecutiveEvaluations": 3, "scoreBelow": 0.25}},
        {"name": "walking", "assist": {"start": 0, "end": 0},
         "promotion": {"consecutivePasses": 2}, "demotion": {"consecutiveEvaluations": 3, "scoreBelow": 0.25}},
    ],
    "ppo": {"network": {"observationCount": 126, "actionCount": 37, "entropyCoefficient": 0.001}, "seed": 0},
}


def base_run():
    return copy.deepcopy(BASE_RUN)


FAKE_ENVIRONMENT_KEYS = ("FAKE_TRAIN_EXIT", "FAKE_CHECKPOINTS", "FAKE_PASS", "FAKE_DROP_KEY", "FAKE_CALLS")


def clean_environment(**values):
    """os.environ without the fake helper's switches, plus `values`."""
    environment = {k: v for k, v in os.environ.items() if k not in FAKE_ENVIRONMENT_KEYS}
    environment.update({k: str(v) for k, v in values.items()})
    return environment
