#!/usr/bin/env python3
"""Generate or run a single matched pair on one idle GPU. Existing run folders are never overwritten."""
import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

ARMS = ('control', 'recovery', 'tracking', 'exploration', 'imitation')


def read(path):
    return json.loads(path.read_text())


def configuration(base, arm, seed):
    result = copy.deepcopy(base)
    result["seed"] = seed
    result["environmentCount"] = 1024
    result["budget"]["maximumMinutes"] = 30
    if result.get("evaluation", {}).get("enabled") is False or result["environment"].get("referenceStride"):
        raise ValueError("Use an evaluated baseline without an imitation objective.")
    if arm == "recovery":
        rules = [s['demotion'] for s in result['curriculum'] if 'demotion' in s]
        if not rules:
            raise ValueError("Recovery requires a demotion rule.")
        for rule in rules:
            rule['restoreStageBest'] = True
    elif arm == "tracking":
        result["environment"]["rewardWeights"]["linearVelocityTracking"] *= 1.5
    elif arm == "exploration":
        ppo = result["ppo"]
        ppo["entropyCoefficient"] = 2 * ppo.get("entropyCoefficient", ppo["network"].get("entropyCoefficient", 0.001))
    if arm in ("recovery","tracking","exploration") and result == configuration(base, "control", seed):
        raise ValueError("The experimental setting is identical to the control.")
    return result


def summarise(result):
    if not result["assistDisabled"]:
        raise ValueError("Assisted results cannot qualify.")
    suites = result["suites"]
    def rows(name):
        return {x["name"]:x for x in suites[name]["scenarios"]}
    locomotion = rows("locomotion")
    natural = rows("natural-locomotion")
    turns = rows("signed-turns")
    walks = ("walk-forward-slow","walk-forward-fast")
    return dict(update=result["update"], checkpoint=result["checkpointSHA256"],
                passed=len(suites["locomotion"]["passedScenarios"]),
                survival=locomotion["stand"]["metrics"]["meanSurvivalSeconds"],
                forward=[locomotion[key]["metrics"]["meanForwardDisplacementMetres"] for key in walks],
                strides=[natural[key]["metrics"]["gait.strides"] for key in walks],
                heading=[turns[key]["metrics"]["meanHeadingChangeRadians"] for key in ("turn-left","turn-right")],
                flatPass=all(locomotion[k]["passed"] for k in ("stand",*walks))
                         and all(turns[k]["passed"] for k in ("turn-left","turn-right"))
                         and all(natural[k]["metrics"]["gait.strides"] > 0 for k in walks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path,help="Native humanoid control run.json")
    parser.add_argument("output",type=Path,help="New folder for this pair")
    parser.add_argument("--arm",choices=ARMS,required=True)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--helper",type=Path,default=Path(".build/release/neural-biped"))
    parser.add_argument("--run",action="store_true",help="Train and evaluate. Otherwise only prepare the two configurations.")
    args = parser.parse_args()
    if (args.arm == "imitation") != bool(args.reference):
        parser.error("Supply --reference only for the imitation pair.")
    if args.reference and not args.reference.is_file():
        parser.error("Missing reference motion.")
    helper = args.helper.resolve()
    base = read(args.baseline)
    if base["character"].get("builtIn",{}).get("name") != "humanoid":
        parser.error("Choose the bundled humanoid for this comparison.")
    configs = [configuration(base,args.arm,seed) for seed in (0,1)]
    args.output.mkdir(exist_ok=False,parents=True)
    for seed,cfg in enumerate(configs):
        path = args.output / f"seed-{seed}.json"
        path.write_text(json.dumps(cfg,sort_keys=True,indent=2)+"\n")
        if not args.run:
            continue
        free = shutil.disk_usage(args.output).free
        if free < 40_000_000_000:
            raise SystemExit(f"Stopped before seed {seed}. Only {free:,} bytes free.")
        run = args.output / f"seed-{seed}"
        review = args.output / f"review-{seed}"
        command = [helper,"train","--config",path,"--run",run,"--no-serve"]
        if args.reference:
            command += ["--reference",args.reference.resolve()]
        with (args.output / f"seed-{seed}.log").open("x") as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,Path(__file__).with_name("review-checkpoints.py"),helper,run,review],check=True)
        status = read(run / "status.json")
        summary = {name:summarise(result) for name,result in read(review / "results.json").items()}
        summary.update(seed=seed,arm=args.arm,seconds=status["elapsedSeconds"],
                       samplesPerSecond=status["totalSteps"]/status["elapsedSeconds"])
        (args.output / f"summary-{seed}.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
        print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
