#!/usr/bin/env python3
"""Generate or run a single matched pair on one idle GPU. Existing run folders are never overwritten or deleted.

Train exit statuses 0 (passed, finished or stopped), 1 (failed) and 2 (stopped by the supervisor) are reviewed and
summarised; 3 (dry run failed), 130 (a second signal) or any other status stops the pair. A summary is written even
when the review cannot run, with the reason in "reviewError".
"""
import argparse
import copy
import datetime
import hashlib
import fcntl
import time
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ARMS = ('control', 'recovery', 'tracking', 'exploration', 'imitation',
        'narrowtracking', 'holdpromotion', 'natural', 'rsi')
# Arms trained with --reference (the helper adds environment.referenceStride from it).
REFERENCE_ARMS = ('imitation', 'rsi')
# The arm whose configuration an arm must differ from; every other arm is compared with the control.
COMPARED_WITH = {'rsi': 'imitation'}
SEEDS = (0, 1)
BODIES = ("humanoid", "humanoid-realistic", "humanoid-minimal", "humanoid-heavy", "humanoid-fingered")
# `neural-biped train` exit statuses (Sources/neural-biped/TrainCommand.swift, trainCommand): 0 passed, finished or
# stopped by a signal; 1 failed (or any thrown error); 2 stopped by the supervisor; 3 dry run failed; 130 second signal.
REVIEWED_EXIT_STATUSES = (0, 1, 2)
MINIMUM_FREE_BYTES = 40_000_000_000
REVIEW_SCRIPT = Path(__file__).resolve().with_name("review-checkpoints.py")
# Processes that may hold the GPU: the training helper (matched on its whole command line) and the app (matched on
# its exact process name: "Neural Biped Studio" in the app bundle, "NeuralBipedStudio" when run from SwiftPM).
BUSY_QUERIES = (("-fl", "neural-biped"), ("-x", "Neural Biped Studio"), ("-x", "NeuralBipedStudio"))

# The natural-gait preset, from Sources/NeuralBipedKit/Environment/BipedEnvironmentConfiguration+NaturalMotion.swift:
# `BipedEnvironmentConfiguration.natural(gaitClock: true, muscleActuation: true)` and `naturalRewardWeights`. The CLI
# cannot select it (`neural-biped train` takes a whole run.json; only the app's defaults take a gait clock), so the
# keys are written here. JSON keys are the Swift property names (none of these types has custom CodingKeys), and the
# synthesised decoder needs every non-optional key, so each struct is written in full with its Swift defaults.
NATURAL_PRESET = {
    # natural() sets the legacy footSlip and energy terms to 0 (replaced by footContactSlip and costOfTransport),
    # then every entry of naturalRewardWeights.
    "rewardWeights": {
        "footSlip": 0, "energy": 0,
        "costOfTransport": 0.01, "actionAcceleration": 0.02, "jointAcceleration": 5e-5, "swingFootClearance": 0.3,
        "footScuff": 0.5, "footContactSlip": 0.3, "footImpact": 5, "angularMomentum": 5, "upperBodyStability": 0.02,
        "stepTimingSymmetry": 0.5, "doubleFlight": 0.1, "gaitPhaseContact": 0.15,
    },
    # MotionShaping() defaults.
    "motionShaping": {
        "costOfTransportMinimumSpeed": 0.1, "swingClearance": 0.08, "swingClearanceWidth": 0.5, "scuffHeight": 0.5,
        "verticalAngularMomentumWeight": 2.0, "stabilityTiltWeight": 1.0, "walkingFroudeLimit": 0.4,
    },
    # GaitClock() defaults.
    "gaitClock": {
        "strideLengthCoefficient": 2.3, "strideLengthExponent": 0.3, "minimumFrequencyFraction": 0.6,
        "slowStanceFraction": 0.65, "stanceFractionSlope": 0.2, "minimumStanceFraction": 0.35, "edgeWidth": 0.04,
        "randomizePhaseAtReset": True,
    },
    # MuscleActuation() defaults (ActionMapping.towardLimits encodes as its raw value).
    "muscleActuation": {
        "torqueSpeedLimit": True, "maximumSpeedScale": 4.0, "maximumSpeeds": {}, "lowPassCutoffHertz": 8,
        "actionMapping": "towardLimits",
    },
}
# The gait clock adds a sine and a cosine per foot to the observation (ObservationLayout.Field.gaitClock, 2 × feet),
# and the helper's dry run refuses a network whose observationCount differs from the environment's (Preflight.swift).
# The bundled humanoid has two feet, so the natural arm also raises ppo.network.observationCount by 4.
GAIT_CLOCK_OBSERVATIONS = 2 * 2


def read(path):
    return json.loads(path.read_text())


def render(value):
    return json.dumps(value, sort_keys=True, indent=2) + "\n"


def configuration(base, arm, seed):
    result = copy.deepcopy(base)
    result["seed"] = seed
    result["environmentCount"] = 1024
    result["threadCount"] = 6
    result["budget"].update(maximumMinutes=30, stopOnPass=False)
    result.setdefault("checkpoints", {}).pop("recoverVerifiedPromotions", None)
    for stage in result["curriculum"]:
        stage.get("demotion", {}).pop("restoreStageBest", None)
    environment = result["environment"]
    if result.get("evaluation", {}).get("enabled") is False or environment.get("referenceStride"):
        raise ValueError("Use an evaluated baseline without an imitation objective.")
    if arm == "recovery":
        rules = [s['demotion'] for s in result['curriculum'] if 'demotion' in s]
        if not rules:
            raise ValueError("Recovery requires a demotion rule.")
        for rule in rules:
            rule['restoreStageBest'] = True
    elif arm == "tracking":
        environment["rewardWeights"]["linearVelocityTracking"] *= 1.5
    elif arm == "exploration":
        ppo = result["ppo"]
        ppo["entropyCoefficient"] = 2 * ppo.get("entropyCoefficient", ppo["network"].get("entropyCoefficient", 0.001))
    elif arm == "narrowtracking":
        shaping = environment.get("rewardShaping", {})
        if "trackingSigma" not in shaping:
            raise ValueError("narrowtracking needs environment.rewardShaping.trackingSigma in the baseline.")
        shaping["trackingSigma"] = shaping["trackingSigma"] / 2
    elif arm == "holdpromotion":
        stages = [s for s in result.get("curriculum", []) if s.get("name") == "assisted-standing"]
        if len(stages) != 1 or "promotion" not in stages[0]:
            raise ValueError('holdpromotion needs one curriculum stage named "assisted-standing" with a promotion rule.')
        stages[0]["promotion"]["consecutivePasses"] = 4
    elif arm == "natural":
        if any(environment.get(key) is not None for key in ("motionShaping", "gaitClock", "muscleActuation")):
            raise ValueError("The baseline already has natural-motion settings.")
        environment["rewardWeights"].update(NATURAL_PRESET["rewardWeights"])
        for key in ("motionShaping", "gaitClock", "muscleActuation"):
            environment[key] = copy.deepcopy(NATURAL_PRESET[key])
        result["ppo"]["network"]["observationCount"] += GAIT_CLOCK_OBSERVATIONS
    elif arm == "rsi":
        if "referenceInitialisation" in environment:
            raise ValueError("The baseline already sets environment.referenceInitialisation.")
        environment["referenceInitialisation"] = {"probability": 0.5}
    compared = COMPARED_WITH.get(arm, "control")
    if arm not in ("control", "imitation") and result == configuration(base, compared, seed):
        raise ValueError(f"The experimental setting is identical to the {compared}.")
    return result


def differing_paths(a, b, path=""):
    """Key paths (`environment.rewardShaping.trackingSigma`, `curriculum[0].promotion`) where two JSON values differ.
    Numbers compare by value (1 equals 1.0); a boolean never equals a number."""
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in sorted(set(a) | set(b)):
            child = f"{path}.{key}" if path else key
            result += differing_paths(a[key], b[key], child) if key in a and key in b else [child]
        return result
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in differing_paths(x, y, f"{path}[{i}]")]
    return [] if a == b and isinstance(a, bool) == isinstance(b, bool) else [path]


_MISSING = object()


def value_at(value, path):
    for name, index in re.findall(r"([^.\[\]]+)|\[(\d+)\]", path):
        try:
            value = value[int(index)] if index else value[name]
        except (KeyError, IndexError, TypeError):
            return _MISSING
    return value


def contained(wanted, saved):
    """Whether every leaf of `wanted` is present in `saved` with the same value (extra keys in `saved` are fine)."""
    if isinstance(wanted, dict):
        return isinstance(saved, dict) and all(k in saved and contained(v, saved[k]) for k, v in wanted.items())
    return not differing_paths(wanted, saved)


def unapplied_settings(requested, comparison, saved):
    """The arm's own key paths that the helper did not keep in the run's saved run.json (an older helper drops keys
    it does not know, so the run would silently train the comparison arm)."""
    return [path for path in differing_paths(requested, comparison)
            if value_at(requested, path) is not _MISSING and not contained(value_at(requested, path), value_at(saved, path))]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*arguments):
    completed = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), *arguments],
                               capture_output=True, text=True, check=False)
    return completed.stdout.strip() if completed.returncode == 0 else None


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _pgrep(arguments):
    """The process ids pgrep reports for `arguments`, with the description it prints (empty without -l)."""
    completed = subprocess.run(["pgrep", *arguments], capture_output=True, text=True, check=False)
    if completed.returncode not in (0, 1):
        raise SystemExit(f"pgrep {' '.join(arguments)} failed: {completed.stderr.strip()}")
    rows = []
    for line in completed.stdout.splitlines():
        pid, _, description = line.strip().partition(" ")
        if pid.isdigit():
            rows.append((int(pid), description.strip()))
    return rows


def own_process_chain():
    """This process and its ancestors: their command lines may name the helper (`--helper .../neural-biped`)."""
    chain, pid = set(), os.getpid()
    while pid > 1 and pid not in chain:
        chain.add(pid)
        parent = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True,
                                check=False).stdout.strip()
        if not parent.isdigit():
            break
        pid = int(parent)
    return chain


def busy_processes():
    """(pid, description) of other processes that may be using the GPU."""
    own, found = own_process_chain(), {}
    for flag, pattern in BUSY_QUERIES:
        for pid, description in _pgrep([flag, pattern]):
            if pid not in own:
                # pgrep -l truncates process names; an exact-name match is described by the name searched for.
                found.setdefault(pid, description if flag == "-fl" and description else pattern)
    return sorted(found.items())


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
                         and all(locomotion[k]["metrics"]["meanForwardDisplacementMetres"] > 0 for k in walks)
                         and turns["turn-left"]["metrics"]["meanHeadingChangeRadians"] > 0
                         and turns["turn-right"]["metrics"]["meanHeadingChangeRadians"] < 0
                         and all(natural[k]["metrics"]["gait.strides"] > 0 for k in walks))


def seed_artefacts(output, seed):
    """What a started seed leaves behind before its summary exists."""
    return [output / name for name in (f"seed-{seed}", f"review-{seed}", f"seed-{seed}.log", f"review-{seed}.log")]


def move_aside(paths, stamp):
    """Renames each path to `<stem>.incomplete-<stamp><suffix>` beside it. Nothing is deleted."""
    moved = []
    for path in paths:
        target = path.with_name(f"{path.stem}.incomplete-{stamp}{path.suffix}")
        if target.exists():
            raise SystemExit(f"Cannot move {path} aside: {target} already exists.")
        path.rename(target)
        moved.append(target)
    return moved


def last_line(path):
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def train(command, log_path, seed):
    """Runs the helper and returns its exit status. Control-C reaches the helper too (same process group): it
    checkpoints and stops, and this waits for it instead of killing it."""
    with log_path.open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            return process.wait()
        except KeyboardInterrupt:
            print("Interrupted: waiting for the helper to checkpoint and stop (Control-C again stops it at once).",
                  file=sys.stderr, flush=True)
            status = process.wait()
            raise SystemExit(f"Stopped during seed {seed} (train exit status {status}). See {log_path}.")


def train_with_budget(args, command, log_path, seed):
    """Charge wall time including failures and final updates. An interrupted ledger fails closed."""
    with args.campaign.open("a+") as ledger:
        fcntl.flock(ledger.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger.seek(0)
        events = [json.loads(line) for line in ledger]
        if len(events) % 2 or any(
                a["job"] != b["job"] or not 0 <= b["seconds"] < float("inf")
                for a, b in zip(events[::2], events[1::2])):
            raise SystemExit("Unreconciled training in campaign ledger. Check the last run before continuing.")
        spent = sum(row["seconds"] for row in events[1::2])
        limit = (24 if args.qualification else 9) * 3600
        if spent + 1800 > limit:
            raise SystemExit(f"Training budget reached. Charged {spent:.1f} seconds of {limit}.")
        def append(**fields):
            ledger.write(json.dumps(dict(job=str(log_path.resolve()), at=now(), **fields)) + "\n")
            ledger.flush()
            os.fsync(ledger.fileno())
        append(seed=seed, arm=args.arm)
        start = time.monotonic()
        try:
            result = train(command, log_path, seed)
        except SystemExit:
            append(seconds=time.monotonic() - start, stopped=True)
            raise
        append(seconds=time.monotonic() - start, status=result)
        return result


def run_seed(args, helper, seed, cfg, comparison, path):
    output = args.output
    run, review = output / f"seed-{seed}", output / f"review-{seed}"
    log_path, review_log = output / f"seed-{seed}.log", output / f"review-{seed}.log"
    provenance = {
        "helper": str(helper), "helperSHA256": sha256(helper) if helper.is_file() else None,
        "gitHead": git("rev-parse", "HEAD"), "baseline": str(args.baseline.resolve()),
        "baselineSHA256": sha256(args.baseline), "configuration": str(path.resolve()),
        "reference": str(args.reference.resolve()) if args.reference else None,
        "referenceSHA256": sha256(args.reference) if args.reference else None,
        "startedAt": now(), "freeBytesBefore": shutil.disk_usage(output).free,
    }
    porcelain = git("status", "--porcelain")
    provenance["gitDirty"] = None if porcelain is None else bool(porcelain)
    command = [str(helper), "train", "--config", str(path), "--run", str(run), "--no-serve"]
    if args.reference:
        command += ["--reference", str(args.reference.resolve())]
    if args.campaign:
        status = train_with_budget(args, command, log_path, seed)
    else:
        status = train(command, log_path, seed)
    if status not in REVIEWED_EXIT_STATUSES:
        meaning = {3: "the dry run failed", 130: "a second signal stopped it"}.get(status, "an unexpected status")
        raise SystemExit(f"Stopped: train for seed {seed} exited with status {status} ({meaning}). See {log_path}.")

    summary = {"seed": seed, "body": cfg["character"]["builtIn"]["name"], "arm": args.arm, "trainExitStatus": status,
               "seconds": None, "samplesPerSecond": None, "samples": None, "updates": None}
    if (run / "status.json").is_file():
        state = read(run / "status.json")
        # RunStatus (Sources/NeuralBipedKit/Formats/RunRecords.swift): totalSteps are samples, updateIndex updates.
        seconds, samples = state.get("elapsedSeconds"), state.get("totalSteps")
        summary.update(seconds=seconds, samples=samples, updates=state.get("updateIndex"),
                       samplesPerSecond=samples / seconds if samples is not None and seconds else None,
                       runState=state.get("state"), finalStage=state.get("curriculumStage"),
                       stopReason=state.get("message"), progress=state.get("progress"))
    review_command = [sys.executable, str(REVIEW_SCRIPT), str(helper), str(run), str(review)]
    if args.evaluation_seed is not None:
        review_command += ["--evaluation-seed", str(args.evaluation_seed)]
    if args.layout_seed is not None:
        review_command += ["--layout-seed", str(args.layout_seed)]
    with review_log.open("x") as log:
        reviewed = subprocess.run(review_command,
                                  stdout=log, stderr=subprocess.STDOUT, check=False)
    if reviewed.returncode != 0:
        summary["reviewError"] = (f"{last_line(review_log) or 'no output'} (review-checkpoints.py exit status "
                                  f"{reviewed.returncode}; see {review_log})")
    else:
        try:
            summary.update({name: summarise(result) for name, result in read(review / "results.json").items()})
        except (KeyError, IndexError, TypeError, ValueError) as error:
            summary["reviewError"] = f"{type(error).__name__}: {error}"
    if (run / "run.json").is_file():
        effective = read(run / "run.json")
        missing = unapplied_settings(cfg, comparison, effective)
        changed = differing_paths(cfg, effective)
        if args.reference and effective["environment"].get("referenceStride"):
            changed = [key for key in changed if key != "environment.referenceStride"]
        elif args.reference:
            missing.append("environment.referenceStride")
        if args.arm == "rsi" and args.reference:
            start = effective["environment"].get("referenceInitialisation")
            if start and start.get("joints") and start.get("frames"):
                changed = [key for key in changed if key not in ("environment.referenceInitialisation.joints",
                                                                  "environment.referenceInitialisation.frames")]
            elif start:
                missing.append("environment.referenceInitialisation.frames")
        if changed:
            summary["changedSettings"] = changed
        provenance["effectiveSHA256"] = sha256(run / "run.json")
        if missing:
            summary["unappliedSettings"] = missing
            print(f"Warning: the helper's run.json for seed {seed} lacks {', '.join(missing)}; "
                  "the helper may predate these settings.", file=sys.stderr, flush=True)
    else:
        summary["unappliedSettings"] = ["run.json"]
    provenance.update(endedAt=now(), freeBytesAfter=shutil.disk_usage(output).free)
    summary["provenance"] = provenance
    (output / f"summary-{seed}.json").write_text(render(summary))
    print(json.dumps(summary), flush=True)


def prepare_output(parser, args, texts):
    output = args.output
    if not output.exists():
        output.mkdir(parents=True)
        return
    if not args.resume_pair:
        parser.error(f"{output} already exists. Pass --resume-pair to continue the pair in it.")
    if not output.is_dir():
        parser.error(f"{output} is not a folder.")
    held = {seed: output / f"seed-{seed}.json" for seed in texts if (output / f"seed-{seed}.json").exists()}
    if not held and any(output.iterdir()):
        parser.error(f"{output} holds no seed-N.json, so it is not a pair folder; refusing to reuse it.")
    for seed, path in held.items():
        if path.read_bytes() != texts[seed].encode():
            parser.error(f"{path} differs from the configuration this command writes; refusing to reuse {output}.")
    for seed in texts:
        summary = output / f"summary-{seed}.json"
        if summary.exists() and read(summary).get("arm") != args.arm:
            parser.error(f"{summary} is for the {read(summary).get('arm')} arm, not {args.arm}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline",type=Path,help="Native humanoid control run.json")
    parser.add_argument("output",type=Path,help="New folder for this pair (or an existing one with --resume-pair)")
    parser.add_argument("--arm",choices=ARMS,required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="Distinct training seeds")
    parser.add_argument("--body", choices=BODIES, help="Require this body's native baseline")
    parser.add_argument("--campaign", type=Path, help="Shared, append-only 24 h training ledger")
    parser.add_argument("--evaluation-seed", type=int, help="Independent assessment resets, shared across paired arms")
    parser.add_argument("--layout-seed", type=int, help="Independent assessment layout, shared across paired arms")
    parser.add_argument("--qualification", action="store_true", help="Allow use of the reserved 15 hours")
    parser.add_argument("--reference",type=Path,help="Reference motion; required for the imitation and rsi arms")
    parser.add_argument("--helper",type=Path,default=Path(".build/release/neural-biped"))
    parser.add_argument("--run",action="store_true",help="Train and evaluate. Otherwise only prepare the two configurations.")
    parser.add_argument("--resume-pair",action="store_true",
                        help="Continue in an existing output folder whose seed-N.json files match byte for byte; "
                             "seeds with a summary are skipped.")
    parser.add_argument("--discard-incomplete",action="store_true",
                        help="With --resume-pair, move a seed's unfinished run, review and logs aside (renamed with a "
                             "timestamp, never deleted) and train it again.")
    parser.add_argument("--allow-busy",action="store_true",
                        help="Skip the check that no other neural-biped helper or Neural Biped Studio is running.")
    args = parser.parse_args(argv)
    if (args.arm in REFERENCE_ARMS) != bool(args.reference):
        parser.error("Supply --reference for the imitation and rsi pairs, and only for them.")
    if args.reference and not args.reference.is_file():
        parser.error("Missing reference motion.")
    if args.discard_incomplete and not args.resume_pair:
        parser.error("--discard-incomplete only applies with --resume-pair.")
    helper = args.helper.resolve()
    base = read(args.baseline)
    body = base["character"].get("builtIn",{}).get("name")
    if body not in BODIES or args.body and body != args.body:
        parser.error("Use a native baseline for the specified built-in body.")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= s < 2**64 for s in args.seeds):
        parser.error("Seeds must be distinct unsigned 64-bit integers.")
    independent = [v for v in (args.evaluation_seed, args.layout_seed) if v is not None]
    if (any(not 0 <= v < 2**64 or v in args.seeds for v in independent)
            or len(independent) != len(set(independent))):
        parser.error("Choose independent training, evaluation and layout seeds.")
    if args.layout_seed is not None:
        env = base["environment"]
        if not env.get("terrainSensing") or args.layout_seed in (env.get("trainingCourseSeed"),
                                                                 (env.get("terrain") or {}).get("seed")):
            parser.error("Choose a held-out course layout for a policy with terrain sensors.")
    if args.qualification and (not args.campaign or len(independent) != 2):
        parser.error("Qualification requires the campaign ledger and both held-out seeds.")
    if args.campaign and args.allow_busy:
        parser.error("A campaign requires the idle GPU check.")
    compared = COMPARED_WITH.get(args.arm, "control")
    try:
        configs = {seed: configuration(base, args.arm, seed) for seed in args.seeds}
        comparisons = {seed: configuration(base, compared, seed) for seed in args.seeds}
    except ValueError as error:
        parser.error(str(error))
    texts = {seed: render(cfg) for seed, cfg in configs.items()}
    prepare_output(parser, args, texts)
    for seed, cfg in configs.items():
        path = args.output / f"seed-{seed}.json"
        if not path.exists():
            path.write_text(texts[seed])
        print(f"{path.name} differs from the baseline at: {', '.join(differing_paths(cfg, base)) or 'nothing'}")
        if args.arm != compared:
            print(f"{path.name} differs from the {compared} arm at: "
                  f"{', '.join(differing_paths(cfg, comparisons[seed])) or 'nothing'}")
    if not args.run:
        return
    for seed, cfg in configs.items():
        path = args.output / f"seed-{seed}.json"
        if (args.output / f"summary-{seed}.json").exists():
            print(f"Seed {seed} already has a summary; skipped.", flush=True)
            continue
        leftovers = [p for p in seed_artefacts(args.output, seed) if p.exists()]
        if leftovers:
            if not args.discard_incomplete:
                raise SystemExit(f"Seed {seed} was started but has no summary ({', '.join(p.name for p in leftovers)}). "
                                 "Pass --discard-incomplete to move them aside and train it again.")
            stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
            for target in move_aside(leftovers, stamp):
                print(f"Moved aside: {target}", flush=True)
        if not args.allow_busy:
            busy = busy_processes()
            if busy:
                raise SystemExit(f"Stopped before seed {seed}: another process may be using the GPU: "
                                 + "; ".join(f"{pid} {description}" for pid, description in busy)
                                 + ". Pass --allow-busy to start anyway.")
        free = shutil.disk_usage(args.output).free
        if free < MINIMUM_FREE_BYTES:
            raise SystemExit(f"Stopped before seed {seed}. Only {free:,} bytes free.")
        run_seed(args, helper, seed, cfg, comparisons[seed], path)


if __name__ == "__main__":
    main()
