#!/usr/bin/env python3
"""Compare a walk-trials arm pair with its control pair, seed by seed, and apply the decision rule.

Reads summary-N.json from both pair folders, prints a Markdown table and writes comparison.json and comparison.md
(by default into the arm folder). An arm beats the control only if it is better on BOTH seeds on the first rule
metric, in this order, that differs between the pairs on either seed: flat pass; scenarios passed; standing survival;
forward displacement on the slow walk; complete strides (slow plus fast walk). Every rule metric is read from the
final (latest) checkpoint; larger is better. Anything else is "no result"; a one-seed win is reported as an
observation.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

spec = importlib.util.spec_from_file_location("walk_trials", Path(__file__).with_name("walk-trials.py"))
walk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(walk)

SEEDS = (0, 1)
CHECKPOINTS = (("best", "best"), ("latest", "final"))
RULE = (("flatPass", "flat pass"), ("passed", "scenarios passed"), ("survival", "standing survival (s)"),
        ("slowForward", "slow-walk forward displacement (m)"), ("strides", "complete strides (slow + fast walk)"))
TOLERANCE = 1e-9


def read_optional(path):
    return json.loads(path.read_text()) if path.is_file() else None


def checkpoint_row(summary, name):
    """The judged figures of one checkpoint in a summary, or None when it was not reviewed."""
    data = (summary or {}).get(name)
    if not isinstance(data, dict):
        return None
    def item(key, index):
        values = data.get(key)
        return values[index] if isinstance(values, list) and len(values) > index else None
    strides = [number(item("strides", 0)), number(item("strides", 1))]
    return {"update": data.get("update"), "passed": data.get("passed"), "flatPass": data.get("flatPass"),
            "survival": data.get("survival"), "slowForward": item("forward", 0), "fastForward": item("forward", 1),
            "slowStrides": strides[0], "fastStrides": strides[1],
            "strides": None if None in strides else strides[0] + strides[1],
            "headingLeft": item("heading", 0), "headingRight": item("heading", 1)}


def load_pair(folder, seeds=SEEDS):
    """{seed: {"summary": ..., "run": run-level figures, "best": row, "final": row}}; a missing seed maps to None."""
    pair = {}
    for seed in seeds:
        path = folder / f"summary-{seed}.json"
        # Bind the displayed comparison to the same bytes we actually judged.
        data = path.read_bytes() if path.is_file() else None
        summary = json.loads(data) if data is not None else None
        if summary is None:
            pair[seed] = None
            continue
        run = {key: summary.get(key) for key in ("trainExitStatus", "updates", "samples", "samplesPerSecond",
                                                 "seconds", "reviewError", "unappliedSettings", "changedSettings",
                                                 "seed", "body", "provenance", "runState", "stopReason", "progress")}
        run["source"] = "summary"
        effective = folder / f"seed-{seed}" / "run.json"
        provenance = run["provenance"] or {}
        settings = read_optional(effective)
        if settings is not None or "configuration" in provenance:
            if (not effective.is_file() or hashlib.sha256(effective.read_bytes()).hexdigest() != provenance.get("effectiveSHA256")):
                run["changedSettings"] = ["effective run.json is missing or changed"]
            elif (settings.get("seed") != seed
                  or settings.get("character", {}).get("builtIn", {}).get("name") != run["body"]):
                run["changedSettings"] = ["effective seed or body differs"]
            for name, _ in CHECKPOINTS:
                checkpoint = folder / f"seed-{seed}" / "checkpoints" / f"{name}.nbcheckpoint"
                if (not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                        != (summary.get(name) or {}).get("checkpoint")):
                    run["reviewError"] = run["reviewError"] or "The saved checkpoint differs from the reviewed file."
        # Summaries written before walk-trials recorded samples and updates: read the run's own status.json.
        status = read_optional(folder / f"seed-{seed}" / "status.json")
        if status and (run["updates"] is None or run["samples"] is None):
            run["updates"], run["samples"] = status.get("updateIndex"), status.get("totalSteps")
            run["source"] = "summary and status.json"
        pair[seed] = {"arm": summary.get("arm"), "run": run, "_settings": settings,
                      "summarySHA256": hashlib.sha256(data).hexdigest(),
                      **{label: checkpoint_row(summary, name) for name, label in CHECKPOINTS}}
    return pair


def number(value):
    """A finite number for the rule, or None. The helper writes non-finite numbers as the strings "nan", "inf"."""
    if isinstance(value, (bool, int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def sign(arm, control):
    difference = arm - control
    return 0 if math.isclose(arm, control, rel_tol=0, abs_tol=TOLERANCE) else (1 if difference > 0 else -1)


def decide(control, arm, seeds=SEEDS):
    """The verdict on final-checkpoint rows {seed: row or None} of both pairs."""
    observations = []
    missing = [seed for seed in seeds if not (control.get(seed) and arm.get(seed))]
    if missing:
        return {"verdict": "no result", "metric": None,
                "reason": f"seed {', '.join(map(str, missing))} has no reviewed final checkpoint in one of the pairs",
                "observations": observations}
    for key, label in RULE:
        values = {seed: (number(control[seed][key]), number(arm[seed][key])) for seed in seeds}
        if any(None in pair for pair in values.values()):
            return {"verdict": "no result", "metric": label, "reason": f"{label} is missing or not finite in a summary",
                    "observations": observations}
        signs = {seed: sign(a, c) for seed, (c, a) in values.items()}
        if all(s == 0 for s in signs.values()):
            continue
        detail = "; ".join(f"seed {seed}: arm {format_value(arm[seed][key])} vs control "
                           f"{format_value(control[seed][key])}" for seed in seeds)
        if all(s > 0 for s in signs.values()):
            return {"verdict": "beats control", "metric": label,
                    "reason": f"better on all paired seeds on {label} ({detail})", "observations": observations}
        better = [seed for seed, s in signs.items() if s > 0]
        worse = [seed for seed, s in signs.items() if s < 0]
        if better:
            observations.append(f"One-seed win on {label}: arm better on seed {', '.join(map(str, better))} ({detail}).")
        elif len(worse) == len(seeds):
            observations.append(f"The control is better on all paired seeds on {label} ({detail}).")
        else:
            observations.append(f"The control is better on seed {', '.join(map(str, worse))} on {label} ({detail}).")
        return {"verdict": "no result", "metric": label,
                "reason": f"{label} is the first metric that differs and the arm is not better on all paired seeds",
                "observations": observations}
    return {"verdict": "no result", "metric": None, "reason": "the pairs are equal on every rule metric",
            "observations": observations}


def verify_settings(control, arm, seeds):
    """Reconstruct both arms from the first effective control. Ignore only the seed
    and the guide payloads generated from identical reference bytes by the helper."""
    base = copy.deepcopy(control[seeds[0]]["_settings"])
    if not base:
        return "missing effective control settings"
    try:
        base["environment"].pop("referenceStride", None)
        guide = frames = None
        for seed in seeds:
            for entry in (control[seed], arm[seed]):
                name = entry["arm"]
                actual = copy.deepcopy(entry["_settings"])
                if not actual:
                    return f"seed {seed} lacks its effective settings"
                if name in walk.REFERENCE_ARMS:
                    stride = actual["environment"].pop("referenceStride")
                    if not stride or (guide is not None and walk.differing_paths(guide, stride)):
                        return "inconsistent reference strides"
                    guide = stride
                    if name == "rsi":
                        start = actual["environment"]["referenceInitialisation"]
                        payload = [start.pop("joints"), start.pop("frames")]
                        if not all(payload) or (frames is not None and walk.differing_paths(frames, payload)):
                            return "inconsistent reference starting poses"
                        frames = payload
                expected = walk.configuration(base, name, seed)
                changed = walk.differing_paths(expected, actual)
                if changed:
                    return f"{name} seed {seed} has unexpected settings at {', '.join(changed[:4])}"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
        return f"incompatible effective settings ({error})"
    return None


def ineligible(control, arm, seeds):
    """Fail closed for both new and old summaries. Old reports remain readable."""
    identity, names = set(), set()
    for seed in seeds:
        for pair in (control, arm):
            entry = pair[seed]
            if not entry or not entry["final"] or not entry["best"]:
                return f"seed {seed} has no complete review"
            run = entry["run"]
            if (run["seed"] != seed or run["trainExitStatus"] != 0 or run["runState"] != "finished"
                    or run["progress"] != 1 or not run["stopReason"] or run["reviewError"]
                    or run["changedSettings"] or run["unappliedSettings"]):
                return f"seed {seed} was stopped, failed, or has unverified settings"
            if (any((number(run[key]) or 0) <= 0 for key in ("samples", "updates", "seconds"))
                    or entry["final"]["update"] != run["updates"]):
                return f"seed {seed} has incomplete work or a stale final checkpoint"
            for row in (entry["best"], entry["final"]):
                if type(row["flatPass"]) is not bool or any(
                        number(v) is None for v in row.values()):
                    return f"seed {seed} has missing or invalid measurements"
                if row["flatPass"] and not (row["slowForward"] > 0 and row["fastForward"] > 0
                        and row["headingLeft"] > 0 > row["headingRight"] and min(row["slowStrides"], row["fastStrides"]) > 0):
                    return f"seed {seed} lacks travel, strides or both signed turns"
            source = run["provenance"] or {}
            digests = tuple(source.get(key) for key in ("helperSHA256", "baselineSHA256", "effectiveSHA256"))
            if run["body"] not in walk.BODIES or not all(isinstance(d, str) and len(d) == 64
                    and all(c in "0123456789abcdef" for c in d) for d in digests):
                return f"seed {seed} has incomplete provenance"
            identity.add((run["body"], *digests[:2]))
        names.add((control[seed]["arm"], arm[seed]["arm"]))
        if arm[seed]["arm"] in ("imitation", "rsi"):
            guide = arm[seed]["run"]["provenance"].get("referenceSHA256")
            if not guide or (arm[seed]["arm"] == "rsi"
                    and guide != control[seed]["run"]["provenance"].get("referenceSHA256")):
                return "reference recordings differ or are missing"
    if len(identity) != 1:
        return "body, baseline or helper differs between runs"
    if len(names) != 1:
        return "inconsistent arms"
    parent, candidate = next(iter(names))
    if (candidate not in walk.ARMS or candidate == parent or parent != walk.COMPARED_WITH.get(candidate, "control")):
        return "unexpected comparison arm"
    if len({arm[s]["run"]["provenance"].get("referenceSHA256") for s in seeds}) != 1:
        return "the candidate used different references"
    return verify_settings(control, arm, seeds)


def common_updates(left, right, seed):
    def assessments(folder):
        base = folder / f"seed-{seed}"
        times = {}
        if (base / "metrics.jsonl").is_file():
            for line in (base / "metrics.jsonl").read_text().splitlines():
                row = json.loads(line)
                times[row["updateIndex"]] = (row["totalSteps"], row["wallTimeSeconds"])
        result = {}
        for path in (base / "evaluations").glob("update-*.json"):
            update = int(path.stem.split("-")[-1])
            if update not in times:
                continue
            report = read_optional(path)
            samples, elapsed = times[update]
            result[update] = dict(samples=samples, seconds=elapsed,
                                  scenarios={r["name"]: r["passed"] for r in report["scenarios"]})
        return result
    a, b = assessments(left), assessments(right)
    return [dict(update=i, control=a[i], arm=b[i], comparable=(
        a[i]["samples"] == b[i]["samples"] and a[i]["scenarios"].keys() == b[i]["scenarios"].keys()))
        for i in sorted(a.keys() & b.keys())]


def format_value(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def markdown(control_folder, arm_folder, control, arm, decision, arm_name, seeds=SEEDS):
    lines = [f"# {arm_folder.name} ({arm_name}) against {control_folder.name}", "",
             f"- Arm pair: `{arm_folder}`", f"- Control pair: `{control_folder}`", "",
             "## Checkpoints", "",
             "| pair | seed | checkpoint | update | scenarios passed | flat pass | stand survival (s) | slow forward (m) "
             "| fast forward (m) | strides slow / fast | heading left / right (rad) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for seed in seeds:
        for _, label in CHECKPOINTS:
            for name, pair in (("control", control), ("arm", arm)):
                entry = pair.get(seed)
                row = entry.get(label) if entry else None
                if row is None:
                    reason = "missing" if entry is None else "not reviewed"
                    lines.append(f"| {name} | {seed} | {label} | {reason} | | | | | | | |")
                    continue
                lines.append(
                    f"| {name} | {seed} | {label} | {format_value(row['update'])} | {format_value(row['passed'])} "
                    f"| {format_value(row['flatPass'])} | {format_value(row['survival'], 2)} "
                    f"| {format_value(row['slowForward'])} | {format_value(row['fastForward'])} "
                    f"| {format_value(row['slowStrides'], 1)} / {format_value(row['fastStrides'], 1)} "
                    f"| {format_value(row['headingLeft'])} / {format_value(row['headingRight'])} |")
    lines += ["", "## Runs", "",
              "| pair | seed | train exit status | updates | samples | samples/s | review error |",
              "|---|---|---|---|---|---|---|"]
    for seed in seeds:
        for name, pair in (("control", control), ("arm", arm)):
            entry = pair.get(seed)
            if entry is None:
                lines.append(f"| {name} | {seed} | missing | | | | |")
                continue
            run = entry["run"]
            error = (run.get("reviewError") or "").replace("|", "\\|")
            lines.append(f"| {name} | {seed} | {format_value(run['trainExitStatus'])} | {format_value(run['updates'])} "
                         f"| {format_value(run['samples'])} | {format_value(run['samplesPerSecond'], 0)} | {error} |")
            if run.get("unappliedSettings"):
                lines.append(f"| | | the helper did not keep: {', '.join(run['unappliedSettings'])} | | | | |")
    lines += ["", "## Decision", "",
              f"**Verdict: {decision['verdict']}** — {decision['reason']}.", "",
              "Rule: the arm beats the control only if it is better on all paired seeds on the first of these final-"
              "checkpoint metrics that differs: " + "; ".join(label for _, label in RULE) + ". Anything else is no result."]
    if decision["observations"]:
        lines += ["", "Observations:", ""] + [f"- {text}" for text in decision["observations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("control", type=Path, help="Control pair folder (walk-trials output)")
    parser.add_argument("arm", type=Path, help="Arm pair folder (walk-trials output)")
    parser.add_argument("--out", type=Path, help="Folder for comparison.json and comparison.md (default: the arm folder)")
    parser.add_argument("--confirmation-seed", type=int, help="Require a fresh third paired result as well")
    args = parser.parse_args(argv)
    seeds = SEEDS
    if args.confirmation_seed is not None:
        if not 2 <= args.confirmation_seed < 2**64:
            parser.error("The confirmation seed must be unused and non-negative.")
        seeds += (args.confirmation_seed,)
    for folder in (args.control, args.arm):
        if not folder.is_dir():
            parser.error(f"{folder} is not a folder.")
    control, arm = load_pair(args.control, seeds), load_pair(args.arm, seeds)
    arm_names = {entry["arm"] for entry in arm.values() if entry}
    arm_name = ", ".join(sorted(n for n in arm_names if n)) or "unknown arm"
    decision = decide({seed: (entry or {}).get("final") for seed, entry in control.items()},
                      {seed: (entry or {}).get("final") for seed, entry in arm.items()}, seeds)
    reason = ineligible(control, arm, seeds)
    for row in (*control.values(), *arm.values()):
        if row:
            row.pop("_settings", None)
    if reason:
        decision = dict(verdict="no result", metric=None, reason=reason, observations=[])
    decision["confirmed"] = bool(len(seeds) == 3 and decision["verdict"] == "beats control"
                                 and all(arm[s]["final"]["flatPass"] for s in seeds))
    text = markdown(args.control.resolve(), args.arm.resolve(), control, arm, decision, arm_name, seeds)
    out = args.out or args.arm
    out.mkdir(parents=True, exist_ok=True)
    report = {"control": str(args.control.resolve()), "arm": str(args.arm.resolve()), "armName": arm_name,
              "seeds": {str(seed): {"control": control[seed], "arm": arm[seed],
                                   "commonUpdates": common_updates(args.control, args.arm, seed)} for seed in seeds},
              "decision": decision, "rule": [label for _, label in RULE], "ruleCheckpoint": "final (latest)"}
    (out / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (out / "comparison.md").write_text(text)
    print(text, end="")
    return decision


if __name__ == "__main__":
    main()
