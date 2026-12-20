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
import json
import math
from pathlib import Path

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
    strides = [item("strides", 0), item("strides", 1)]
    return {"update": data.get("update"), "passed": data.get("passed"), "flatPass": data.get("flatPass"),
            "survival": data.get("survival"), "slowForward": item("forward", 0), "fastForward": item("forward", 1),
            "slowStrides": strides[0], "fastStrides": strides[1],
            "strides": None if None in strides else strides[0] + strides[1],
            "headingLeft": item("heading", 0), "headingRight": item("heading", 1)}


def load_pair(folder):
    """{seed: {"summary": ..., "run": run-level figures, "best": row, "final": row}}; a missing seed maps to None."""
    pair = {}
    for seed in SEEDS:
        summary = read_optional(folder / f"summary-{seed}.json")
        if summary is None:
            pair[seed] = None
            continue
        run = {key: summary.get(key) for key in ("trainExitStatus", "updates", "samples", "samplesPerSecond",
                                                 "seconds", "reviewError", "unappliedSettings")}
        run["source"] = "summary"
        # Summaries written before walk-trials recorded samples and updates: read the run's own status.json.
        status = read_optional(folder / f"seed-{seed}" / "status.json")
        if status and (run["updates"] is None or run["samples"] is None):
            run["updates"], run["samples"] = status.get("updateIndex"), status.get("totalSteps")
            run["source"] = "summary and status.json"
        pair[seed] = {"arm": summary.get("arm"), "run": run,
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


def decide(control, arm):
    """The verdict on final-checkpoint rows {seed: row or None} of both pairs."""
    observations = []
    missing = [seed for seed in SEEDS if not (control.get(seed) and arm.get(seed))]
    if missing:
        return {"verdict": "no result", "metric": None,
                "reason": f"seed {', '.join(map(str, missing))} has no reviewed final checkpoint in one of the pairs",
                "observations": observations}
    for key, label in RULE:
        values = {seed: (number(control[seed][key]), number(arm[seed][key])) for seed in SEEDS}
        if any(None in pair for pair in values.values()):
            return {"verdict": "no result", "metric": label, "reason": f"{label} is missing or not finite in a summary",
                    "observations": observations}
        signs = {seed: sign(a, c) for seed, (c, a) in values.items()}
        if all(s == 0 for s in signs.values()):
            continue
        detail = "; ".join(f"seed {seed}: arm {format_value(arm[seed][key])} vs control "
                           f"{format_value(control[seed][key])}" for seed in SEEDS)
        if all(s > 0 for s in signs.values()):
            return {"verdict": "beats control", "metric": label,
                    "reason": f"better on both seeds on {label} ({detail})", "observations": observations}
        better = [seed for seed, s in signs.items() if s > 0]
        worse = [seed for seed, s in signs.items() if s < 0]
        if better:
            observations.append(f"One-seed win on {label}: arm better on seed {', '.join(map(str, better))} ({detail}).")
        elif len(worse) == len(SEEDS):
            observations.append(f"The control is better on both seeds on {label} ({detail}).")
        else:
            observations.append(f"The control is better on seed {', '.join(map(str, worse))} on {label} ({detail}).")
        return {"verdict": "no result", "metric": label,
                "reason": f"{label} is the first metric that differs and the arm is not better on both seeds",
                "observations": observations}
    return {"verdict": "no result", "metric": None, "reason": "the pairs are equal on every rule metric",
            "observations": observations}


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


def markdown(control_folder, arm_folder, control, arm, decision, arm_name):
    lines = [f"# {arm_folder.name} ({arm_name}) against {control_folder.name}", "",
             f"- Arm pair: `{arm_folder}`", f"- Control pair: `{control_folder}`", "",
             "## Checkpoints", "",
             "| pair | seed | checkpoint | update | scenarios passed | flat pass | stand survival (s) | slow forward (m) "
             "| fast forward (m) | strides slow / fast | heading left / right (rad) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for seed in SEEDS:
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
    for seed in SEEDS:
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
              "Rule: the arm beats the control only if it is better on both seeds on the first of these final-"
              "checkpoint metrics that differs: " + "; ".join(label for _, label in RULE) + ". Anything else is no result."]
    if decision["observations"]:
        lines += ["", "Observations:", ""] + [f"- {text}" for text in decision["observations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("control", type=Path, help="Control pair folder (walk-trials output)")
    parser.add_argument("arm", type=Path, help="Arm pair folder (walk-trials output)")
    parser.add_argument("--out", type=Path, help="Folder for comparison.json and comparison.md (default: the arm folder)")
    args = parser.parse_args(argv)
    for folder in (args.control, args.arm):
        if not folder.is_dir():
            parser.error(f"{folder} is not a folder.")
    control, arm = load_pair(args.control), load_pair(args.arm)
    arm_names = {entry["arm"] for entry in arm.values() if entry}
    arm_name = ", ".join(sorted(n for n in arm_names if n)) or "unknown arm"
    decision = decide({seed: (entry or {}).get("final") for seed, entry in control.items()},
                      {seed: (entry or {}).get("final") for seed, entry in arm.items()})
    text = markdown(args.control.resolve(), args.arm.resolve(), control, arm, decision, arm_name)
    out = args.out or args.arm
    out.mkdir(parents=True, exist_ok=True)
    report = {"control": str(args.control.resolve()), "arm": str(args.arm.resolve()), "armName": arm_name,
              "seeds": {str(seed): {"control": control[seed], "arm": arm[seed]} for seed in SEEDS},
              "decision": decision, "rule": [label for _, label in RULE], "ruleCheckpoint": "final (latest)"}
    (out / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (out / "comparison.md").write_text(text)
    print(text, end="")
    return decision


if __name__ == "__main__":
    main()
