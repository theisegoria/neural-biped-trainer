#!/usr/bin/env python3
"""Write a per-update timeline of a training run: timeline.csv (one row per update) and timeline.md (a summary with
the signals around each curriculum promotion and step back).

Reads run.json, metrics.jsonl, log.txt, interventions.jsonl, evaluations/update-NNNNNN.json, status.json and the
checkpoint headers. Nothing is written inside the run folder. Field names follow the Swift writers:
MetricsRecord, InterventionRecord, EvaluationReport and RunStatus (Sources/NeuralBipedKit/Formats/RunRecords.swift),
the log lines of Sources/NeuralBipedKit/Training/RunLoop.swift and the checkpoint header of review-checkpoints.py.
"""
import argparse
import bisect
import csv
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path

# Entropy per action dimension of a Gaussian with log-std 0: ½·ln(2πe). ActorCriticGraph.swift computes the policy
# entropy as Σ logStd + A·(½ + ln√(2π)) over the A action dimensions, which is A times this plus the summed log-std.
HALF_LOG_TWO_PI_E = 0.5 * math.log(2 * math.pi * math.e)
WINDOW = 50
WINDOW_STEP = 10
MAIN_REWARD_TERMS = 5
METRIC_COLUMNS = ("totalSteps", "wallTimeSeconds", "learningRate", "approximateKL", "clipFraction", "entropy",
                  "meanEpisodeLength", "meanReturn", "policyLoss", "valueLoss", "gradientNorm",
                  "collectSamplesPerSecond", "updateSamplesPerSecond")
NOT_LOGGED = (
    "per-update action-saturation fraction (the supervisor sees it; only `action-saturation` interventions are written)",
    "minimum, maximum and exact mean policy log-std (UpdateReport has them; MetricsRecord does not log them)",
    "maximum KL, maximum gradient norm, explained variance, epochs completed, early stopping, non-finite minibatches, "
    "completed episodes and mean per-step reward (UpdateReport fields not copied into metrics.jsonl)",
    "the balance-assist strength per update (see the assist column note) and any assist override set from the app",
    "the curriculum stage (derived from log.txt, see below)",
)

LOG_LINE = re.compile(r"^(\d{4}-\d\d-\d\dT\S+) (.*)$")
STARTED = re.compile(r'^Started: .*?stage "([^"]+)"')
RESUMED = re.compile(r'^Resumed at update (\d+) \((\d+) samples\) in stage "([^"]+)"')
PROGRESS = re.compile(r"^update (\d+)  samples (\d+)  return (\S+)  length (\S+)  (\S+) samples/s  lr (\S+)  "
                      r"stage (.+?)  health (\S+)$")
EVALUATION = re.compile(r"^Evaluation at update (\d+) \((whole suite|stage (.+))\): (\d+)% of (\d+) scenarios passed\.$")
PROMOTED = re.compile(r'^Curriculum: Promoted from "(.+?)" to "(.+?)"(.*)$')
STEPPED_BACK = re.compile(r'^Curriculum: Stepped back from "(.+?)" to "(.+?)" after a regression\.$')
ROLLED_BACK = re.compile(r"^Supervisor: .*?→ Rolled back to ")


def mean_log_std(entropy, action_count):
    """Mean policy log-std of a diagonal Gaussian from its summed (pre-tanh) entropy."""
    if entropy is None or not math.isfinite(entropy) or action_count < 1:
        return math.nan
    return entropy / action_count - HALF_LOG_TWO_PI_E


def finite(value):
    """Numbers as floats; the Swift writers spell non-finite numbers "nan", "inf" and "-inf"."""
    if isinstance(value, str) and value in ("nan", "inf", "-inf"):
        return float(value)
    return value


def read_jsonl(path):
    """Records of a JSON Lines file; a torn last line is skipped as the Swift reader does."""
    if not path.is_file():
        return []
    lines = path.read_text().split("\n")
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise SystemExit(f"Line {index + 1} of {path} is not a valid record.")
        records.append({key: ({k: finite(v) for k, v in value.items()} if isinstance(value, dict) else finite(value))
                        for key, value in record.items()})
    return records


def parse_log(lines, final_stage, rollback_updates=()):
    """Stage changes, curriculum events and evaluation scopes from log.txt.

    Returns a dict with `changes` [(first update, stage, exact)], the stage in effect from that update on (a change at
    the end of update u takes effect from u + 1); `events` [{update, kind, from, to, exact, byFallback}], the update at
    whose end each promotion or step back happened; `scopes` {update: evaluated stage}; `warnings`.
    A promotion or step back right after "Evaluation at update N" happened at N (exact). Without a preceding
    evaluation line (a run without an evaluator) only a lower bound is known, so it is marked inexact. A rollback can
    restore another stage without a curriculum line; its update comes from interventions.jsonl and the stage from the
    next line that names one."""
    changes, events, scopes, warnings = [], [], {}, []
    current, last_update, last_kind, pending = None, 0, None, None
    rollbacks = iter(rollback_updates)

    def settle(stage):
        nonlocal current, pending
        if pending is not None:
            if stage != current:
                changes.append((pending + 1, stage, True))
            current, pending = stage, None

    for raw in lines:
        match = LOG_LINE.match(raw.rstrip("\n"))
        message = match.group(2) if match else raw.rstrip("\n")
        if m := STARTED.match(message):
            current, last_update, last_kind, pending = m.group(1), 0, "start", None
            changes.append((1, current, True))
        elif m := RESUMED.match(message):
            last_update, current, last_kind, pending = int(m.group(1)), m.group(3), "resume", None
            changes.append((last_update + 1, current, True))
        elif m := EVALUATION.match(message):
            update = int(m.group(1))
            stage = final_stage if m.group(2) == "whole suite" else m.group(3)
            settle(stage)
            if current is not None and stage != current:
                warnings.append(f"The evaluation at update {update} names stage {stage}, but the log last showed "
                                f"{current}; the change is placed at that update.")
                changes.append((update, stage, False))
            current, last_update, last_kind = stage, update, "evaluation"
            scopes[update] = m.group(2)
        elif (m := PROMOTED.match(message)) or (m := STEPPED_BACK.match(message)):
            source, target = m.group(1), m.group(2)
            settle(source)
            exact = last_kind == "evaluation"
            update = last_update if exact else last_update + 1
            if current is not None and source != current:
                warnings.append(f"A curriculum change from {source} at update {update} follows {current} in the log.")
            changes.append((update + 1, target, exact))
            events.append({"update": update, "kind": "promoted" if message.startswith("Curriculum: Promoted") else
                           "stepped back", "from": source, "to": target, "exact": exact,
                           "byFallback": m.re is PROMOTED and "training statistics" in m.group(3)})
            current, last_kind = target, "curriculum"
        elif ROLLED_BACK.match(message):
            update = next(rollbacks, None)
            if update is None:
                update = last_update + 1
                warnings.append(f"A rollback after update {last_update} has no matching intervention record.")
            pending = update
        elif m := PROGRESS.match(message):
            update, stage = int(m.group(1)), m.group(7)
            settle(stage)
            if current is not None and stage != current:
                warnings.append(f"Stage {stage} at update {update} follows {current} without a logged change; "
                                f"placed after update {last_update}.")
                changes.append((last_update + 1, stage, False))
            current, last_update, last_kind = stage, update, "progress"
    return {"changes": changes, "events": events, "scopes": scopes, "warnings": warnings}


def stage_lookup(changes):
    """A function from update to (stage during that update, exact)."""
    ordered = sorted(enumerate(changes), key=lambda item: (item[1][0], item[0]))
    starts = [change[0] for _, change in ordered]
    def lookup(update):
        index = bisect.bisect_right(starts, update) - 1
        return (ordered[index][1][1], ordered[index][1][2]) if index >= 0 else (None, False)
    return lookup


def checkpoint_progress(path):
    """The `progress` object of a native checkpoint's header (NBTA archive), or None."""
    try:
        with path.open("rb") as file:
            magic, version, table_size, header_size, _ = struct.unpack("<4sIQQQ", file.read(32))
            if magic != b"NBTA" or version != 1:
                return None
            file.seek(32 + table_size)
            header = json.loads(file.read(header_size))
    except (OSError, struct.error, ValueError):
        return None
    return header.get("progress") if header.get("schema") == "neural-biped-checkpoint/1" else None


def key_metrics(name):
    if name == "stand":
        return ("meanSurvivalSeconds", "survivalFraction")
    if name.startswith("walk"):
        return ("meanForwardDisplacementMetres", "planarVelocityError", "meanSurvivalSeconds")
    if name.startswith("turn"):
        return ("meanHeadingChangeRadians", "yawRateError", "meanSurvivalSeconds")
    return ("planarVelocityError", "meanSurvivalSeconds")


def read_evaluations(folder):
    evaluations = {}
    for path in sorted((folder / "evaluations").glob("update-*.json")):
        match = re.fullmatch(r"update-(\d+)\.json", path.name)
        if match:
            report = json.loads(path.read_text())
            for scenario in report.get("scenarios", []):
                scenario["metrics"] = {k: finite(v) for k, v in scenario.get("metrics", {}).items()}
            evaluations[int(match.group(1))] = report
    return evaluations


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else format(value, ".6g")
    return str(value)


def short(value, digits=3):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if isinstance(value, float):
        return format(value, f".{digits}g")
    return str(value)


def build(folder):
    run = json.loads((folder / "run.json").read_text())
    action_count = run["ppo"]["network"]["actionCount"]
    stages = [stage["name"] for stage in run.get("curriculum", [])]
    final_stage = stages[-1] if stages else None
    metrics = read_jsonl(folder / "metrics.jsonl")
    interventions = read_jsonl(folder / "interventions.jsonl")
    evaluations = read_evaluations(folder)
    log_lines = (folder / "log.txt").read_text(errors="replace").splitlines() if (folder / "log.txt").is_file() else []
    rollbacks = [record["updateIndex"] for record in interventions if record.get("action") == "rollback"]
    parsed = parse_log(log_lines, final_stage, rollbacks)
    lookup = stage_lookup(parsed["changes"])

    # Assist strength: Curriculum.assistStrength is 0 in the final stage and after "assist-not-needed" (the assist is
    # then off for the whole run); otherwise it is known only where a checkpoint header records it.
    assist_disabled = any(record.get("signal") == "assist-not-needed" for record in interventions)
    checkpoint_assist = {}
    for path in sorted((folder / "checkpoints").glob("*.nbcheckpoint")):
        progress = checkpoint_progress(path)
        if progress and "curriculum" in progress:
            state = progress["curriculum"]
            final = stages and state.get("stageIndex") == len(stages) - 1
            checkpoint_assist[progress.get("updatesPerformed")] = (
                0.0 if final or state.get("assistDisabled") else state.get("assist"))

    by_update = {}
    for record in interventions:
        by_update.setdefault(record.get("updateIndex"), []).append(record)
    events_at = {event["update"]: event for event in parsed["events"]}
    terms = sorted({term for record in metrics for term in record.get("rewardTerms", {})})
    scenarios = []
    for report in evaluations.values():
        for scenario in report.get("scenarios", []):
            if scenario["name"] not in scenarios:
                scenarios.append(scenario["name"])
    scenario_columns = [(name, metric) for name in scenarios
                        for metric in ("passed", "score", *key_metrics(name))
                        if metric == "passed" or any(metric in s.get("metrics", {}) for r in evaluations.values()
                                                     for s in r.get("scenarios", []) if s["name"] == name)]

    header = (["update", "samples", "wallTimeSeconds", "stage", "stageExact", "curriculumEvent", "assist",
               "learningRate", "approximateKL", "clipFraction", "entropy", "meanLogStd", "meanEpisodeLength",
               "meanReturn", "policyLoss", "valueLoss", "gradientNorm", "collectSamplesPerSecond",
               "updateSamplesPerSecond"] + [f"reward.{term}" for term in terms]
              + ["eval.scope", "eval.passFraction", "eval.passed", "eval.scenarios"]
              + [f"eval.{name}.{metric}" for name, metric in scenario_columns] + ["interventions"])
    rows = []
    for record in metrics:
        update = record["updateIndex"]
        stage, exact = lookup(update)
        assist = 0.0 if assist_disabled or (stage is not None and stage == final_stage) else checkpoint_assist.get(update)
        event = events_at.get(update)
        row = {"update": update, "samples": record.get("totalSteps"), "wallTimeSeconds": record.get("wallTimeSeconds"),
               "stage": stage, "stageExact": exact,
               "curriculumEvent": f"{event['kind']} {event['from']} -> {event['to']}" if event else None,
               "assist": assist, "meanLogStd": mean_log_std(record.get("entropy"), action_count)}
        for key in METRIC_COLUMNS[2:]:
            row[key] = record.get(key)
        for term in terms:
            row[f"reward.{term}"] = record.get("rewardTerms", {}).get(term)
        report = evaluations.get(update)
        if report:
            results = report.get("scenarios", [])
            passed = sum(1 for s in results if s.get("passed"))
            row.update({"eval.scope": parsed["scopes"].get(update) or report.get("suite"),
                        "eval.passFraction": passed / len(results) if results else 0.0,
                        "eval.passed": passed, "eval.scenarios": len(results)})
            for scenario in results:
                row[f"eval.{scenario['name']}.passed"] = scenario.get("passed")
                for name, metric in scenario_columns:
                    if name == scenario["name"] and metric != "passed":
                        row[f"eval.{name}.{metric}"] = scenario["metrics"].get(metric)
        if update in by_update:
            row["interventions"] = " | ".join(f"{r['signal']}/{r['action']}: {r['detail']}" for r in by_update[update])
        rows.append(row)
    status = json.loads((folder / "status.json").read_text()) if (folder / "status.json").is_file() else {}
    return {"run": run, "header": header, "rows": rows, "parsed": parsed, "evaluations": evaluations,
            "interventions": interventions, "terms": terms, "status": status, "actionCount": action_count,
            "assistDisabled": assist_disabled, "checkpointAssist": checkpoint_assist, "finalStage": final_stage}


def main_terms(rows, terms):
    def magnitude(term):
        values = [abs(r[f"reward.{term}"]) for r in rows
                  if isinstance(r.get(f"reward.{term}"), float) and math.isfinite(r[f"reward.{term}"])]
        return sum(values) / len(values) if values else 0.0
    return [t for t in sorted(terms, key=magnitude, reverse=True) if magnitude(t) > 0][:MAIN_REWARD_TERMS]


def markdown(folder, data):
    rows, parsed, status = data["rows"], data["parsed"], data["status"]
    by_update = {row["update"]: row for row in rows}
    terms = main_terms(rows, data["terms"])
    last = rows[-1] if rows else {}
    lines = [f"# Timeline of `{folder.name}`", "",
             f"- Run folder: `{folder}`",
             f"- Status: {status.get('state', '—')}; {status.get('message') or ''}".rstrip("; "),
             f"- Updates: {len(rows):,} (last {last.get('update', '—')}); samples {last.get('samples') or 0:,}; "
             f"final stage {status.get('curriculumStage', '—')}; action count {data['actionCount']}",
             f"- Evaluations: {len(data['evaluations'])}; interventions: {len(data['interventions'])}; curriculum "
             f"events: {len(parsed['events'])}", "",
             "## How the columns are derived", "",
             "- `meanLogStd` = entropy / actionCount − ½·ln(2πe). The logged entropy is the pre-tanh diagonal Gaussian "
             "entropy summed over the action dimensions, Σ logStd + A·(½ + ln√(2π)) (ActorCriticGraph.swift), not per "
             "dimension and with no tanh-squashing term, averaged over the update's applied minibatches. The derived "
             "value is therefore the dimension-mean log-std averaged over those minibatches.",
             "- `stage` is the stage the update's samples were collected in (the stage after the previous update). "
             "metrics.jsonl does not carry it: it comes from log.txt (\"Started\", \"Resumed\", the `stage` field of "
             "the progress lines every 10 updates, \"Evaluation at update N (stage X)\" and the \"Curriculum:\" lines). "
             "A promotion or step back is dated to the evaluation line just before it (`stageExact` 1); without one "
             "only a lower bound is known (`stageExact` 0).",
             "- `curriculumEvent` marks the update at whose end the stage changed.",
             "- `assist` is the balance-assist strength. It is not logged per update: it is 0 in the final stage and "
             "for the whole run after an `assist-not-needed` intervention"
             + (" (this run has one)" if data["assistDisabled"] else "")
             + "; otherwise it is filled only at updates whose checkpoint header survives "
             f"({len(data['checkpointAssist'])} here).",
             "- `eval.*` columns are filled at updates with an `evaluations/update-NNNNNN.json`; `eval.passFraction` "
             "is the fraction of that report's scenarios passed (Curriculum.score). A stage evaluation covers only "
             "the stage's scenarios.", "",
             "## Not logged", ""] + [f"- {item}" for item in NOT_LOGGED]
    if parsed["warnings"]:
        lines += ["", "## Log parsing warnings", ""] + [f"- {w}" for w in parsed["warnings"]]
    lines += ["", "## Curriculum events", ""]
    if parsed["events"]:
        lines += ["| update | event | from | to | dated exactly |", "|---|---|---|---|---|"]
        lines += [f"| {e['update']} | {e['kind']}{' (training statistics)' if e['byFallback'] else ''} | {e['from']} "
                  f"| {e['to']} | {'yes' if e['exact'] else 'no'} |" for e in parsed["events"]]
    else:
        lines.append("None.")
    counts = Counter((r.get("signal"), r.get("action")) for r in data["interventions"])
    lines += ["", "## Interventions by signal and action", ""]
    lines += [f"- {signal} → {action}: {count}" for (signal, action), count in counts.most_common()] or ["None."]
    columns = ["update", "Δ", "stage", "length", "return", "LR", "KL", "entropy", "log-std"] + terms
    for event in parsed["events"]:
        update = event["update"]
        lines += ["", f"## Update {update}: {event['kind']} {event['from']} → {event['to']}", "",
                  f"Every {WINDOW_STEP} updates from {update - WINDOW} to {update + WINDOW}, plus {update + 1}. "
                  f"Reward terms are the {len(terms)} largest by mean magnitude over the run.", "",
                  "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        offsets = sorted(set(range(-WINDOW, WINDOW + 1, WINDOW_STEP)) | {1})
        for offset in offsets:
            row = by_update.get(update + offset)
            if row is None:
                continue
            cells = [str(row["update"]), f"{offset:+d}", row["stage"] or "—", short(row["meanEpisodeLength"], 4),
                     short(row["meanReturn"], 4), short(row["learningRate"]), short(row["approximateKL"]),
                     short(row["entropy"], 4), short(row["meanLogStd"], 4)]
            cells += [short(row[f"reward.{term}"]) for term in terms]
            lines.append("| " + " | ".join(cells) + " |")
        window = range(update - WINDOW, update + WINDOW + 1)
        evaluated = [u for u in window if u in data["evaluations"]]
        if evaluated:
            lines += ["", "Evaluations in the window:", ""]
            for u in evaluated:
                report = data["evaluations"][u]
                results = report.get("scenarios", [])
                failed = [s["name"] for s in results if not s.get("passed")]
                stand = next((s for s in results if s["name"] == "stand"), None)
                stand_text = (f"; stand survival {short(stand['metrics'].get('meanSurvivalSeconds'))} s"
                              if stand else "")
                lines.append(f"- {u} ({parsed['scopes'].get(u, report.get('suite'))}): "
                             f"{sum(1 for s in results if s.get('passed'))}/{len(results)} passed"
                             + (f", failed {', '.join(failed)}" if failed else "") + stand_text)
        nearby = [r for r in data["interventions"] if r.get("updateIndex") in window]
        quiet = [r for r in nearby if r.get("signal") != "samples-per-second-drop"]
        if nearby:
            lines += ["", "Interventions in the window:", ""]
            lines += [f"- {r['updateIndex']}: {r['signal']} → {r['action']}. {r['detail']}" for r in quiet]
            dropped = len(nearby) - len(quiet)
            if dropped:
                lines.append(f"- {dropped} samples-per-second-drop watch records.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="Run folder (holds run.json and metrics.jsonl)")
    parser.add_argument("--out", type=Path, help="Output folder (default: <run folder>-timeline beside the run folder)")
    args = parser.parse_args(argv)
    folder = args.run.resolve()
    if not (folder / "run.json").is_file() or not (folder / "metrics.jsonl").is_file():
        parser.error(f"{folder} has no run.json and metrics.jsonl.")
    out = (args.out or folder.parent / f"{folder.name}-timeline").resolve()
    if out == folder or folder in out.parents:
        parser.error("Choose an output folder outside the run folder.")
    data = build(folder)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "timeline.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(data["header"])
        for row in data["rows"]:
            writer.writerow([fmt(row.get(column)) for column in data["header"]])
    (out / "timeline.md").write_text(markdown(folder, data))
    print(f"Wrote {out / 'timeline.csv'} ({len(data['rows'])} updates) and {out / 'timeline.md'} "
          f"({len(data['parsed']['events'])} curriculum events).")


if __name__ == "__main__":
    main()
