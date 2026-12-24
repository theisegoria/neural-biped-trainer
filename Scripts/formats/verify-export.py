#!/usr/bin/env python3
"""Verify the exact ONNX file on native and route rows. Exit 1 for a rejected policy, 2 for incomplete evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder):
    manifest, vectors, validation, report = [json.loads((folder / name).read_bytes()) for name in
        ("policy.json", "route-vectors.json", "validation.json", "evaluation.json")]
    rows, width, actions = vectors["rows"], manifest["observationCount"], manifest["actionCount"]
    split = vectors["syntheticRows"]
    probes = vectors["probes"]
    names = [row["name"] for row in report["scenarios"]]
    if (split != 64 or split != validation["sampleCount"] or rows <= split or len(probes) != rows - split
            or validation["routeSampleCount"] != len(probes) or len(names) != len(set(names))
            or set(names) != {probe["scenario"] for probe in probes if probe["step"] == 0}
            or vectors["width"] != width or vectors["actionCount"] != actions
            or len(manifest["actionNames"]) != actions or len(set(manifest["actionNames"])) != actions):
        raise ValueError("Inconsistent native, simulation or action coverage.")
    x = np.asarray(vectors["values"], dtype=np.float32).reshape(rows, width)
    expected = np.asarray(vectors["expected"], dtype=np.float32).reshape(rows, actions)
    if not np.isfinite(x).all() or not np.isfinite(expected).all():
        raise ValueError("Invalid input or action.")
    position, grids = 0, []
    for segment in manifest["observationLayout"]:
        if segment["start"] != position or segment["count"] < 0:
            raise ValueError("Invalid observation layout.")
        position += segment["count"]
        if segment["name"] == "terrainHeights":
            grids.append(segment)
    settings = manifest.get("clockEvaluation") or manifest["evaluation"]
    env = settings["environment"]
    sensed = env.get("terrainSensing") is not None
    if (position != width or len(grids) != int(sensed) or (sensed and (grids[0]["count"] != 35
            or grids[0]["start"] != width - 35 or env["terrainSensing"]["version"] != 1))
            or env["assistStrength"] != 0 or env.get("referenceStride") or env.get("referenceInitialisation")):
        raise ValueError("Missing or incompatible observation or evaluation settings.")
    model_path = folder / "policy.onnx"
    model = onnx.load(model_path)
    onnx.checker.check_model(model, full_check=True)
    meta = {p.key: p.value for p in model.metadata_props}
    if meta.get("characterHash") != manifest["characterHash"]:
        raise ValueError("ONNX and native character hashes differ.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    runner = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    actual, = runner.run(["action"], {"observation": x})
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Wrong ONNX output shape or non-finite actions.")
    errors = np.abs(actual - expected).max(axis=1)
    onnx_pass = bool(errors.max() < 1e-5)
    threshold = {"float16": 0.02, "float32": 0.0001}[manifest["coreMLPrecision"]]
    if (validation["precision"] != manifest["coreMLPrecision"] or validation["tolerance"] != threshold
            or vectors["maxRouteError"] != validation["maxRouteError"]):
        raise ValueError("Inconsistent Core ML report.")
    core_errors = [validation["coreMLMaxAbsoluteError"], validation["maxRouteError"]]
    core_pass = all(math.isfinite(v) and 0 <= v <= threshold for v in core_errors)
    all_units = all(u["passed"] is True and 0 <= u["maxAbsoluteError"] <= threshold for u in validation.get("units", []))
    motion = all(r["passed"] is True for r in report["scenarios"])
    native = validation["exportsMatchPolicy"] is True
    if report["passed"] != motion or validation["passed"] != (motion and core_pass and native and all_units):
        raise ValueError("Combined verdict does not match the individual reports.")
    by_scenario = {}
    for name in names:
        indices = [split + i for i, probe in enumerate(probes) if probe["scenario"] == name]
        by_scenario[name] = dict(rows=len(indices), maxError=float(errors[indices].max()),
            nonzeroTerrainRows=int(np.any(np.abs(x[indices, -35:]) > 1e-5, axis=1).sum()) if sensed else None)
    return dict(schema="neural-biped-independent-export/1", runtime=ort.__version__, checker=onnx.__version__,
                files={path.name: digest(path) for path in sorted(folder.iterdir()) if path.is_file()},
                body=settings.get("builtIn"), precision=manifest["coreMLPrecision"], rows=rows,
                syntheticRows=split, routeRows=rows-split, scenarios=by_scenario, onnxPassed=onnx_pass,
                maxONNXError=float(errors.max()), maxNativeVectorONNXError=float(errors[:split].max()),
                maxRouteONNXError=float(errors[split:].max()), coreMLPassed=core_pass and all_units,
                maxCoreMLError=max(core_errors), nativeMatches=native, motionPassed=motion,
                passed=onnx_pass and core_pass and all_units and motion and native)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.bundle)
    except Exception as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
