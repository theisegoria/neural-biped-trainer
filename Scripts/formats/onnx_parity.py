"""Check an exported policy.onnx with the reference ONNX tooling (test helper, not part of the product).

Usage: onnx_parity.py MODEL.onnx OBSERVATIONS.json

OBSERVATIONS.json is {"rows": R, "width": W, "values": [R * W floats, row-major]}.
Runs onnx.checker (full check, with shape inference) and onnxruntime on the CPU, and prints one JSON object:
{"checker": "ok", "opset": 17, "input_shape": [...], "output_shape": [...], "actions": [R * A floats]}.
Exits non-zero, with the reason on stderr, if the checker or the session rejects the model.
"""

import json
import sys

import numpy as np
import onnx
import onnxruntime as ort


def main() -> int:
    model_path, observations_path = sys.argv[1], sys.argv[2]
    model = onnx.load(model_path)
    onnx.checker.check_model(model, full_check=True)
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))

    def shape(value_info):
        return [d.dim_param if d.HasField("dim_param") else d.dim_value for d in value_info.type.tensor_type.shape.dim]

    with open(observations_path, encoding="utf-8") as f:
        spec = json.load(f)
    x = np.asarray(spec["values"], dtype=np.float32).reshape(spec["rows"], spec["width"])
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    (actions,) = session.run(["action"], {"observation": x})
    json.dump({
        "checker": "ok",
        "opset": opset,
        "input_shape": shape(model.graph.input[0]),
        "output_shape": shape(model.graph.output[0]),
        "actions": [float(v) for v in actions.reshape(-1)],
    }, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
