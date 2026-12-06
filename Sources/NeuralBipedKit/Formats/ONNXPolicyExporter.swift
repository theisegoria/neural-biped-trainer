import Foundation

/// Writes a `PolicySnapshot` as an ONNX model (`policy.onnx`), opset 17, standard operators only: `Sub`, `Mul`, `Clip`
/// for the normaliser, `Gemm` (weights `[out, in]`, `transB = 1`) per layer, and `Tanh` / `Relu` / `Elu` activations.
/// Input `observation` float32 `[batch, observationCount]` with a symbolic batch dimension; output `action` float32
/// `[batch, actionCount]`, in [-1, 1].
public enum ONNXPolicyExporter {
    public static let opsetVersion = 17
    /// IR version 8 is the one paired with opset 17.
    public static let irVersion = 8
    public static let inputName = "observation"
    public static let outputName = "action"
    public static let batchDimensionName = "batch"

    /// onnx.proto field numbers (checked against `onnx/onnx.proto` from onnx 1.23).
    enum Field {
        enum Model {
            static let irVersion = 1, producerName = 2, producerVersion = 3, graph = 7, opsetImport = 8, metadataProps = 14
        }
        enum OperatorSet { static let domain = 1, version = 2 }
        enum Graph { static let node = 1, name = 2, initializer = 5, input = 11, output = 12 }
        enum Node { static let input = 1, output = 2, name = 3, opType = 4, attribute = 5 }
        enum Attribute {
            static let name = 1, f = 2, i = 3, type = 20
            static let typeFloat: Int64 = 1, typeInt: Int64 = 2
        }
        enum Tensor {
            static let dims = 1, dataType = 2, name = 8, rawData = 9
            static let float: Int64 = 1
        }
        enum ValueInfo { static let name = 1, type = 2 }
        enum TypeProto { static let tensorType = 1, elemType = 1, shape = 2 }
        enum Shape { static let dim = 1, dimValue = 1, dimParam = 2 }
        enum StringEntry { static let key = 1, value = 2 }
    }

    /// The serialized `ModelProto`. `metadata` becomes the model's `metadata_props`, in key order.
    public static func modelData(for policy: PolicySnapshot, metadata: [String: String] = [:]) -> Data {
        var graph = ProtobufWriter()
        var initializers: [ProtobufWriter] = []

        func initializer(_ name: String, _ values: [Float], dims: [Int]) {
            var t = ProtobufWriter()
            t.packedInts(Field.Tensor.dims, dims.map(Int64.init))
            t.int(Field.Tensor.dataType, Field.Tensor.float)
            t.string(Field.Tensor.name, name)
            var raw = Data(capacity: 4 * values.count)
            for v in values { withUnsafeBytes(of: v.bitPattern.littleEndian) { raw.append(contentsOf: $0) } }
            t.bytes(Field.Tensor.rawData, raw)
            initializers.append(t)
        }
        func node(_ op: String, _ name: String, inputs: [String], output: String,
                  floatAttributes: [(String, Float)] = [], intAttributes: [(String, Int)] = []) {
            graph.message(Field.Graph.node) { n in
                for i in inputs { n.string(Field.Node.input, i) }
                n.string(Field.Node.output, output)
                n.string(Field.Node.name, name)
                n.string(Field.Node.opType, op)
                for (key, value) in floatAttributes {
                    n.message(Field.Node.attribute) { a in
                        a.string(Field.Attribute.name, key)
                        a.float(Field.Attribute.f, value)
                        a.int(Field.Attribute.type, Field.Attribute.typeFloat)
                    }
                }
                for (key, value) in intAttributes {
                    n.message(Field.Node.attribute) { a in
                        a.string(Field.Attribute.name, key)
                        a.int(Field.Attribute.i, value)
                        a.int(Field.Attribute.type, Field.Attribute.typeInt)
                    }
                }
            }
        }

        let norm = policy.observationNormalizer
        initializer("norm_mean", norm.mean, dims: [policy.observationCount])
        initializer("norm_inv_std", norm.variance.map { 1 / ($0 + NormalizerState.epsilon).squareRoot() }, dims: [policy.observationCount])
        initializer("norm_clip_low", [-norm.clip], dims: [])
        initializer("norm_clip_high", [norm.clip], dims: [])
        node("Sub", "norm_centered", inputs: [inputName, "norm_mean"], output: "norm_centered")
        node("Mul", "norm_scaled", inputs: ["norm_centered", "norm_inv_std"], output: "norm_scaled")
        node("Clip", "norm_clipped", inputs: ["norm_scaled", "norm_clip_low", "norm_clip_high"], output: "norm_clipped")
        var current = "norm_clipped"

        let layers = policy.actor.layers
        for (i, layer) in layers.enumerated() {
            initializer("layer\(i)_weight", layer.weights, dims: [layer.outputCount, layer.inputCount])
            initializer("layer\(i)_bias", layer.biases, dims: [layer.outputCount])
            node("Gemm", "layer\(i)_gemm", inputs: [current, "layer\(i)_weight", "layer\(i)_bias"], output: "layer\(i)_gemm",
                 intAttributes: [("transB", 1)])
            current = "layer\(i)_gemm"
            let activation = i == layers.count - 1 ? policy.actor.outputActivation : policy.actor.hiddenActivation
            switch activation {
            case .identity: break
            case .tanh:
                node("Tanh", "layer\(i)_tanh", inputs: [current], output: "layer\(i)_tanh")
                current = "layer\(i)_tanh"
            case .relu:
                node("Relu", "layer\(i)_relu", inputs: [current], output: "layer\(i)_relu")
                current = "layer\(i)_relu"
            case .elu:
                node("Elu", "layer\(i)_elu", inputs: [current], output: "layer\(i)_elu", floatAttributes: [("alpha", 1)])
                current = "layer\(i)_elu"
            }
        }
        node("Tanh", "action_tanh", inputs: [current], output: outputName)

        graph.string(Field.Graph.name, "neural_biped_policy")
        for t in initializers { graph.message(Field.Graph.initializer, t) }
        graph.message(Field.Graph.input, valueInfo(inputName, width: policy.observationCount))
        graph.message(Field.Graph.output, valueInfo(outputName, width: policy.actionCount))

        var model = ProtobufWriter()
        model.int(Field.Model.irVersion, irVersion)
        model.string(Field.Model.producerName, "Neural Biped Studio")
        model.string(Field.Model.producerVersion, NeuralBipedKit.version)
        model.message(Field.Model.graph, graph)
        model.message(Field.Model.opsetImport) { o in
            o.string(Field.OperatorSet.domain, "")
            o.int(Field.OperatorSet.version, opsetVersion)
        }
        for key in metadata.keys.sorted() {
            model.message(Field.Model.metadataProps) { e in
                e.string(Field.StringEntry.key, key)
                e.string(Field.StringEntry.value, metadata[key] ?? "")
            }
        }
        return model.data
    }

    private static func valueInfo(_ name: String, width: Int) -> ProtobufWriter {
        var v = ProtobufWriter()
        v.string(Field.ValueInfo.name, name)
        v.message(Field.ValueInfo.type) { type in
            type.message(Field.TypeProto.tensorType) { tensor in
                tensor.int(Field.TypeProto.elemType, Field.Tensor.float)
                tensor.message(Field.TypeProto.shape) { shape in
                    shape.message(Field.Shape.dim) { $0.string(Field.Shape.dimParam, batchDimensionName) }
                    shape.message(Field.Shape.dim) { $0.int(Field.Shape.dimValue, width) }
                }
            }
        }
        return v
    }

    /// Writes the model to `url` atomically.
    public static func write(_ policy: PolicySnapshot, to url: URL, metadata: [String: String] = [:]) throws {
        try FormatsJSON.writeAtomically(modelData(for: policy, metadata: metadata), to: url)
    }
}
