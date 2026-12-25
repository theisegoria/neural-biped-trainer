import Darwin
import Foundation

/// Writes a `PolicySnapshot` as a Core ML package (`.mlpackage`) holding an ML Program, the model type the Neural
/// Engine runs. The graph is `observation -> normalize -> actor -> tanh` with the normaliser baked in as constants:
/// `clip((x - mean) * (1 / sqrt(variance + epsilon)), -clip, clip)`.
///
/// Input `observation`: Float32 `[batch, observationCount]`. Output `action`: Float32 `[batch, actionCount]`, in
/// [-1, 1]. With a fixed batch both shapes are stated in the model description; with an enumerated or flexible batch
/// the input lists its allowed shapes and the output's shape is left to the program, as Core ML requires. The normalizer runs in Float32
/// so small height differences survive centering. Half-precision exports retain all actor weights
/// in Float16. Wide observations accumulate the first projection in Float32 before the Float16 trunk.
public enum CoreMLPolicyExporter {
    /// Core ML specification version 8 (macOS 14 / iOS 17), with MIL opset `CoreML7`.
    static let specificationVersion = 8
    static let opset = "CoreML7"
    public static let inputName = "observation"
    public static let outputName = "action"

    public enum Precision: String, Codable, Sendable, CaseIterable {
        case float32, float16
    }

    /// The batch (first) dimension of the input and output.
    public enum BatchDimension: Codable, Sendable, Equatable {
        /// Exactly this many rows.
        case fixed(Int)
        /// Any of these row counts. Preferred for the Neural Engine, which compiles one plan per shape.
        case enumerated([Int])
        /// Any row count from 1 to `maximum` (nil: unbounded).
        case flexible(maximum: Int?)
    }

    public struct Options: Sendable, Equatable {
        public var precision: Precision
        public var batch: BatchDimension
        public var shortDescription: String
        public var author: String
        /// Stored in the model's metadata (`MLModelDescription.metadata[.creatorDefinedKey]`).
        public var userDefined: [String: String]

        public init(precision: Precision = .float32, batch: BatchDimension = .fixed(1),
                    shortDescription: String = "Neural Biped Studio locomotion policy",
                    author: String = "Neural Biped Studio", userDefined: [String: String] = [:]) {
            self.precision = precision
            self.batch = batch
            self.shortDescription = shortDescription
            self.author = author
            self.userDefined = userDefined
        }
    }

    // MARK: Specification

    /// The serialized `Model` protobuf (the package's `model.mlmodel`).
    public static func modelSpecification(for policy: PolicySnapshot, options: Options = Options()) throws -> Data {
        let (milBatch, defaultBatch, flexibility) = try batchLayout(options.batch)
        let isFixed: Bool
        if case .fixed = milBatch { isFixed = true } else { isFixed = false }
        var model = ProtobufWriter()
        model.int(CoreMLSpec.ModelField.specificationVersion, specificationVersion)
        model.message(CoreMLSpec.ModelField.description) { d in
            d.message(CoreMLSpec.DescriptionField.input,
                      CoreMLSpec.multiArrayFeature(name: inputName, description: "Raw observation, before normalisation.",
                                                   defaultBatch: defaultBatch, width: policy.observationCount, flexibility: flexibility))
            d.message(CoreMLSpec.DescriptionField.output,
                      CoreMLSpec.multiArrayFeature(name: outputName, description: "Deterministic action tanh(mean), in [-1, 1].",
                                                   defaultBatch: isFixed ? defaultBatch : nil, width: policy.actionCount,
                                                   flexibility: .none))
            d.message(CoreMLSpec.DescriptionField.metadata) { m in
                m.string(CoreMLSpec.DescriptionField.metadataShortDescription, options.shortDescription)
                m.string(CoreMLSpec.DescriptionField.metadataVersionString, NeuralBipedKit.version)
                m.string(CoreMLSpec.DescriptionField.metadataAuthor, options.author)
                for key in options.userDefined.keys.sorted() {
                    m.mapEntry(CoreMLSpec.DescriptionField.metadataUserDefined, key: key, string: options.userDefined[key] ?? "")
                }
            }
        }
        model.message(CoreMLSpec.ModelField.mlProgram, program(policy, batch: milBatch, precision: options.precision))
        return model.data
    }

    private static func batchLayout(_ batch: BatchDimension) throws -> (CoreMLSpec.Dimension, Int, CoreMLSpec.BatchFlexibility) {
        switch batch {
        case .fixed(let n):
            guard n >= 1 else { throw BipedError("A Core ML batch size must be at least 1.") }
            return (.fixed(n), n, .none)
        case .enumerated(let sizes):
            let unique = Array(Set(sizes)).sorted()
            guard let first = unique.first, first >= 1 else { throw BipedError("Enumerated Core ML batch sizes must be at least 1.") }
            if unique.count == 1 { return (.fixed(first), first, .none) }
            return (.unknown, first, .enumerated(unique))
        case .flexible(let maximum):
            if let maximum, maximum < 1 { throw BipedError("A Core ML batch maximum must be at least 1.") }
            if maximum == 1 { return (.fixed(1), 1, .none) }
            return (.unknown, 1, .range(lower: 1, upper: maximum))
        }
    }

    /// The MIL program: one `main` function with one block.
    static func program(_ policy: PolicySnapshot, batch: CoreMLSpec.Dimension, precision: Precision) -> ProtobufWriter {
        let dt: CoreMLSpec.DataType = precision == .float16 ? .float16 : .float32
        var ops: [ProtobufWriter] = []
        func tensor(_ dataType: CoreMLSpec.DataType, _ width: Int) -> ProtobufWriter {
            CoreMLSpec.tensorType(dataType, [batch, .fixed(width)])
        }
        func const(_ name: String, _ values: [Float], shape: [Int], dataType: CoreMLSpec.DataType? = nil) {
            let storage = dataType ?? dt
            let type = CoreMLSpec.tensorType(storage, shape.map { .fixed($0) })
            ops.append(CoreMLSpec.operation("const", name: name, inputs: [], outputs: [CoreMLSpec.namedValueType(name, type)],
                                            attributes: [("val", CoreMLSpec.floatValue(values, shape: shape, storage))]))
        }
        func stringConst(_ name: String, _ value: String) {
            ops.append(CoreMLSpec.operation("const", name: name, inputs: [],
                                            outputs: [CoreMLSpec.namedValueType(name, CoreMLSpec.tensorType(.string, []))],
                                            attributes: [("val", CoreMLSpec.stringValue(value))]))
        }
        func op(_ type: String, _ name: String, _ inputs: [(String, String)], width: Int, dataType: CoreMLSpec.DataType? = nil) {
            ops.append(CoreMLSpec.operation(type, name: name, inputs: inputs,
                                            outputs: [CoreMLSpec.namedValueType(name, tensor(dataType ?? dt, width))]))
        }

        let norm = policy.observationNormalizer
        let obs = policy.observationCount
        var current = inputName
        const("norm_mean", norm.mean, shape: [obs], dataType: .float32)
        const("norm_inv_std", norm.variance.map { 1 / ($0 + NormalizerState.epsilon).squareRoot() }, shape: [obs], dataType: .float32)
        const("norm_clip_low", [-norm.clip], shape: [], dataType: .float32)
        const("norm_clip_high", [norm.clip], shape: [], dataType: .float32)
        op("sub", "norm_centered", [("x", current), ("y", "norm_mean")], width: obs, dataType: .float32)
        op("mul", "norm_scaled", [("x", "norm_centered"), ("y", "norm_inv_std")], width: obs, dataType: .float32)
        op("clip", "norm_clipped", [("x", "norm_scaled"), ("alpha", "norm_clip_low"), ("beta", "norm_clip_high")], width: obs, dataType: .float32)
        current = "norm_clipped"

        // The 285-input Fingered fixture exceeds 0.02 in a half-precision
        // reduction. Widen only the long input projection, not the hidden layers.
        let wide = dt == .float16 && obs > 256
        if dt == .float16 {
            stringConst("cast_in_dtype", "fp16")
            stringConst("cast_out_dtype", "fp32")
            if !wide {
                op("cast", "observation_fp16", [("x", current), ("dtype", "cast_in_dtype")], width: obs)
                current = "observation_fp16"
            }
        }
        let layers = policy.actor.layers
        for (i, layer) in layers.enumerated() {
            if wide && i == 0 {
                // MIL linear requires literal weights. A matmul with cast
                // operands permits a full-precision reduction of half weights.
                let m = layer.inputCount, n = layer.outputCount
                for (name, flag) in [("no_transpose", false), ("transpose", true)] {
                    let value = CoreMLSpec.namedValueType(name, CoreMLSpec.tensorType(.bool, []))
                    ops.append(CoreMLSpec.operation("const", name: name, inputs: [], outputs: [value],
                                                    attributes: [("val", CoreMLSpec.boolValue(flag))]))
                }
                func widened(_ name: String, _ values: [Float], _ dims: [Int]) {
                    const(name, values, shape: dims)
                    let shape = CoreMLSpec.tensorType(.float32, dims.map { .fixed($0) })
                    ops.append(CoreMLSpec.operation("cast", name: name + "_fp32",
                        inputs: [("x", name), ("dtype", "cast_out_dtype")],
                        outputs: [CoreMLSpec.namedValueType(name + "_fp32", shape)]))
                }
                widened("projection_weights", layer.weights, [n,m])
                widened("projection_bias", layer.biases, [n])
                op("matmul", "projected", [("x", current), ("y", "projection_weights_fp32"),
                                            ("transpose_x", "no_transpose"), ("transpose_y", "transpose")],
                   width: n, dataType: .float32)
                op("add", "biased", [("x", "projected"), ("y", "projection_bias_fp32")], width: n, dataType: .float32)
                op("cast", "projection_fp16", [("x", "biased"), ("dtype", "cast_in_dtype")], width: n)
                current = "projection_fp16"
            } else {
                const("layer\(i)_weight", layer.weights, shape: [layer.outputCount, layer.inputCount])
                const("layer\(i)_bias", layer.biases, shape: [layer.outputCount])
                op("linear", "layer\(i)_linear", [("x", current), ("weight", "layer\(i)_weight"), ("bias", "layer\(i)_bias")],
                   width: layer.outputCount)
                current = "layer\(i)_linear"
            }
            let activation = i == layers.count - 1 ? policy.actor.outputActivation : policy.actor.hiddenActivation
            switch activation {
            case .identity: break
            case .tanh:
                op("tanh", "layer\(i)_tanh", [("x", current)], width: layer.outputCount)
                current = "layer\(i)_tanh"
            case .relu:
                op("relu", "layer\(i)_relu", [("x", current)], width: layer.outputCount)
                current = "layer\(i)_relu"
            case .elu:
                const("layer\(i)_elu_alpha", [1], shape: [])
                op("elu", "layer\(i)_elu", [("x", current), ("alpha", "layer\(i)_elu_alpha")], width: layer.outputCount)
                current = "layer\(i)_elu"
            }
        }
        let actions = policy.actionCount
        if dt == .float16 {
            op("tanh", "action_fp16", [("x", current)], width: actions)
            op("cast", outputName, [("x", "action_fp16"), ("dtype", "cast_out_dtype")], width: actions, dataType: .float32)
        } else {
            op("tanh", outputName, [("x", current)], width: actions)
        }

        var block = ProtobufWriter()
        block.string(CoreMLSpec.MIL.blockOutputs, outputName)
        for o in ops { block.message(CoreMLSpec.MIL.blockOperations, o) }

        var function = ProtobufWriter()
        function.message(CoreMLSpec.MIL.functionInputs, CoreMLSpec.namedValueType(inputName, tensor(.float32, obs)))
        function.string(CoreMLSpec.MIL.functionOpset, opset)
        function.mapEntry(CoreMLSpec.MIL.functionBlockSpecializations, key: opset, value: block)

        var program = ProtobufWriter()
        program.int(CoreMLSpec.MIL.programVersion, 1)
        program.mapEntry(CoreMLSpec.MIL.programFunctions, key: "main", value: function)
        return program
    }

    // MARK: Package

    /// Fixed item identifiers, so the same policy always gives the same package bytes.
    static let modelItemIdentifier = "2B6D1C0E-5A1F-4C1B-9E39-4E7A1B5D0001"

    /// Writes `policy` as a `.mlpackage` directory at `url`, replacing any existing package there. The package is
    /// assembled beside `url` and moved into place, so a reader never sees half a package.
    public static func write(_ policy: PolicySnapshot, to url: URL, options: Options = Options()) throws {
        let spec = try modelSpecification(for: policy, options: options)
        let fm = FileManager.default
        let staging = url.deletingLastPathComponent().appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        do {
            let coreML = staging.appendingPathComponent("Data/com.apple.CoreML", isDirectory: true)
            try fm.createDirectory(at: coreML, withIntermediateDirectories: true)
            try spec.write(to: coreML.appendingPathComponent("model.mlmodel"))
            let manifest = Manifest(fileFormatVersion: "1.0.0",
                                    itemInfoEntries: [modelItemIdentifier: .init(author: "com.apple.CoreML",
                                                                                 description: "CoreML Model Specification",
                                                                                 name: "model.mlmodel",
                                                                                 path: "com.apple.CoreML/model.mlmodel")],
                                    rootModelIdentifier: modelItemIdentifier)
            try FormatsJSON.prettyEncoder().encode(manifest).write(to: staging.appendingPathComponent("Manifest.json"))
            if renamex_np(staging.path, url.path, UInt32(RENAME_EXCL)) == 0 { return }
            guard errno == EEXIST else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            try PolicyExportContents.checkPackage(at: url)
            guard renamex_np(staging.path, url.path, UInt32(RENAME_SWAP)) == 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            // Staging now contains the old, checked package.
            try fm.removeItem(at: staging)
        } catch {
            try? fm.removeItem(at: staging)
            throw BipedError("Could not write the Core ML package \(url.lastPathComponent): \(error.localizedDescription)")
        }
    }

    struct Manifest: Codable {
        struct Item: Codable {
            var author: String
            var description: String
            var name: String
            var path: String
        }

        var fileFormatVersion: String
        var itemInfoEntries: [String: Item]
        var rootModelIdentifier: String
    }
}
