import CoreML
import Foundation

/// Compiles and loads an exported policy package and runs it, for validating exports and for evaluation through
/// Core ML. One instance per thread.
public final class CoreMLPolicyRunner {
    public let model: MLModel
    public let observationCount: Int
    /// From the model description, or for a flexible-batch model (whose output shape the program decides) from the
    /// probe prediction `load` makes.
    private var knownActionCount: Int?
    public var actionCount: Int { knownActionCount ?? 0 }
    private let compiledURL: URL

    private init(model: MLModel, compiledURL: URL, observationCount: Int, actionCount: Int?) {
        self.model = model
        self.compiledURL = compiledURL
        self.observationCount = observationCount
        knownActionCount = actionCount
    }

    deinit { try? FileManager.default.removeItem(at: compiledURL) }

    /// Core ML's *planned* device for each operation. This is a prediction,
    /// not runtime utilisation. Loading it separately keeps inspection time
    /// out of the measured cost of swapping weights between rollouts.
    func devicePlan() async throws -> [String: Int] {
        let plan = try await MLComputePlan.load(contentsOf: compiledURL, configuration: model.configuration)
        guard case .program(let program) = plan.modelStructure else { return [:] }
        var counts = [String: Int]()
        func collect(_ block: MLModelStructure.Program.Block) {
            for operation in block.operations {
                if let usage = plan.deviceUsage(for: operation) {
                    let name: String
                    switch usage.preferred {
                    case .cpu: name = "CPU"
                    case .gpu: name = "GPU"
                    case .neuralEngine: name = "ANE"
                    @unknown default: name = "unknown"
                    }
                    counts[name + "." + operation.operatorName, default: 0] += 1
                }
                for child in operation.blocks { collect(child) }
            }
        }
        for function in program.functions.values { collect(function.block) }
        return counts
    }

    /// Compiles the package at `packageURL` (`MLModel.compileModel(at:)`) and loads it on `computeUnits`.
    public static func load(packageURL: URL, computeUnits: MLComputeUnits) async throws -> CoreMLPolicyRunner {
        let compiled: URL
        do { compiled = try await MLModel.compileModel(at: packageURL) } catch {
            throw BipedError("Core ML could not compile \(packageURL.lastPathComponent): \(error.localizedDescription)")
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let model: MLModel
        do { model = try await MLModel.load(contentsOf: compiled, configuration: configuration) } catch {
            try? FileManager.default.removeItem(at: compiled)
            throw BipedError("Core ML could not load \(packageURL.lastPathComponent): \(error.localizedDescription)")
        }
        let inputs = model.modelDescription.inputDescriptionsByName
        let outputs = model.modelDescription.outputDescriptionsByName
        guard let input = inputs[CoreMLPolicyExporter.inputName]?.multiArrayConstraint, input.shape.count == 2,
              let output = outputs[CoreMLPolicyExporter.outputName]?.multiArrayConstraint,
              output.shape.count == 2 || output.shape.isEmpty else {
            try? FileManager.default.removeItem(at: compiled)
            throw BipedError("\(packageURL.lastPathComponent) is not a policy model: it needs a 2-D \"observation\" input and \"action\" output.")
        }
        let runner = CoreMLPolicyRunner(model: model, compiledURL: compiled, observationCount: input.shape[1].intValue,
                                        actionCount: output.shape.count == 2 ? output.shape[1].intValue : nil)
        if runner.knownActionCount == nil {
            // A flexible model leaves its output shape to the program: learn the width from one prediction.
            let rows = input.shape[0].intValue
            _ = try runner.actions(observations: [Float](repeating: 0, count: rows * runner.observationCount), rows: rows)
        }
        return runner
    }

    /// Actions for `rows` observations laid out row-major (`observations[r * observationCount + i]`).
    public func actions(observations: [Float], rows: Int) throws -> [Float] {
        guard rows >= 1, observations.count == rows * observationCount else {
            throw BipedError("Expected \(rows) × \(observationCount) observation values, got \(observations.count).")
        }
        let input = try MLMultiArray(shape: [NSNumber(value: rows), NSNumber(value: observationCount)], dataType: .float32)
        input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, strides in
            let rowStride = strides[0], colStride = strides[1]
            for r in 0..<rows {
                for i in 0..<observationCount { buffer[r * rowStride + i * colStride] = observations[r * observationCount + i] }
            }
        }
        let features = try MLDictionaryFeatureProvider(dictionary: [CoreMLPolicyExporter.inputName: MLFeatureValue(multiArray: input)])
        let result: MLFeatureProvider
        do { result = try model.prediction(from: features) } catch {
            throw BipedError("Core ML prediction failed: \(error.localizedDescription)")
        }
        guard let output = result.featureValue(for: CoreMLPolicyExporter.outputName)?.multiArrayValue,
              output.shape.count == 2, output.shape[0].intValue == rows,
              knownActionCount.map({ output.shape[1].intValue == $0 }) ?? true else {
            throw BipedError("Core ML returned no action of shape [\(rows), \(knownActionCount.map(String.init) ?? "?")].")
        }
        let actionCount = output.shape[1].intValue
        knownActionCount = actionCount
        var actions = [Float](repeating: 0, count: rows * actionCount)
        let strides = output.strides.map(\.intValue)
        switch output.dataType {
        case .float16:
            output.withUnsafeBufferPointer(ofType: Float16.self) { buffer in
                for r in 0..<rows { for a in 0..<actionCount { actions[r * actionCount + a] = Float(buffer[r * strides[0] + a * strides[1]]) } }
            }
        case .double:
            output.withUnsafeBufferPointer(ofType: Double.self) { buffer in
                for r in 0..<rows { for a in 0..<actionCount { actions[r * actionCount + a] = Float(buffer[r * strides[0] + a * strides[1]]) } }
            }
        default:
            output.withUnsafeBufferPointer(ofType: Float.self) { buffer in
                for r in 0..<rows { for a in 0..<actionCount { actions[r * actionCount + a] = buffer[r * strides[0] + a * strides[1]] } }
            }
        }
        return actions
    }
}
