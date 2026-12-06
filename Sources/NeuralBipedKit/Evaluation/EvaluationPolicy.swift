import CoreML
import Foundation

/// Something that turns a batch of observations into deterministic actions: the CPU forward pass of a
/// `PolicySnapshot`, or an exported Core ML model. Evaluation drives either the same way, so an export is judged on
/// what it actually computes. Not thread-safe: one caller at a time.
public protocol EvaluationPolicy: AnyObject {
    var observationCount: Int { get }
    var actionCount: Int { get }
    /// Writes `rows × actionCount` actions in [-1, 1] for `rows` observations (environment-major).
    func actions(observations: [Float], rows: Int, into actions: inout [Float]) throws
}

/// Deterministic `tanh(mean)` actions on the CPU through `PolicyInference`.
public final class CPUEvaluationPolicy: EvaluationPolicy {
    private let inference: PolicyInference

    public init(_ policy: PolicySnapshot, capacity: Int) {
        inference = PolicyInference(snapshot: policy, capacity: max(1, capacity))
    }

    public var observationCount: Int { inference.observationCount }
    public var actionCount: Int { inference.actionCount }

    public func actions(observations: [Float], rows: Int, into actions: inout [Float]) throws {
        guard rows <= inference.capacity else {
            throw BipedError("CPU inference was built for \(inference.capacity) rows, asked for \(rows).")
        }
        inference.deterministicActions(observations: observations, count: rows, into: &actions)
    }
}

/// Actions from an exported Core ML policy. Rows are sent in the batch sizes the model accepts (padding with zero
/// rows where a fixed or enumerated batch needs it).
public final class CoreMLEvaluationPolicy: EvaluationPolicy {
    private let runner: CoreMLPolicyRunner
    private let batch: CoreMLPolicyExporter.BatchDimension
    public let actionCount: Int

    /// Compiles and loads `packageURL` on `computeUnits`.
    public static func load(packageURL: URL, batch: CoreMLPolicyExporter.BatchDimension,
                            computeUnits: MLComputeUnits) async throws -> CoreMLEvaluationPolicy {
        CoreMLEvaluationPolicy(runner: try await CoreMLPolicyRunner.load(packageURL: packageURL, computeUnits: computeUnits),
                               batch: batch)
    }

    init(runner: CoreMLPolicyRunner, batch: CoreMLPolicyExporter.BatchDimension) {
        self.runner = runner
        self.batch = batch
        actionCount = runner.actionCount
    }

    public var observationCount: Int { runner.observationCount }

    public func actions(observations: [Float], rows: Int, into actions: inout [Float]) throws {
        let n = observationCount
        var row = 0
        while row < rows {
            let (count, callRows) = PolicyBundle.batchPlan(batch, remaining: rows - row)
            var chunk = Array(observations[(row * n)..<((row + count) * n)])
            if callRows > count { chunk.append(contentsOf: repeatElement(0, count: (callRows - count) * n)) }
            let result = try runner.actions(observations: chunk, rows: callRows)
            guard result.count >= count * actionCount else {
                throw BipedError("The Core ML policy returned \(result.count) values for \(count) rows of \(actionCount) actions.")
            }
            for i in 0..<(count * actionCount) { actions[row * actionCount + i] = result[i] }
            row += count
        }
    }
}
