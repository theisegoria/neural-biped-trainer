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

/// Sparse, replayable parity probes from the real Core ML control loop.
/// Record the unnormalised input before simulation advances, including
/// terrain and clock channels, so another runtime can consume identical rows.
struct RouteVectors: Codable {
    let width, actionCount, syntheticRows: Int
    var values: [Float]
    var expected: [Float]
    var probes: [Probe] = []
    var maxRouteError = 0.0
    var rows: Int
    struct Probe: Codable {
        let scenario: String
        let seed: UInt64
        let step: Int
        let episode: Int?
    }
}

final class AuditedPolicy: EvaluationPolicy {
    let source: any EvaluationPolicy
    let reference: PolicySnapshot
    var observationCount: Int { reference.observationCount }
    var actionCount: Int { reference.actionCount }
    private var scenario: EvaluationScenario?
    private var step = 0
    private var episode = 0
    private var seed: UInt64 = 0
    private(set) var vectors: RouteVectors

    init(_ source: any EvaluationPolicy, reference: PolicySnapshot) throws {
        self.source = source
        self.reference = reference
        let n = reference.observationCount
        guard n == source.observationCount, reference.actionCount == source.actionCount else {
            throw BipedError("Exported policy dimensions do not match the archive.")
        }
        let observations = PolicyBundle.validationInputs(reference, count: 64, seed: 0x5EED)
        var expected = [Float]()
        for i in 0..<64 {
            expected += PolicyReference.action(reference, observation: Array(observations[(i*n)..<((i+1)*n)]))
        }
        vectors = RouteVectors(width: n, actionCount: reference.actionCount, syntheticRows: 64,
                               values: observations, expected: expected, rows: 64)
    }

    func begin(_ scenario: EvaluationScenario, seed: UInt64) {
        self.scenario = scenario
        self.seed = seed
        step = 0
        episode = 0
    }

    /// Probes must come from the assessed episode. Vector environments
    /// restart a fallen worker immediately while its peers are still alive.
    func selectEpisode(_ alive: [Bool]) {
        guard step.isMultiple(of: 30), !alive.isEmpty else { return }
        let next = (step / 30) % alive.count
        episode = alive[next] ? next : (alive.firstIndex(of: true) ?? 0)
    }

    func actions(observations: [Float], rows: Int, into actions: inout [Float]) throws {
        guard let scenario, rows > 0, observations.count == observationCount * rows,
              actions.count == actionCount * rows else { throw BipedError("Invalid evaluation batch.") }
        try source.actions(observations: observations, rows: rows, into: &actions)
        guard actions.allSatisfy(\.isFinite) else { throw BipedError("Invalid Core ML action.") }
        defer { step += 1 }
        guard step.isMultiple(of: 30) else { return }
        guard episode < rows else { throw BipedError("Invalid route probe index.") }
        let first = episode * observationCount
        let input = Array(observations[first..<(first + observationCount)])
        let expected = PolicyReference.action(reference, observation: input)
        guard expected.allSatisfy(\.isFinite) else { throw BipedError("Invalid native action.") }
        for (got, want) in zip(actions.dropFirst(episode * actionCount), expected) {
            vectors.maxRouteError = max(vectors.maxRouteError, Double(abs(got - want)))
        }
        vectors.values += input
        vectors.expected += expected
        vectors.probes.append(.init(scenario: scenario.name, seed: seed, step: step, episode: episode))
        vectors.rows += 1
    }
}
