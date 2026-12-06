import CoreML
import Foundation
import Testing
@testable import NeuralBipedKit

extension FormatsTests {
    /// The Core ML export is checked behaviourally: Core ML must compile the hand-encoded package, and its predictions
    /// must match an independent scalar forward pass. Models load on the CPU only; one opt-in test uses the Neural Engine.
    @Suite struct CoreMLExportTests {
        struct Shape: Sendable, CustomTestStringConvertible {
            var observations: Int
            var hidden: [Int]
            var actions: Int
            var testDescription: String { "\(observations)-\(hidden.map(String.init).joined(separator: "-"))-\(actions)" }
        }

        static let shapes = [Shape(observations: 7, hidden: [16], actions: 3), Shape(observations: 41, hidden: [64, 48], actions: 13)]
        static let activations: [Activation] = [.tanh, .relu, .elu]

        /// Exports, loads on the CPU, and returns the largest error over 64 seeded observations, half of them far outside
        /// the normaliser's clip.
        private func parityError(_ shape: Shape, _ activation: Activation, _ precision: CoreMLPolicyExporter.Precision,
                                 batch: CoreMLPolicyExporter.BatchDimension, rowsPerCall: Int) async throws -> Float {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let policy = FormatsTestSupport.policy(observations: shape.observations, hidden: shape.hidden, actions: shape.actions,
                                                   activation: activation, seed: UInt64(shape.observations * 31 + shape.actions))
            let url = dir.appendingPathComponent("policy.mlpackage")
            try CoreMLPolicyExporter.write(policy, to: url, options: .init(precision: precision, batch: batch))
            let runner = try await CoreMLPolicyRunner.load(packageURL: url, computeUnits: .cpuOnly)
            #expect(runner.observationCount == shape.observations && runner.actionCount == shape.actions)

            let n = shape.observations
            let inRange = FormatsTestSupport.observations(rows: 32, count: n, seed: 11, spread: 1.5)
            let outOfRange = FormatsTestSupport.observations(rows: 32, count: n, seed: 12, spread: 60)
            let all = inRange + outOfRange
            // The out-of-range half must actually reach the clip, or the test would not exercise it.
            let norm = policy.observationNormalizer
            let clipped = outOfRange.indices.filter { i in
                abs((outOfRange[i] - norm.mean[i % n]) / (norm.variance[i % n] + 1e-8).squareRoot()) > norm.clip
            }
            #expect(clipped.count > outOfRange.count / 4)

            var worst: Float = 0
            for start in stride(from: 0, to: 64, by: rowsPerCall) {
                let rows = Array(all[(start * n)..<((start + rowsPerCall) * n)])
                let got = try runner.actions(observations: rows, rows: rowsPerCall)
                for r in 0..<rowsPerCall {
                    let want = FormatsTestSupport.referenceAction(policy, Array(rows[(r * n)..<((r + 1) * n)]))
                    let row = Array(got[(r * shape.actions)..<((r + 1) * shape.actions)])
                    worst = max(worst, FormatsTestSupport.maxAbsDifference(row, want))
                }
            }
            return worst
        }

        @Test(arguments: shapes, activations)
        func float32MatchesReference(shape: Shape, activation: Activation) async throws {
            let error = try await parityError(shape, activation, .float32, batch: .fixed(1), rowsPerCall: 1)
            print("Core ML float32 \(shape.testDescription) \(activation): max abs error \(error)")
            #expect(error < 1e-4)
        }

        @Test(arguments: shapes, activations)
        func float16MatchesReference(shape: Shape, activation: Activation) async throws {
            let error = try await parityError(shape, activation, .float16, batch: .fixed(1), rowsPerCall: 1)
            print("Core ML float16 \(shape.testDescription) \(activation): max abs error \(error)")
            #expect(error < 2e-2)
        }

        @Test func enumeratedBatchRunsSixtyFourRowsAtOnce() async throws {
            let error = try await parityError(Self.shapes[1], .elu, .float32, batch: .enumerated([1, 8, 64]), rowsPerCall: 64)
            #expect(error < 1e-4)
            let eight = try await parityError(Self.shapes[1], .tanh, .float16, batch: .enumerated([1, 8, 64]), rowsPerCall: 8)
            #expect(eight < 2e-2)
        }

        @Test func flexibleBatchRunsAnyRowCount() async throws {
            #expect(try await parityError(Self.shapes[0], .relu, .float32, batch: .flexible(maximum: nil), rowsPerCall: 64) < 1e-4)
            #expect(try await parityError(Self.shapes[0], .relu, .float32, batch: .flexible(maximum: 128), rowsPerCall: 16) < 1e-4)
        }

        @Test func fixedBatchLargerThanOne() async throws {
            #expect(try await parityError(Self.shapes[0], .tanh, .float32, batch: .fixed(32), rowsPerCall: 32) < 1e-4)
        }

        @Test func specificationIsDeterministicAndCarriesMetadata() async throws {
            let policy = FormatsTestSupport.policy(observations: 5, hidden: [8], actions: 2, activation: .tanh, seed: 3)
            let options = CoreMLPolicyExporter.Options(precision: .float16, batch: .enumerated([4, 1]), userDefined: ["character": "canonical"])
            let a = try CoreMLPolicyExporter.modelSpecification(for: policy, options: options)
            let b = try CoreMLPolicyExporter.modelSpecification(for: policy, options: options)
            #expect(a == b)

            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("policy.mlpackage")
            try CoreMLPolicyExporter.write(policy, to: url, options: options)
            try CoreMLPolicyExporter.write(policy, to: url, options: options)   // replaces in place
            let manifest = try Data(contentsOf: url.appendingPathComponent("Manifest.json"))
            #expect(try Data(contentsOf: url.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")) == a)
            #expect(String(decoding: manifest, as: UTF8.self).contains("com.apple.CoreML/model.mlmodel"))

            let runner = try await CoreMLPolicyRunner.load(packageURL: url, computeUnits: .cpuOnly)
            let metadata = runner.model.modelDescription.metadata
            let user = metadata[.creatorDefinedKey] as? [String: String]
            #expect(user?["character"] == "canonical")
            #expect(metadata[.versionString] as? String == NeuralBipedKit.version)
            // The enumerated sizes are exposed as the input's shape constraint.
            let constraint = runner.model.modelDescription.inputDescriptionsByName["observation"]?.multiArrayConstraint
            #expect(constraint?.shapeConstraint.type == .enumerated)
            #expect(constraint?.shapeConstraint.enumeratedShapes.map { $0.map(\.intValue) } == [[1, 5], [4, 5]])
        }

        @Test func rejectsInvalidBatchSizes() {
            let policy = FormatsTestSupport.policy(observations: 3, hidden: [4], actions: 2, activation: .tanh, seed: 4)
            #expect(throws: BipedError.self) { try CoreMLPolicyExporter.modelSpecification(for: policy, options: .init(batch: .fixed(0))) }
            #expect(throws: BipedError.self) { try CoreMLPolicyExporter.modelSpecification(for: policy, options: .init(batch: .enumerated([]))) }
            #expect(throws: BipedError.self) {
                try CoreMLPolicyExporter.modelSpecification(for: policy, options: .init(batch: .flexible(maximum: 0)))
            }
        }

        /// Loads the Float16 model with the Neural Engine allowed and runs one prediction. Opt-in (`NBS_ANE_TESTS=1`).
        @Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_ANE_TESTS"] == "1"))
        func neuralEngineLoadsAndPredicts() async throws {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let policy = FormatsTestSupport.policy(observations: 41, hidden: [64, 48], actions: 13, activation: .elu, seed: 5)
            let url = dir.appendingPathComponent("policy.mlpackage")
            try CoreMLPolicyExporter.write(policy, to: url, options: .init(precision: .float16))
            let runner = try await CoreMLPolicyRunner.load(packageURL: url, computeUnits: .cpuAndNeuralEngine)
            let x = FormatsTestSupport.observations(rows: 1, count: 41, seed: 6)
            let error = FormatsTestSupport.maxAbsDifference(try runner.actions(observations: x, rows: 1),
                                                             FormatsTestSupport.referenceAction(policy, x))
            print("Core ML float16 on cpuAndNeuralEngine: max abs error \(error)")
            #expect(error < 2e-2)
        }
    }
}
