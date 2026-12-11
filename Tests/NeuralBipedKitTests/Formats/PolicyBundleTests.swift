import Foundation
import Testing
@testable import NeuralBipedKit

extension FormatsTests {
    @Suite struct PolicyBundleTests {
        static func manifest(for policy: PolicySnapshot, precision: CoreMLPolicyExporter.Precision = .float32,
                             batch: CoreMLPolicyExporter.BatchDimension = .fixed(1)) -> PolicyManifest {
            PolicyManifest(observationCount: policy.observationCount, actionCount: policy.actionCount,
                           observationLayout: [.init(name: "joint_positions", start: 0, count: 6),
                                               .init(name: "root_velocity", start: 6, count: policy.observationCount - 6)],
                           actionNames: (0..<policy.actionCount).map { "joint_\($0)" }, characterName: "canonical_human_biped_v2",
                           characterHash: "sha256:abc123", provenance: ["run": "walk-001", "seed": "7"],
                           coreMLPrecision: precision, coreMLBatch: batch)
        }

        @Test func validationReportRetainsOldAndExtendedForms() throws {
            var report = PolicyValidationReport(precision: .float32, computeUnits: "cpuOnly", sampleCount: 8,
                                                seed: 7, coreMLMaxAbsoluteError: 1e-6, tolerance: 1e-4, exportsMatchPolicy: true)
            let old = try FormatsJSON.prettyEncoder().encode(report)
            #expect(!String(decoding: old, as: UTF8.self).contains("\"units\""))
            #expect(try FormatsJSON.decoder().decode(PolicyValidationReport.self, from: old) == report)
            report.units = [.init(computeUnits: "cpuOnly", maxAbsoluteError: 1e-6, tolerance: 1e-4, passed: true,
                                  medianMicroseconds: 20, p95Microseconds: 25)]
            #expect(try FormatsJSON.decoder().decode(PolicyValidationReport.self, from: FormatsJSON.prettyEncoder().encode(report)) == report)
        }

        @Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_ANE_TESTS"] == "1"))
        func allRequestedUnitsReportWarmLatencyAndParity() async throws {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let policy = FormatsTestSupport.policy(observations: 14, hidden: [16], actions: 5, activation: .elu, seed: 15)
            let bundle = try PolicyBundle.write(policy, manifest: Self.manifest(for: policy, precision: .float16), to: dir)
            let result = try await bundle.validationAcrossUnits()
            let units = try #require(result.units)
            #expect(units.map(\.computeUnits) == ["cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine"])
            #expect(units.allSatisfy { $0.passed && $0.p95Microseconds >= $0.medianMicroseconds })
            #expect(try FormatsJSON.decoder().decode(PolicyValidationReport.self, from: FormatsJSON.prettyEncoder().encode(result)) == result)
        }

        @Test(arguments: [(CoreMLPolicyExporter.Precision.float32, CoreMLPolicyExporter.BatchDimension.fixed(1)),
                          (.float16, .enumerated([1, 16])), (.float32, .fixed(5)), (.float32, .flexible(maximum: 24))])
        func writesReadsAndValidates(precision: CoreMLPolicyExporter.Precision, batch: CoreMLPolicyExporter.BatchDimension) async throws {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let policy = FormatsTestSupport.policy(observations: 14, hidden: [32, 16], actions: 5, activation: .elu, seed: 41)
            let manifest = Self.manifest(for: policy, precision: precision, batch: batch)
            let url = dir.appendingPathComponent("export")
            try PolicyBundle.write(policy, manifest: manifest, to: url)

            let names = try FileManager.default.contentsOfDirectory(atPath: url.path).sorted()
            #expect(names == ["policy.json", "policy.mlpackage", "policy.nbpolicy", "policy.onnx"])

            let bundle = try PolicyBundle.read(from: url)
            #expect(bundle.policy == policy)
            #expect(bundle.manifest == manifest)
            #expect(try bundle.validationReport() == nil)

            let report = try await bundle.validate(sampleCount: 37)
            print("Bundle validation \(precision) \(batch): max abs error \(report.coreMLMaxAbsoluteError)")
            #expect(report.passed)
            #expect(report.exportsMatchPolicy)
            #expect(report.sampleCount == 37 && report.computeUnits == "cpuOnly")
            #expect(report.tolerance == (precision == .float16 ? 2e-2 : 1e-4))
            #expect(try bundle.validationReport() == report)

            // Rewriting the bundle drops the stale validation report.
            try PolicyBundle.write(policy, manifest: manifest, to: url)
            #expect(try PolicyBundle.read(from: url).validationReport() == nil)
        }

        @Test func validationNoticesAnExportThatNoLongerMatches() async throws {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let policy = FormatsTestSupport.policy(observations: 10, hidden: [8], actions: 3, activation: .tanh, seed: 42)
            let url = dir.appendingPathComponent("export")
            try PolicyBundle.write(policy, manifest: Self.manifest(for: policy), to: url)
            // Swap in a Core ML model and an ONNX file from different weights.
            let other = FormatsTestSupport.policy(observations: 10, hidden: [8], actions: 3, activation: .tanh, seed: 43)
            try CoreMLPolicyExporter.write(other, to: url.appendingPathComponent(PolicyBundle.coreMLName))
            try ONNXPolicyExporter.write(other, to: url.appendingPathComponent(PolicyBundle.onnxName))
            let report = try await PolicyBundle.read(from: url).validate()
            #expect(!report.passed)
            #expect(!report.exportsMatchPolicy)
            #expect(report.coreMLMaxAbsoluteError > 1e-2)
        }

        @Test func rejectsInconsistentManifestsAndEditedFolders() throws {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let policy = FormatsTestSupport.policy(observations: 10, hidden: [8], actions: 3, activation: .relu, seed: 44)
            var bad = Self.manifest(for: policy)
            bad.actionNames.removeLast()
            #expect(throws: BipedError.self) { try PolicyBundle.write(policy, manifest: bad, to: dir.appendingPathComponent("a")) }
            bad = Self.manifest(for: policy)
            bad.observationLayout.append(.init(name: "overlap", start: 2, count: 2))
            #expect(throws: BipedError.self) { try PolicyBundle.write(policy, manifest: bad, to: dir.appendingPathComponent("b")) }
            bad = Self.manifest(for: policy)
            bad.observationLayout = [.init(name: "outside", start: 8, count: 5)]
            #expect(throws: BipedError.self) { try PolicyBundle.write(policy, manifest: bad, to: dir.appendingPathComponent("c")) }

            let url = dir.appendingPathComponent("d")
            try PolicyBundle.write(policy, manifest: Self.manifest(for: policy), to: url)
            var edited = Self.manifest(for: policy)
            edited.characterName = "someone_else"
            try FormatsJSON.write(edited, to: url.appendingPathComponent(PolicyBundle.manifestName))
            #expect(throws: BipedError.self) { try PolicyBundle.read(from: url) }
        }

        @Test func batchPlanCoversEveryRow() {
            #expect(PolicyBundle.batchPlan(.fixed(5), remaining: 3) == (3, 5))
            #expect(PolicyBundle.batchPlan(.enumerated([4, 16]), remaining: 20) == (16, 16))
            #expect(PolicyBundle.batchPlan(.enumerated([4, 16]), remaining: 2) == (2, 4))
            #expect(PolicyBundle.batchPlan(.flexible(maximum: nil), remaining: 9) == (9, 9))
        }
    }
}
