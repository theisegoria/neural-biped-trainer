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

        enum ExistingItem: CaseIterable, Sendable {
            case notes, onnxFolder, validationFolder, hardLinkedModel, symbolicModel, hardLinkedONNX, symbolicONNX
        }

        /// Compare the old tree in place, including the identity of hard links and the target of symlinks.
        private struct SavedItem: Equatable {
            let fileNumber: UInt64
            let bytes: Data?
            let link: String?
        }

        private static func snapshot(_ root: URL) throws -> [String: SavedItem] {
            let fm = FileManager.default
            var items = [String: SavedItem]()
            for name in try fm.subpathsOfDirectory(atPath: root.path) {
                let url = root.appendingPathComponent(name)
                let attributes = try fm.attributesOfItem(atPath: url.path)
                let number = try #require(attributes[.systemFileNumber] as? NSNumber)
                let type = try #require(attributes[.type] as? FileAttributeType)
                items[name] = SavedItem(fileNumber: number.uint64Value,
                                        bytes: type == .typeRegular ? try Data(contentsOf: url) : nil,
                                        link: type == .typeSymbolicLink ? try fm.destinationOfSymbolicLink(atPath: url.path) : nil)
            }
            return items
        }

        private static func sample(_ seed: UInt64) -> PolicySnapshot {
            FormatsTestSupport.policy(observations: 10, hidden: [8], actions: 3, activation: .relu, seed: seed)
        }

        /// Include a previous verdict so that checking too late, after invalidating it, also fails.
        private static func existingBundle(in root: URL, with item: ExistingItem) throws -> URL {
            let fm = FileManager.default
            let url = root.appendingPathComponent("Export", isDirectory: true)
            let old = sample(81)
            try PolicyBundle.write(old, manifest: manifest(for: old), to: url)
            let validation = url.appendingPathComponent(PolicyBundle.validationName)
            let report = PolicyValidationReport(precision: .float32, computeUnits: "cpuOnly", sampleCount: 8,
                                               seed: 81, coreMLMaxAbsoluteError: 0, tolerance: 1e-4, exportsMatchPolicy: true)
            try FormatsJSON.write(report, to: validation)
            let nested = url.appendingPathComponent(PolicyBundle.coreMLName).appendingPathComponent("Data/com.apple.CoreML")
            let onnx = url.appendingPathComponent(PolicyBundle.onnxName)
            let notes = Data("Keep the gait review".utf8)
            switch item {
            case .notes:
                try notes.write(to: nested.appendingPathComponent("notes.txt"))
            case .onnxFolder, .validationFolder:
                let folder = item == .onnxFolder ? onnx : validation
                try fm.removeItem(at: folder)
                try fm.createDirectory(at: folder, withIntermediateDirectories: false)
                try notes.write(to: folder.appendingPathComponent("notes.txt"))
            case .hardLinkedModel, .symbolicModel, .hardLinkedONNX, .symbolicONNX:
                let file = item == .hardLinkedModel || item == .symbolicModel
                    ? nested.appendingPathComponent("model.mlmodel") : onnx
                let outside = root.appendingPathComponent("Original")
                try fm.moveItem(at: file, to: outside)
                if item == .hardLinkedModel || item == .hardLinkedONNX {
                    try fm.linkItem(at: outside, to: file)
                } else {
                    try fm.createSymbolicLink(at: file, withDestinationURL: outside)
                }
            }
            return url
        }

        @Test(arguments: [false, true], ExistingItem.allCases)
        func unsafePolicyDestinationsStayIntact(publish: Bool, item: ExistingItem) throws {
            let root = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            let url = try Self.existingBundle(in: root, with: item)
            let before = try Self.snapshot(root)
            let next = Self.sample(82)
            if publish {
                let publication = try ExportPublication(destination: url)
                defer { try? FileManager.default.removeItem(at: publication.staging) }
                try PolicyBundle.write(next, manifest: Self.manifest(for: next), to: publication.staging)
                #expect(throws: BipedError.self) {
                    _ = try publication.publish(passed: true, allowFailing: false, request: UUID())
                }
            } else {
                #expect(throws: BipedError.self) { _ = try PolicyBundle.write(next, manifest: Self.manifest(for: next), to: url) }
            }
            #expect(try Self.snapshot(root) == before)
        }

        @Test(arguments: [ExistingItem.notes, .hardLinkedModel, .symbolicModel])
        func unsafeStandaloneCoreMLPackageStaysIntact(item: ExistingItem) throws {
            let root = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            let url = try Self.existingBundle(in: root, with: item)
            let before = try Self.snapshot(root)
            #expect(throws: BipedError.self) {
                try CoreMLPolicyExporter.write(Self.sample(82), to: url.appendingPathComponent(PolicyBundle.coreMLName))
            }
            #expect(try Self.snapshot(root) == before)
        }

        @Test func normalPolicyRewritesPreserveFinderMetadata() throws {
            let root = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            let url = root.appendingPathComponent("Export", isDirectory: true)
            let first = Self.sample(81), second = Self.sample(82)
            try PolicyBundle.write(first, manifest: Self.manifest(for: first), to: url)
            let finder = url.appendingPathComponent(".DS_Store")
            let original = Data("Finder metadata".utf8)
            try original.write(to: finder)

            let package = url.appendingPathComponent(PolicyBundle.coreMLName)
            try CoreMLPolicyExporter.write(second, to: package)
            let model = package.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
            #expect(try Data(contentsOf: model) == CoreMLPolicyExporter.modelSpecification(for: second))
            #expect(try Data(contentsOf: finder) == original)
            try PolicyBundle.write(second, manifest: Self.manifest(for: second), to: url)
            #expect(try PolicyBundle.read(from: url).policy == second)
            #expect(try Data(contentsOf: finder) == original)

            let publication = try ExportPublication(destination: url)
            defer { try? FileManager.default.removeItem(at: publication.staging) }
            try PolicyBundle.write(first, manifest: Self.manifest(for: first), to: publication.staging)
            _ = try publication.publish(passed: true, allowFailing: false, request: UUID())
            #expect(try PolicyBundle.read(from: url).policy == first)
            #expect(try Data(contentsOf: finder) == original)
        }

        @Test func batchPlanCoversEveryRow() {
            #expect(PolicyBundle.batchPlan(.fixed(5), remaining: 3) == (3, 5))
            #expect(PolicyBundle.batchPlan(.enumerated([4, 16]), remaining: 20) == (16, 16))
            #expect(PolicyBundle.batchPlan(.enumerated([4, 16]), remaining: 2) == (2, 4))
            #expect(PolicyBundle.batchPlan(.flexible(maximum: nil), remaining: 9) == (9, 9))
        }
    }
}
