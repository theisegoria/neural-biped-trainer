import CoreML
import Darwin
import Foundation

/// `policy.json`: what a consumer of an exported policy needs to feed it and read it, and where it came from.
public struct PolicyManifest: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-policy/1"

    /// A named slice of the observation vector, `[start, start + count)`.
    public struct ObservationSegment: Codable, Sendable, Equatable {
        public var name: String
        public var start: Int
        public var count: Int

        public init(name: String, start: Int, count: Int) {
            self.name = name
            self.start = start
            self.count = count
        }
    }

    /// A policy needs its phase timing, control rate and action mapping even after
    /// it leaves the run directory. The character name on a mesh can differ from its registry key.
    public struct ClockEvaluation: Codable, Sendable, Equatable {
        public let builtIn: String?
        public let simulation: SimulationOptions
        public let environment: BipedEnvironmentConfiguration
    }

    public var schema: String = PolicyManifest.currentSchema
    public var kitVersion: String
    public var observationCount: Int
    public var actionCount: Int
    public var observationLayout: [ObservationSegment]
    /// Older readers expect clocked exports under this key.
    public internal(set) var clockEvaluation: ClockEvaluation?
    public internal(set) var evaluation: ClockEvaluation?
    public var playbackSettings: ClockEvaluation? { clockEvaluation ?? evaluation }
    /// One name per action dimension (the joint or actuator it drives).
    public var actionNames: [String]
    public var characterName: String
    public var characterHash: String
    /// Free-form training provenance: run identifier, seed, steps, evaluation score...
    public var provenance: [String: String]
    /// How `policy.mlpackage` was written.
    public var coreMLPrecision: CoreMLPolicyExporter.Precision
    public var coreMLBatch: CoreMLPolicyExporter.BatchDimension
    /// The graph every export implements.
    public var graph: String = "action = tanh(actor(clip((observation - mean) / sqrt(variance + 1e-8), -clip, clip)))"

    public init(kitVersion: String = NeuralBipedKit.version, observationCount: Int, actionCount: Int,
                observationLayout: [ObservationSegment], actionNames: [String], characterName: String,
                characterHash: String, provenance: [String: String], coreMLPrecision: CoreMLPolicyExporter.Precision,
                coreMLBatch: CoreMLPolicyExporter.BatchDimension) {
        self.kitVersion = kitVersion
        self.observationCount = observationCount
        self.actionCount = actionCount
        self.observationLayout = observationLayout
        self.actionNames = actionNames
        self.characterName = characterName
        self.characterHash = characterHash
        self.provenance = provenance
        self.coreMLPrecision = coreMLPrecision
        self.coreMLBatch = coreMLBatch
    }

    private enum CodingKeys: String, CodingKey {
        case schema, kitVersion, observationCount, actionCount, observationLayout, actionNames, characterName,
             characterHash, provenance, coreMLPrecision, coreMLBatch, graph, clockEvaluation, evaluation
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schema = try c.decode(String.self, forKey: .schema)
        guard schema == Self.currentSchema else {
            throw DecodingError.dataCorruptedError(forKey: .schema, in: c, debugDescription: "schema \"\(schema)\" is not \"\(Self.currentSchema)\"")
        }
        kitVersion = try c.decode(String.self, forKey: .kitVersion)
        observationCount = try c.decode(Int.self, forKey: .observationCount)
        actionCount = try c.decode(Int.self, forKey: .actionCount)
        observationLayout = try c.decode([ObservationSegment].self, forKey: .observationLayout)
        evaluation = try c.decodeIfPresent(ClockEvaluation.self, forKey: .evaluation)
        clockEvaluation = try c.decodeIfPresent(ClockEvaluation.self, forKey: .clockEvaluation)
        actionNames = try c.decode([String].self, forKey: .actionNames)
        characterName = try c.decode(String.self, forKey: .characterName)
        characterHash = try c.decode(String.self, forKey: .characterHash)
        provenance = try c.decode([String: String].self, forKey: .provenance)
        coreMLPrecision = try c.decode(CoreMLPolicyExporter.Precision.self, forKey: .coreMLPrecision)
        coreMLBatch = try c.decode(CoreMLPolicyExporter.BatchDimension.self, forKey: .coreMLBatch)
        graph = try c.decode(String.self, forKey: .graph)
    }

    /// Checks the manifest against a policy: counts agree, segments lie inside the observation and do not overlap,
    /// and there is one name per action.
    public func check(against policy: PolicySnapshot) throws {
        guard observationCount == policy.observationCount, actionCount == policy.actionCount else {
            throw BipedError("The manifest says \(observationCount) observations and \(actionCount) actions; the policy has "
                             + "\(policy.observationCount) and \(policy.actionCount).")
        }
        guard actionNames.count == actionCount else {
            throw BipedError("The manifest names \(actionNames.count) actions; the policy has \(actionCount).")
        }
        var covered = [Bool](repeating: false, count: observationCount)
        for s in observationLayout {
            guard s.count > 0, s.start >= 0, s.count <= observationCount - s.start else {
                throw BipedError("Observation segment \"\(s.name)\" at \(s.start) with \(s.count) entries lies outside the "
                                 + "\(observationCount)-value observation.")
            }
            for i in s.start..<(s.start + s.count) {
                guard !covered[i] else { throw BipedError("Observation segment \"\(s.name)\" overlaps another at index \(i).") }
                covered[i] = true
            }
        }
        if let settings = playbackSettings {
            try settings.environment.validate()
            let grid = observationLayout.filter { $0.name == ObservationLayout.Field.terrainHeights.rawValue }
            if settings.environment.terrainSensing != nil {
                guard grid.count == 1, grid[0].count == BipedEnvironmentConfiguration.TerrainSensing.count,
                      grid[0].start + grid[0].count == observationCount else {
                    throw BipedError("The terrain sensor and observation layout disagree.")
                }
            } else if !grid.isEmpty { throw BipedError("The policy has no terrain sensor settings.") }
            guard (clockEvaluation == nil) != (evaluation == nil),
                  (clockEvaluation != nil) == (settings.environment.gaitClock != nil),
                  settings.environment.assistStrength == 0, settings.environment.referenceStride == nil,
                  settings.environment.referenceInitialisation == nil, Set(actionNames).count == actionNames.count,
                  !actionNames.contains(""), !covered.contains(false) else {
                throw BipedError("Invalid standalone policy metadata, layout or training assistance.")
            }
        }
        if let clockEvaluation {
            let environment = clockEvaluation.environment
            let contacts = observationLayout.filter { $0.name == ObservationLayout.Field.footContacts.rawValue }
            let phases = observationLayout.filter { $0.name == ObservationLayout.Field.gaitClock.rawValue }
            guard environment.gaitClock != nil, environment.assistStrength == 0, environment.referenceStride == nil,
                  environment.referenceInitialisation == nil,
                  contacts.count == 1, phases.count == 1, phases[0].count == 2 * contacts[0].count,
                  phases[0].start == contacts[0].start + contacts[0].count,
                  phases[0].start + phases[0].count == observationCount - (environment.terrainSensing == nil ? 0 : BipedEnvironmentConfiguration.TerrainSensing.count) else {
                throw BipedError("The gait clock settings and policy observation layout disagree.")
            }
        }
    }
}

/// `validation.json`: how closely the Core ML export reproduces the reference forward pass.
public struct PolicyValidationReport: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-policy-validation/1"

    public var schema: String = PolicyValidationReport.currentSchema
    public var precision: CoreMLPolicyExporter.Precision
    /// "cpuOnly", "cpuAndNeuralEngine", "cpuAndGPU" or "all".
    public struct UnitResult: Codable, Sendable, Equatable {
        /// Requested Core ML policy. Core ML may schedule individual operations on the CPU.
        public var computeUnits: String
        public var maxAbsoluteError: Double
        public var tolerance: Double
        public var passed: Bool
        public var medianMicroseconds: Double
        public var p95Microseconds: Double
    }
    public var units: [UnitResult]?
    public var computeUnits: String
    public var sampleCount: Int
    public var seed: UInt64
    public var coreMLMaxAbsoluteError: Double
    public var routeSampleCount: Int?
    public var maxRouteError: Double?
    public var tolerance: Double
    /// `policy.onnx` and `policy.nbpolicy` hold exactly the policy the manifest describes.
    public var exportsMatchPolicy: Bool
    public var passed: Bool

    public init(precision: CoreMLPolicyExporter.Precision, computeUnits: String, sampleCount: Int, seed: UInt64,
                coreMLMaxAbsoluteError: Double, tolerance: Double, exportsMatchPolicy: Bool) {
        self.precision = precision
        self.computeUnits = computeUnits
        self.sampleCount = sampleCount
        self.seed = seed
        self.coreMLMaxAbsoluteError = coreMLMaxAbsoluteError
        self.tolerance = tolerance
        self.exportsMatchPolicy = exportsMatchPolicy
        passed = exportsMatchPolicy && coreMLMaxAbsoluteError.isFinite && coreMLMaxAbsoluteError <= tolerance
    }

    private enum CodingKeys: String, CodingKey {
        case schema, precision, computeUnits, sampleCount, seed, coreMLMaxAbsoluteError, tolerance, exportsMatchPolicy, passed, units, routeSampleCount, maxRouteError
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schema = try c.decode(String.self, forKey: .schema)
        guard schema == Self.currentSchema else {
            throw DecodingError.dataCorruptedError(forKey: .schema, in: c, debugDescription: "schema \"\(schema)\" is not \"\(Self.currentSchema)\"")
        }
        precision = try c.decode(CoreMLPolicyExporter.Precision.self, forKey: .precision)
        computeUnits = try c.decode(String.self, forKey: .computeUnits)
        sampleCount = try c.decode(Int.self, forKey: .sampleCount)
        seed = try c.decode(UInt64.self, forKey: .seed)
        coreMLMaxAbsoluteError = try c.decode(Double.self, forKey: .coreMLMaxAbsoluteError)
        tolerance = try c.decode(Double.self, forKey: .tolerance)
        exportsMatchPolicy = try c.decode(Bool.self, forKey: .exportsMatchPolicy)
        passed = try c.decode(Bool.self, forKey: .passed)
        units = try c.decodeIfPresent([UnitResult].self, forKey: .units)
        routeSampleCount = try c.decodeIfPresent(Int.self, forKey: .routeSampleCount)
        maxRouteError = try c.decodeIfPresent(Double.self, forKey: .maxRouteError)
    }
}

/// The export folder for a trained policy:
///
/// - `policy.mlpackage`: Core ML ML Program (`CoreMLPolicyExporter`)
/// - `policy.onnx`: ONNX opset 17 (`ONNXPolicyExporter`)
/// - `policy.nbpolicy`: the `TensorArchive` form, with the manifest as its header; the bundle's source of truth
/// - `policy.json`: the `PolicyManifest`
/// - `validation.json`: the `PolicyValidationReport`, written by `validate`
public struct PolicyBundle: Sendable {
    public static let coreMLName = "policy.mlpackage"
    public static let onnxName = "policy.onnx"
    public static let archiveName = "policy.nbpolicy"
    public static let manifestName = "policy.json"
    public static let validationName = "validation.json"
    public static let routeVectorsName = "route-vectors.json"
    static let archivePrefix = "policy"

    public let url: URL
    public let manifest: PolicyManifest
    public let policy: PolicySnapshot

    /// Writes every file but `validation.json` into the folder at `url` (created if needed), replacing earlier ones.
    @discardableResult
    public static func write(_ policy: PolicySnapshot, manifest: PolicyManifest, to url: URL) throws -> PolicyBundle {
        try manifest.check(against: policy)
        do { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true) } catch {
            throw BipedError("Could not create the export folder \(url.lastPathComponent).", recovery: "Check that the location is writable.")
        }
        try PolicyExportContents.checkBundle(at: url, replacingFolder: false)
        let oldValidation = url.appendingPathComponent(validationName)
        if FileManager.default.fileExists(atPath: oldValidation.path) {
            try FileManager.default.removeItem(at: oldValidation)
        }
        // Core ML first: its options are the ones that can still be rejected.
        try CoreMLPolicyExporter.write(policy, to: url.appendingPathComponent(coreMLName),
                                       options: .init(precision: manifest.coreMLPrecision, batch: manifest.coreMLBatch,
                                                      userDefined: exportMetadata(manifest)))
        try ONNXPolicyExporter.write(policy, to: url.appendingPathComponent(onnxName), metadata: exportMetadata(manifest))
        var archive = try TensorArchive(header: manifest)
        try archive.store(policy, prefix: archivePrefix)
        try archive.write(to: url.appendingPathComponent(archiveName))
        try FormatsJSON.write(manifest, to: url.appendingPathComponent(manifestName))
        return PolicyBundle(url: url, manifest: manifest, policy: policy)
    }

    /// Metadata both model files carry, so a model found on its own can be traced to its character and run.
    static func exportMetadata(_ manifest: PolicyManifest) -> [String: String] {
        var m = manifest.provenance.reduce(into: [String: String]()) { $0["provenance.\($1.key)"] = $1.value }
        m["schema"] = manifest.schema
        m["kitVersion"] = manifest.kitVersion
        m["characterName"] = manifest.characterName
        m["characterHash"] = manifest.characterHash
        return m
    }

    /// Reads a bundle: the manifest and the policy from `policy.nbpolicy`, which must agree with `policy.json`.
    public static func read(from url: URL) throws -> PolicyBundle {
        let manifest = try FormatsJSON.read(PolicyManifest.self, from: url.appendingPathComponent(manifestName))
        let archive = try TensorArchive(contentsOf: url.appendingPathComponent(archiveName))
        guard try archive.header(as: PolicyManifest.self) == manifest else {
            throw BipedError("policy.json does not match the manifest inside policy.nbpolicy.",
                             recovery: "Export the policy again; the folder has been edited by hand.")
        }
        let policy = try archive.loadPolicy(prefix: archivePrefix)
        try manifest.check(against: policy)
        return PolicyBundle(url: url, manifest: manifest, policy: policy)
    }

    /// The latest validation report, if `validate` has run.
    public func validationReport() throws -> PolicyValidationReport? {
        let reportURL = url.appendingPathComponent(PolicyBundle.validationName)
        guard FileManager.default.fileExists(atPath: reportURL.path) else { return nil }
        return try FormatsJSON.read(PolicyValidationReport.self, from: reportURL)
    }

    /// Reloads `policy.mlpackage` through Core ML on `computeUnits`, runs `sampleCount` seeded observations through it
    /// and through the reference forward pass, checks that `policy.onnx` and `policy.nbpolicy` hold this policy, and
    /// writes the result to `validation.json`. A quarter of the observations lie far outside the normaliser's range,
    /// so the clip is exercised. `tolerance` defaults to 1e-4 for Float32 and 2e-2 for Float16.
    @discardableResult
    public func validate(sampleCount: Int = 64, seed: UInt64 = 0x5EED, computeUnits: MLComputeUnits = .cpuOnly,
                         tolerance: Double? = nil) async throws -> PolicyValidationReport {
        let report = try await validationResult(sampleCount: sampleCount, seed: seed, computeUnits: computeUnits,
                                                tolerance: tolerance)
        try FormatsJSON.write(report, to: url.appendingPathComponent(PolicyBundle.validationName))
        return report
    }

    /// Parity only, without publishing a verdict. Export waits for its motion evaluation before publishing.
    func validationAcrossUnits() async throws -> PolicyValidationReport {
        var result = try await validationResult(computeUnits: .cpuOnly, measureLatency: true)
        for unit: MLComputeUnits in [.cpuAndGPU, .cpuAndNeuralEngine] {
            let measured = try await validationResult(computeUnits: unit, measureLatency: true)
            result.units?.append(contentsOf: measured.units ?? [])
            result.passed = result.passed && measured.passed
        }
        return result
    }

    static func validationInputs(_ policy: PolicySnapshot, count sampleCount: Int, seed: UInt64) -> [Float] {
        let n = policy.observationCount
        let norm = policy.observationNormalizer
        var g = SeededGenerator(seed: seed)
        var observations: [Float] = []
        observations.reserveCapacity(sampleCount * n)
        for row in 0..<sampleCount {
            let spread: Float = row % 4 == 3 ? 4 * norm.clip : 2
            for i in 0..<n { observations.append(norm.mean[i] + norm.variance[i].squareRoot() * spread * g.nextGaussian()) }
        }

        return observations
    }

    func validationResult(sampleCount: Int = 64, seed: UInt64 = 0x5EED, computeUnits: MLComputeUnits = .cpuOnly,
                          tolerance: Double? = nil, measureLatency: Bool = false) async throws -> PolicyValidationReport {
        guard sampleCount > 0 else { throw BipedError("Validation needs at least one observation.") }
        let n = policy.observationCount
        let observations = Self.validationInputs(policy, count: sampleCount, seed: seed)
        let runner = try await CoreMLPolicyRunner.load(packageURL: url.appendingPathComponent(PolicyBundle.coreMLName),
                                                       computeUnits: computeUnits)
        guard runner.observationCount == n, runner.actionCount == policy.actionCount else {
            throw BipedError("policy.mlpackage has \(runner.observationCount) inputs and \(runner.actionCount) outputs; the policy has "
                             + "\(n) and \(policy.actionCount).", recovery: "Export the policy again.")
        }
        var worst: Double = 0
        var row = 0
        while row < sampleCount {
            // Rows this call checks, and rows it sends (padded with zeros up to a batch size the model accepts).
            let (rows, callRows) = Self.batchPlan(manifest.coreMLBatch, remaining: sampleCount - row)
            var chunk = Array(observations[(row * n)..<((row + rows) * n)])
            chunk.append(contentsOf: repeatElement(0, count: (callRows - rows) * n))
            let got = try runner.actions(observations: chunk, rows: callRows)
            for r in 0..<rows {
                let want = PolicyReference.action(policy, observation: Array(chunk[(r * n)..<((r + 1) * n)]))
                for a in 0..<policy.actionCount {
                    let e = Double(abs(got[r * policy.actionCount + a] - want[a]))
                    worst = e.isNaN ? .infinity : max(worst, e)
                }
            }
            row += rows
        }

        let onnx = try? Data(contentsOf: url.appendingPathComponent(PolicyBundle.onnxName))
        let onnxMatches = onnx == ONNXPolicyExporter.modelData(for: policy, metadata: PolicyBundle.exportMetadata(manifest))
        let archived = try? TensorArchive(contentsOf: url.appendingPathComponent(PolicyBundle.archiveName))
            .loadPolicy(prefix: PolicyBundle.archivePrefix)

        var report = PolicyValidationReport(
            precision: manifest.coreMLPrecision, computeUnits: Self.name(computeUnits), sampleCount: sampleCount, seed: seed,
            coreMLMaxAbsoluteError: worst, tolerance: tolerance ?? (manifest.coreMLPrecision == .float16 ? 2e-2 : 1e-4),
            exportsMatchPolicy: onnxMatches && archived == policy)
        if measureLatency {
            let count = Self.batchPlan(manifest.coreMLBatch, remaining: 1).callRows
            var input = Array(observations.prefix(n))
            input.append(contentsOf: repeatElement(0, count: (count - 1) * n))
            var times: [Double] = []
            for i in 0..<35 {
                let begin = DispatchTime.now().uptimeNanoseconds
                _ = try runner.actions(observations: input, rows: count)
                if i >= 3 { times.append(Double(DispatchTime.now().uptimeNanoseconds - begin) / 1_000) }
            }
            times.sort()
            report.units = [.init(computeUnits: Self.name(runner.model.configuration.computeUnits),
                                  maxAbsoluteError: worst, tolerance: report.tolerance, passed: report.passed,
                                  medianMicroseconds: (times[15] + times[16]) / 2, p95Microseconds: times[30])]
        }
        return report
    }

    /// For `remaining` rows still to check: how many one prediction checks, and how many rows it must send (the
    /// model's batch sizes are fixed or enumerated; the difference is zero padding).
    static func batchPlan(_ batch: CoreMLPolicyExporter.BatchDimension, remaining: Int) -> (rows: Int, callRows: Int) {
        switch batch {
        case .fixed(let n):
            return (min(n, remaining), n)
        case .enumerated(let sizes):
            if let fit = sizes.filter({ $0 >= 1 && $0 <= remaining }).max() { return (fit, fit) }
            let smallest = sizes.filter { $0 >= 1 }.min() ?? 1
            return (remaining, smallest)
        case .flexible(let maximum):
            let rows = min(maximum ?? remaining, remaining)
            return (rows, rows)
        }
    }

    static func name(_ units: MLComputeUnits) -> String {
        switch units {
        case .cpuOnly: "cpuOnly"
        case .cpuAndGPU: "cpuAndGPU"
        case .cpuAndNeuralEngine: "cpuAndNeuralEngine"
        case .all: "all"
        @unknown default: "unknown"
        }
    }
}

/// Both writers can remove a whole tree. Check every entry that will be
/// replaced, even when the enclosing folder has a familiar export name.
enum PolicyExportContents {
    private static var unexpected: BipedError {
        BipedError("The export contains other files, folders or links.",
                   recovery: "Choose a new destination to keep the existing files.")
    }

    private static func require(_ url: URL, directory: Bool) throws {
        var info = stat()
        guard lstat(url.path, &info) == 0,
              info.st_mode & S_IFMT == (directory ? S_IFDIR : S_IFREG),
              directory || info.st_nlink == 1 else { throw unexpected }
    }

    private static func entries(_ url: URL) throws -> Set<String> {
        try require(url, directory: true)
        return Set(try FileManager.default.contentsOfDirectory(atPath: url.path))
    }

    /// CoreMLPolicyExporter writes an inline model with no external weights.
    /// A package from another exporter may have a different layout.
    static func checkPackage(at package: URL) throws {
        let names = try entries(package)
        if names.isEmpty { return }
        let data = package.appendingPathComponent("Data")
        let model = data.appendingPathComponent("com.apple.CoreML")
        guard names == ["Manifest.json", "Data"],
              try entries(data) == ["com.apple.CoreML"],
              try entries(model) == ["model.mlmodel"] else { throw unexpected }
        try require(package.appendingPathComponent("Manifest.json"), directory: false)
        try require(model.appendingPathComponent("model.mlmodel"), directory: false)
    }

    /// Direct library writes leave sibling files in place. A queued export
    /// swaps the entire folder, so it can keep only known files and Finder metadata.
    @discardableResult
    static func checkBundle(at folder: URL, replacingFolder: Bool) throws -> Set<String> {
        let names = try entries(folder)
        var files: Set<String> = [PolicyBundle.manifestName, PolicyBundle.archiveName,
                                  PolicyBundle.onnxName, PolicyBundle.validationName]
        if replacingFolder {
            files.formUnion([PolicyBundle.routeVectorsName, NeuralBipedCommands.bundleEvaluationName, ".DS_Store"])
            guard names.subtracting([PolicyBundle.coreMLName]).isSubset(of: files) else { throw unexpected }
        }
        // Check the actual paths the writer opens, including case variants
        // on case-insensitive volumes and dangling links.
        for name in files.union([PolicyBundle.coreMLName]) {
            let item = folder.appendingPathComponent(name)
            var info = stat()
            guard lstat(item.path, &info) == 0 else {
                if errno == ENOENT && !names.contains(name) { continue }
                throw unexpected
            }
            guard names.contains(name) else { throw unexpected }
            if name == PolicyBundle.coreMLName { try checkPackage(at: item) }
            else { try require(item, directory: false) }
        }
        return names
    }
}
