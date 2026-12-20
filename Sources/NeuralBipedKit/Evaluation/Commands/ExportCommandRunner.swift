import CryptoKit
import Foundation

extension NeuralBipedCommands {
    /// The evaluation written into an exported bundle, beside `validation.json`.
    public static let bundleEvaluationName = "evaluation.json"

    static let exportUsage = """
        usage: neural-biped export --policy <checkpoint | .nbpolicy | run folder> --character <name | file> --out <folder>
                                   [--float16] [--batch N,...] [--allow-failing] [--json] [--threads N] [--episodes N]
                                   [--prefix NAME] [--environment FILE] [--suite NAME] [--validate-units cpu | all]
          Or use --run FOLDER [--checkpoint best | latest | update-NNNNNN] --output FOLDER
          with --precision float16 | float32 and --batch 1 | flexible.
        """

    /// What `export` did.
    public struct ExportSummary: Codable, Sendable {
        public var bundle: String
        public var validation: PolicyValidationReport
        public var evaluation: EvaluationRun
        /// Parity and evaluation both passed.
        public var passed: Bool
        /// Written although it failed, because `--allow-failing` was given.
        public var allowedFailing: Bool
    }

    /// `export`: writes a `PolicyBundle`, validates the Core ML model against the reference forward pass, then runs
    /// the evaluation suite through the exported Core ML model (CPU only). If parity or evaluation fails, the bundle's
    /// `validation.json` is marked failed and the command exits 1, unless `--allow-failing` is given.
    public static func export(_ arguments: [String], output: CommandOutput) throws -> Int32 {
        if arguments.contains("--help") { output.line(exportUsage); return 0 }
        let args = try CommandArguments(arguments, command: "export",
                                        options: ["policy", "character", "out", "batch", "threads", "episodes", "prefix",
                                                  "environment", "run", "checkpoint", "output", "precision", "suite", "request-id", "checkpoint-sha256", "validate-units"],
                                        flags: ["float16", "allow-failing", "json"])
        try args.noPositionals()
        guard args.value("out") == nil || args.value("output") == nil else {
            throw BipedError("Use either --out or --output, not both.")
        }
        let units = args.value("validate-units") ?? "cpu"
        guard ["cpu", "all"].contains(units) else { throw BipedError("Use --validate-units cpu or all.") }
        let folder = CommandHelpers.url(try args.value("output") ?? args.required("out", "folder"))
        let requestLock: ExportRequestLock?
        if let request = args.value("request-id") {
            guard let run = args.value("run"), UUID(uuidString: request) != nil,
                  let lock = ExportRequestLock(folder: CommandHelpers.url(run)) else {
                throw BipedError("This export request is already in progress or its snapshot is unavailable.")
            }
            requestLock = lock
        } else { requestLock = nil }
        defer { withExtendedLifetime(requestLock) {} }
        let context = try CommandHelpers.policyContext(args)
        let loaded = context.loaded, character = context.character
        let evaluator = try makeEvaluator(character, args: args, recording: nil, defaultSuite: context.suite)
        let episodes = evaluator.suite.scenarios.map(\.episodes).max() ?? 8
        let batch: CoreMLPolicyExporter.BatchDimension
        if args.value("batch") == "flexible" {
            batch = .flexible(maximum: nil)
        } else if let sizes = try args.integerList("batch") {
            batch = sizes.count == 1 ? .fixed(sizes[0]) : .enumerated(Array(Set(sizes)).sorted())
        } else {
            batch = .enumerated(Array(Set([1, episodes])).sorted())
        }
        let precisionText = args.value("precision") ?? (args.flag("float16") ? "float16" : "float32")
        guard let precision = CoreMLPolicyExporter.Precision(rawValue: precisionText) else {
            throw BipedError("--precision must be float16 or float32.")
        }
        guard !args.flag("float16") || precision == .float16 else {
            throw BipedError("--float16 conflicts with --precision float32.")
        }
        var manifest = try manifest(for: loaded, character: character, precision: precision, batch: batch)
        manifest.provenance["evaluationSuite"] = evaluator.suite.name
        if let expected = args.value("checkpoint-sha256"), loaded.checkpointSHA256 != expected {
            throw BipedError("The requested checkpoint no longer matches the saved snapshot.")
        }
        manifest.provenance["exportRequestID"] = args.value("request-id")
        let publication = try ExportPublication(destination: folder)
        defer { try? FileManager.default.removeItem(at: publication.staging) }
        let bundle = try PolicyBundle.write(loaded.policy, manifest: manifest, to: publication.staging)
        let packageURL = publication.staging.appendingPathComponent(PolicyBundle.coreMLName)
        let (validation, evaluation) = try runBlocking {
            try await validateExport(bundle, allUnits: units == "all") {
                try await evaluator.runCoreML(packageURL: packageURL, batch: batch, computeUnits: .cpuOnly)
            }
        }
        let passed = validation.passed && evaluation.passed
        let published = try publication.publish(passed: passed, allowFailing: args.flag("allow-failing"),
            request: args.value("request-id").flatMap(UUID.init(uuidString:)) ?? UUID(), lockedFolder: requestLock == nil ? nil : context.run)
        var recorded = validation
        recorded.passed = passed
        let allowed = !passed && args.flag("allow-failing")
        let summary = ExportSummary(bundle: published.path, validation: recorded, evaluation: evaluation, passed: passed,
                                    allowedFailing: allowed)
        if args.flag("json") {
            output.line(try CommandHelpers.json(summary))
        } else {
            let f = EvaluationFormat.number
            output.line("Wrote \(published.path): Core ML (\(manifest.coreMLPrecision.rawValue)), ONNX, .nbpolicy.")
            output.line("Parity (Core ML, CPU only, \(validation.sampleCount) samples): max error "
                        + "\(f(validation.coreMLMaxAbsoluteError)), tolerance \(f(validation.tolerance)), exports match: "
                        + "\(validation.exportsMatchPolicy ? "yes" : "no") — \(validation.passed ? "passed" : "FAILED").")
            output.line("Evaluation through the exported Core ML model:")
            printRun(evaluation, to: output)
            if passed {
                output.line("Export passed.")
            } else if allowed {
                output.line("Export FAILED but was kept (--allow-failing); validation.json marks it failed.")
            } else {
                output.line("Export refused for deployment. The bundle contains the failed validation and evaluation reports.")
            }
        }
        return passed || allowed ? 0 : 1
    }

    static func clearExportVerdict(in folder: URL) throws {
        for name in [PolicyBundle.validationName, bundleEvaluationName] {
            let file = folder.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: file.path) { try FileManager.default.removeItem(at: file) }
        }
    }

    /// Publish the combined verdict last, in one atomic JSON write. A parity-only pass is never visible.
    static func validateExport(_ bundle: PolicyBundle, allUnits: Bool = false,
                               evaluation: @Sendable () async throws -> EvaluationRun) async throws
        -> (PolicyValidationReport, EvaluationRun) {
        try clearExportVerdict(in: bundle.url)
        let parity = try await allUnits ? bundle.validationAcrossUnits() : bundle.validationResult(computeUnits: .cpuOnly)
        let result = try await evaluation()
        try CommandHelpers.writeJSON(result.report, to: bundle.url.appendingPathComponent(bundleEvaluationName))
        var final = parity
        final.passed = parity.passed && result.passed
        try CommandHelpers.writeJSON(final, to: bundle.url.appendingPathComponent(PolicyBundle.validationName))
        return (parity, result)
    }

    /// The manifest for a policy exported for `character`.
    static func manifest(for loaded: LoadedPolicy, character: EvaluationCharacter, precision: CoreMLPolicyExporter.Precision,
                         batch: CoreMLPolicyExporter.BatchDimension) throws -> PolicyManifest {
        let probe = try BipedVectorEnvironment(model: character.makeModel(), roles: character.roles,
                                               configuration: character.environment, environmentCount: 1, threadCount: 1)
        guard probe.observationCount == loaded.policy.observationCount, probe.actionCount == loaded.policy.actionCount else {
            throw BipedError("The policy takes \(loaded.policy.observationCount) observations and gives \(loaded.policy.actionCount) "
                             + "actions; \(character.name) has \(probe.observationCount) and \(probe.actionCount).",
                             recovery: "Export with the character the policy was trained on.")
        }
        let segments = probe.layout.entries.map {
            PolicyManifest.ObservationSegment(name: $0.field.rawValue, start: $0.range.lowerBound, count: $0.range.count)
        }
        var provenance = loaded.manifest?.provenance ?? [:]
        provenance["source"] = loaded.url.lastPathComponent
        provenance["sourcePrefix"] = loaded.prefix
        if let update = loaded.checkpointUpdate { provenance["checkpointUpdate"] = String(update) }
        if let digest = loaded.checkpointSHA256 { provenance["checkpointSHA256"] = digest }
        provenance["evaluationSuite"] = EvaluationSuite.locomotionName
        var manifest = PolicyManifest(observationCount: loaded.policy.observationCount, actionCount: loaded.policy.actionCount,
                                      observationLayout: segments, actionNames: character.description.actuators.map(\.name),
                                      characterName: character.name, characterHash: try characterHash(character.description),
                                      provenance: provenance, coreMLPrecision: precision, coreMLBatch: batch)
        if character.environment.gaitClock != nil {
            let builtIn = CharacterRegistry.builtIns.first { (try? $0.make([:])) == character.description }
            // Keep trained noise levels for robustness scenarios. The evaluator switches them
            // off for nominal scenarios. Neither the imported stride nor an assist travels.
            var environment = character.environment
            environment.referenceStride = nil
            environment.referenceInitialisation = nil
            environment.assistStrength = 0
            manifest.clockEvaluation = .init(builtIn: builtIn?.name, simulation: character.simulation,
                                             environment: environment)
        }
        return manifest
    }

    /// SHA-256 of the character description's sorted-key JSON, hex.
    static func characterHash(_ description: CharacterDescription) throws -> String {
        let data = try FormatsJSON.compactEncoder().encode(description)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
