import CryptoKit
import Foundation

extension NeuralBipedCommands {
    /// The evaluation written into an exported bundle, beside `validation.json`.
    public static let bundleEvaluationName = "evaluation.json"

    static let exportUsage = """
        usage: neural-biped export --policy <checkpoint | .nbpolicy | run folder> --character <name | file> --out <folder>
                                   [--float16] [--batch N,...] [--allow-failing] [--json] [--threads N] [--episodes N]
                                   [--prefix NAME] [--environment FILE]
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
                                                  "environment"],
                                        flags: ["float16", "allow-failing", "json"])
        try args.noPositionals()
        let policyURL = CommandHelpers.url(try args.required("policy", "checkpoint"))
        let folder = CommandHelpers.url(try args.required("out", "folder"))
        let loaded = try PolicyLoader.load(policyURL, prefix: args.value("prefix"))
        let character = try resolveCharacter(args.value("character"), manifest: loaded.manifest,
                                             environment: CommandHelpers.environment(args.value("environment"), policyURL: policyURL))
        let evaluator = try makeEvaluator(character, args: args, recording: nil)
        let episodes = evaluator.suite.scenarios.map(\.episodes).max() ?? 8
        let batch: CoreMLPolicyExporter.BatchDimension
        if let sizes = try args.integerList("batch") {
            batch = sizes.count == 1 ? .fixed(sizes[0]) : .enumerated(Array(Set(sizes)).sorted())
        } else {
            batch = .enumerated(Array(Set([1, episodes])).sorted())
        }
        let manifest = try manifest(for: loaded, character: character, precision: args.flag("float16") ? .float16 : .float32,
                                    batch: batch)
        let bundle = try PolicyBundle.write(loaded.policy, manifest: manifest, to: folder)
        let packageURL = folder.appendingPathComponent(PolicyBundle.coreMLName)
        let (validation, evaluation) = try runBlocking {
            let validation = try await bundle.validate(computeUnits: .cpuOnly)
            let evaluation = try await evaluator.runCoreML(packageURL: packageURL, batch: batch, computeUnits: .cpuOnly)
            return (validation, evaluation)
        }
        try CommandHelpers.writeJSON(evaluation.report, to: folder.appendingPathComponent(bundleEvaluationName))
        let passed = validation.passed && evaluation.passed
        var recorded = validation
        if !passed {
            recorded.passed = false
            try CommandHelpers.writeJSON(recorded, to: folder.appendingPathComponent(PolicyBundle.validationName))
        }
        let allowed = !passed && args.flag("allow-failing")
        let summary = ExportSummary(bundle: folder.path, validation: recorded, evaluation: evaluation, passed: passed,
                                    allowedFailing: allowed)
        if args.flag("json") {
            output.line(try CommandHelpers.json(summary))
        } else {
            let f = EvaluationFormat.number
            output.line("Wrote \(folder.path): Core ML (\(manifest.coreMLPrecision.rawValue)), ONNX, .nbpolicy.")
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
                output.line("Export refused: validation.json marks the bundle failed. Pass --allow-failing to keep it anyway.")
            }
        }
        return passed || allowed ? 0 : 1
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
        provenance["evaluationSuite"] = EvaluationSuite.locomotionName
        return PolicyManifest(observationCount: loaded.policy.observationCount, actionCount: loaded.policy.actionCount,
                              observationLayout: segments, actionNames: character.description.actuators.map(\.name),
                              characterName: character.name, characterHash: try characterHash(character.description),
                              provenance: provenance, coreMLPrecision: precision, coreMLBatch: batch)
    }

    /// SHA-256 of the character description's sorted-key JSON, hex.
    static func characterHash(_ description: CharacterDescription) throws -> String {
        let data = try FormatsJSON.compactEncoder().encode(description)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
