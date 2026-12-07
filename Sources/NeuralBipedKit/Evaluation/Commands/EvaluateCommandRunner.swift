import Foundation

/// The `evaluate`, `export`, `benchmark` and `inspect` commands of `neural-biped`. They live in the kit so they can
/// be tested by calling them; the tool's command files only forward to them.
public enum NeuralBipedCommands {
    static let evaluateUsage = """
        usage: neural-biped evaluate --policy <checkpoint | bundle folder | .nbpolicy | run folder> --character <name | file>
                                     [--suite locomotion] [--stage NAME] [--record FILE] [--out REPORT.json] [--json]
                                     [--threads N] [--episodes N] [--prefix NAME] [--environment FILE]
        """

    /// `evaluate`: runs the suite on a policy, prints a table and writes the report. Exit status 0 when every
    /// scenario passed, 1 otherwise.
    public static func evaluate(_ arguments: [String], output: CommandOutput) throws -> Int32 {
        if arguments.contains("--help") { output.line(evaluateUsage); return 0 }
        let args = try CommandArguments(arguments, command: "evaluate",
                                        options: ["policy", "character", "suite", "stage", "record", "out", "threads",
                                                  "episodes", "prefix", "environment"],
                                        flags: ["json"])
        try args.noPositionals()
        let policyURL = CommandHelpers.url(try args.required("policy", "checkpoint, bundle or .nbpolicy"))
        let loaded = try PolicyLoader.load(policyURL, prefix: args.value("prefix"))
        let character = try resolveCharacter(args.value("character"), manifest: loaded.manifest,
                                             environment: CommandHelpers.environment(args.value("environment"), policyURL: policyURL))
        let evaluator = try makeEvaluator(character, args: args, recording: args.value("record").map(CommandHelpers.url))
        let run = try evaluator.run(loaded.policy, stage: args.value("stage"))
        if let out = args.value("out") { try CommandHelpers.writeJSON(run.report, to: CommandHelpers.url(out)) }
        if args.flag("json") {
            output.line(try CommandHelpers.json(run))
        } else {
            output.line("Evaluated \(loaded.url.lastPathComponent) (\(loaded.source.rawValue), prefix '\(loaded.prefix)') on \(character.name).")
            printRun(run, to: output)
            if let out = args.value("out") { output.line("Report written to \(CommandHelpers.url(out).path).") }
        }
        return run.passed ? 0 : 1
    }

    /// The character from `--character`, or from a bundle manifest naming a built-in character.
    static func resolveCharacter(_ name: String?, manifest: PolicyManifest?,
                                 environment: BipedEnvironmentConfiguration) throws -> EvaluationCharacter {
        if let name { return try CharacterRegistry.resolve(name, environment: environment) }
        if let named = manifest?.characterName, CharacterRegistry.builtIns[named] != nil {
            return try CharacterRegistry.resolve(named, environment: environment)
        }
        throw BipedError("Which character? Pass --character <name or file>.",
                         recovery: "Built-in characters: \(CharacterRegistry.builtInNames.joined(separator: ", ")).")
    }

    static func makeEvaluator(_ character: EvaluationCharacter, args: CommandArguments, recording: URL?) throws -> PolicyEvaluator {
        let suiteName = args.value("suite") ?? EvaluationSuite.locomotionName
        guard suiteName == EvaluationSuite.locomotionName else {
            throw BipedError("There is no built-in evaluation suite named '\(suiteName)'.",
                             recovery: "Use '\(EvaluationSuite.locomotionName)'.")
        }
        let episodes = try args.integer("episodes", range: 1...256) ?? 8
        let threads = try args.integer("threads", range: 1...256) ?? min(4, ProcessorInfo.performanceCoreCount)
        return try PolicyEvaluator(character: character, suite: .locomotion(for: character, episodes: episodes),
                                   options: .init(threadCount: threads, recordingURL: recording))
    }

    /// The readable table of an evaluation.
    static func printRun(_ run: EvaluationRun, to output: CommandOutput) {
        let f = EvaluationFormat.number
        func metric(_ result: EvaluationReport.ScenarioResult, _ m: EvaluationMetric) -> String {
            result.metrics[m.rawValue].map(f) ?? "-"
        }
        let stageByName = Dictionary(run.scenarios.map { ($0.name, $0.stage) }, uniquingKeysWith: { first, _ in first })
        var rows = [["scenario", "stage", "result", "survival", "mean s", "vel err", "yaw err", "power W", "score"]]
        for result in run.report.scenarios {
            rows.append([result.name, stageByName[result.name] ?? "", result.passed ? "pass" : "FAIL",
                         metric(result, .survivalFraction), metric(result, .meanSurvivalSeconds),
                         metric(result, .planarVelocityError), metric(result, .yawRateError), metric(result, .meanPower),
                         metric(result, .score)])
        }
        output.line("")
        for line in CommandHelpers.table(rows) { output.line(line) }
        output.line("")
        for result in run.report.scenarios where !result.passed {
            output.line("\(result.name): \(result.note ?? "")")
        }
        for gap in run.notEvaluated { output.line(gap) }
        if let recording = run.recording {
            output.line("Recording: \(recording.path) (\(recording.segments.count) scenarios).")
        }
        let passed = run.report.scenarios.filter(\.passed).count
        output.line("\(run.passed ? "PASSED" : "FAILED"): \(passed) of \(run.report.scenarios.count) scenarios"
                    + "\(run.stage.map { " of stage \($0)" } ?? ""), score \(f(run.score)), \(f(run.elapsedSeconds)) s.")
    }
}
