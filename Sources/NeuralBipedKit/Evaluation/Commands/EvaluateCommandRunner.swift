import Foundation

/// The `evaluate`, `export`, `benchmark` and `inspect` commands of `neural-biped`. They live in the kit so they can
/// be tested by calling them; the tool's command files only forward to them.
public enum NeuralBipedCommands {
    static let evaluateUsage = """
        usage: neural-biped evaluate --policy <checkpoint | bundle folder | .nbpolicy | run folder> --character <name | file>
                                     [--suite locomotion | natural-locomotion | signed-turns] [--stage NAME] [--record FILE] [--out REPORT.json] [--json]
                                     [--threads N] [--episodes N] [--prefix NAME] [--environment FILE]
          Or use --run FOLDER [--checkpoint best | latest] to load the trained character, physics and suite.
        """

    /// `evaluate`: runs the suite on a policy, prints a table and writes the report. Exit status 0 when every
    /// scenario passed, 1 otherwise.
    public static func evaluate(_ arguments: [String], output: CommandOutput) throws -> Int32 {
        if arguments.contains("--help") { output.line(evaluateUsage); return 0 }
        let args = try CommandArguments(arguments, command: "evaluate",
                                        options: ["policy", "character", "suite", "stage", "record", "out", "threads",
                                                  "episodes", "prefix", "environment", "run", "checkpoint"],
                                        flags: ["json"])
        try args.noPositionals()
        let context = try CommandHelpers.policyContext(args)
        let loaded = context.loaded, character = context.character
        let recordingURL = args.value("record").map(CommandHelpers.url)
            ?? (args.value("run") != nil ? context.run.map { RunLayout.url(RunLayout.recording, in: $0) } : nil)
        let evaluator = try makeEvaluator(character, args: args, recording: recordingURL,
                                          defaultSuite: context.suite)
        let run = try evaluator.run(loaded.policy, stage: args.value("stage"))
        if let recording = run.recording, let recordingURL {
            try CommandHelpers.writeJSON(recording, to: recordingURL.appendingPathExtension("index.json"))
        }
        var reportURL = args.value("out").map(CommandHelpers.url)
        if reportURL == nil, let folder = context.run {
            let stamp = String(format: "%.6f", Date().timeIntervalSince1970)
            reportURL = RunLayout.url(RunLayout.evaluations, in: folder)
                .appendingPathComponent("manual-\(stamp)-\(UUID().uuidString).json")
        }
        if let reportURL { try CommandHelpers.writeJSON(run.report, to: reportURL) }
        if let folder = context.run {
            try CommandHelpers.writeJSON(run.report, to: RunLayout.url(RunLayout.evaluations, in: folder)
                .appendingPathComponent("latest.json"))
        }
        if args.flag("json") {
            output.line(try CommandHelpers.json(run))
        } else {
            output.line("Evaluated \(loaded.url.lastPathComponent) (\(loaded.source.rawValue), prefix '\(loaded.prefix)') on \(character.name).")
            printRun(run, to: output)
            if let reportURL { output.line("Report written to \(reportURL.path).") }
        }
        return run.passed ? 0 : 1
    }

    /// The character from `--character`, or from a bundle manifest naming a built-in character.
    static func resolveCharacter(_ name: String?, manifest: PolicyManifest?,
                                 environment: BipedEnvironmentConfiguration) throws -> EvaluationCharacter {
        if let name { return try EvaluationCharacters.resolve(name, environment: environment) }
        if let named = manifest?.characterName, CharacterRegistry.named(named) != nil {
            return try EvaluationCharacters.resolve(named, environment: environment)
        }
        throw BipedError("Which character? Pass --character <name or file>.",
                         recovery: "Built-in characters: \(CharacterRegistry.names.joined(separator: ", ")).")
    }

    static func makeEvaluator(_ character: EvaluationCharacter, args: CommandArguments, recording: URL?,
                              defaultSuite: String? = nil) throws -> PolicyEvaluator {
        let suiteName = args.value("suite") ?? defaultSuite ?? EvaluationSuite.locomotionName
        let episodes = try args.integer("episodes", range: 1...256) ?? 8
        let suite: EvaluationSuite
        switch suiteName {
        case EvaluationSuite.locomotionName: suite = .locomotion(for: character, episodes: episodes)
        case EvaluationSuite.signedTurnsName: suite = .signedTurns(for: character, episodes: episodes)
        case EvaluationSuite.naturalLocomotionName: suite = .naturalLocomotion(for: character, episodes: episodes)
        default:
            throw BipedError("There is no built-in evaluation suite named '\(suiteName)'.",
                             recovery: "Use '\(EvaluationSuite.locomotionName)' '\(EvaluationSuite.naturalLocomotionName)' or '\(EvaluationSuite.signedTurnsName)'.")
        }
        let threads = try args.integer("threads", range: 1...256) ?? min(4, ProcessorInfo.performanceCoreCount)
        return try PolicyEvaluator(character: character, suite: suite,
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
        printNaturalness(run, to: output)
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

    /// Each judged scenario's naturalness: every banded metric with its value, band and in/out marker, then the
    /// scenario's summary paragraph.
    static func printNaturalness(_ run: EvaluationRun, to output: CommandOutput) {
        guard let assessments = run.naturalness else { return }
        let f = EvaluationFormat.number
        let report = Dictionary(run.report.scenarios.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        for assessment in assessments {
            output.line("Naturalness of \(assessment.scenario): \(f(assessment.score)) "
                        + "(needs \(f(assessment.minimumScore))), \(assessment.strides) strides, "
                        + (assessment.passed ? "pass" : "FAIL"))
            var rows = [["metric", "value", "band", "", "score"]]
            for row in assessment.rows {
                let label = GaitMetric(rawValue: row.metric)?.label ?? row.metric
                rows.append([label, row.value.map(f) ?? "-", "\(f(row.lower))…\(f(row.upper))", row.status.marker,
                             row.score.map(f) ?? "-"])
            }
            let metrics = report[assessment.scenario]?.metrics ?? [:]
            for metric in [GaitMetric.flightFraction, .strides] {
                rows.append([metric.label, metrics[metric.key].map(f) ?? "-", "", "", ""])
            }
            for line in CommandHelpers.table(rows) { output.line("  " + line) }
            output.line("  " + assessment.summary)
            output.line("")
        }
    }
}
