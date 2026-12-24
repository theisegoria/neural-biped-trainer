import Foundation

extension NeuralBipedCommands {
    static let benchmarkUsage = """
        usage: neural-biped benchmark [--character <name | file>] [--quick] [--counts N,...] [--threads N,...] [--minibatch-rows N] [--seconds S] [--out FILE] [--json] [--save]
          --save stores the recommendation as this Mac's hardware preset; new training runs then use its thread count.
          GPU stages run only with NBS_GPU_TESTS=1 and Neural Engine stages only with NBS_ANE_TESTS=1 in the environment.
        """

    /// `benchmark`: measures this Mac for a character and recommends rollout settings.
    public static func benchmark(_ arguments: [String], output: CommandOutput) throws -> Int32 {
        if arguments.contains("--help") { output.line(benchmarkUsage); return 0 }
        let args = try CommandArguments(arguments, command: "benchmark",
                                        options: ["character", "out", "counts", "seconds", "threads", "minibatch-rows"], flags: ["quick", "json", "save"])
        try args.noPositionals()
        let character = try EvaluationCharacters.resolve(args.value("character") ?? "reference-humanoid")
        var seconds: Double?
        if let text = args.value("seconds") {
            guard let value = Double(text), value > 0, value <= 30 else {
                throw BipedError("--seconds must be a number of seconds from 0 to 30, not '\(text)'.")
            }
            seconds = value
        }
        let options = ComputeBenchmark.Options(quick: args.flag("quick"), environmentCounts: try args.integerList("counts"),
                                               secondsPerMeasurement: seconds, threadCounts: try args.integerList("threads"),
                                               minibatchRows: try args.integer("minibatch-rows", range: 1...65536))
        let benchmark = ComputeBenchmark(character: character, options: options)
        let report = try runBlocking { try await benchmark.run() }
        if let out = args.value("out") { try CommandHelpers.writeJSON(report, to: CommandHelpers.url(out)) }
        if args.flag("save") { try HardwarePreset(report: report).write() }
        if args.flag("json") {
            output.line(try CommandHelpers.json(report))
        } else {
            printBenchmark(report, to: output)
            if let out = args.value("out") { output.line("Report written to \(CommandHelpers.url(out).path).") }
            if args.flag("save") { output.line("Hardware preset saved to \(HardwarePreset.defaultURL.path).") }
        }
        return 0
    }

    static func printBenchmark(_ report: BenchmarkReport, to output: CommandOutput) {
        let m = report.machine
        let gb = Double(m.memoryBytes) / 1_073_741_824
        output.line("\(m.chip) (\(m.model)): \(m.performanceCores) performance + \(m.efficiencyCores) efficiency cores, "
                    + String(format: "%.0f GB", gb) + ", \(m.operatingSystem).")
        output.line("Character \(report.character): \(report.observationCount) observations, \(report.actionCount) actions, "
                    + "network \(report.hiddenWidths.map(String.init).joined(separator: "×")).")
        func n(_ value: Double?) -> String { value.map { String(Int($0.rounded())) } ?? "not measured" }
        func ms(_ value: Double?) -> String { value.map { String(format: "%.3f ms", $0 * 1000) } ?? "not measured" }

        output.line("")
        output.line("Physics (control steps per second):")
        var rows = [["threads", "envs", "steps/s"]]
        for p in report.physics { rows.append([String(p.threads), String(p.environments), n(p.controlStepsPerSecond)]) }
        CommandHelpers.table(rows).forEach(output.line)

        output.line("")
        output.line("Inference (one batch of every environment):")
        rows = [["backend", "envs", "per batch", "rebuild"]]
        for i in report.inference {
            rows.append([i.backend.label, String(i.environments), ms(i.secondsPerBatch), ms(i.rebuildSeconds)])
        }
        CommandHelpers.table(rows).forEach(output.line)

        output.line("")
        for i in report.inference where i.plannedOperations != nil {
            let operations = i.plannedOperations ?? [:]
            let summary = operations.keys.sorted().map { "\($0) × \(operations[$0] ?? 0)" }.joined(separator: ", ")
            output.line("\(i.backend.label) planned operators (runtime placement may differ): \(summary)")
        }
        output.line("Whole collection loop (samples per second, with one rebuild per \(report.rolloutSteps)-step rollout):")
        rows = [["backend", "envs", "threads", "samples/s", "with rebuild"]]
        for l in report.wholeLoop {
            rows.append([l.backend.label, String(l.environments), String(l.threads), n(l.samplesPerSecond),
                         n(l.samplesPerSecondWithRebuild)])
        }
        CommandHelpers.table(rows).forEach(output.line)

        output.line("")
        output.line("Update (\(report.update.minibatchRows)-row minibatch on the GPU): \(ms(report.update.secondsPerMinibatch))")
        for item in report.notMeasured { output.line("Not measured: \(item)") }
        let r = report.recommended
        output.line("")
        output.line("Recommended: \(r.environmentCount) environments, \(r.threadCount) threads, \(r.inferenceBackend.label) inference.")
        output.line(r.reasoning)
    }
}
