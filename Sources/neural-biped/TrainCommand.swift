import Darwin
import Dispatch
import Foundation
import NeuralBipedKit
import Synchronization

private let trainUsage = """
    usage: neural-biped train --run <folder> [--config <run.json>] [--character <name>] [--environments N] [--threads N]
                              [--budget-steps N] [--budget-minutes N] [--seed N] [--suite <name>] [--no-evaluator]
                              [--preflight-only] [--resume | --draft] [--no-serve] [--reference walk.nbref]

    Creates the run folder with default settings for the character when no configuration is given, runs the dry run
    (aborting on a failed check), then trains until an evaluation passes, a budget ends, or the run is stopped.
    The policy is judged on the locomotion suite as it trains (--suite natural-locomotion adds the gait checks);
    --no-evaluator trains on training statistics alone, and such a run can finish but never pass.
    --draft starts an existing run.json only when the folder has no status, metrics or checkpoints.
    --resume restores the last checkpoint and keeps the saved configuration.
    A new run with default settings uses the thread count of this Mac's hardware preset (neural-biped benchmark
    --save) when there is one, else the performance cores; --threads overrides both.
    Exit status: 0 passed or finished, 2 stopped by the supervisor, 3 dry run failed, 1 other errors.
    """

/// `neural-biped train`: run a training job in a run folder, or resume one.
func trainCommand(arguments: [String]) throws -> Int32 {
    // Studio may quit while this helper is writing progress. The run folder and control socket
    // remain available, and an absent console must not terminate the process before its checkpoint.
    signal(SIGPIPE, SIG_IGN)
    var folder: String?, configPath: String?, character: String?
    var environments: Int?, threads: Int?, budgetSteps: Int?, budgetMinutes: Double?, seed: UInt64?
    var preflightOnly = false, resume = false, draft = false, serve = true, evaluate = true
    var suite: String?, reference: String?
    var remaining = arguments[...]
    func value(_ flag: String) throws -> String {
        guard let next = remaining.popFirst() else { throw BipedError("\(flag) needs a value.", recovery: trainUsage) }
        return next
    }
    func number<T: LosslessStringConvertible>(_ flag: String, _ type: T.Type) throws -> T {
        let text = try value(flag)
        guard let parsed = T(text) else { throw BipedError("\(flag) expects a number, not \"\(text)\".") }
        return parsed
    }
    while let argument = remaining.popFirst() {
        switch argument {
        case "--run": folder = try value(argument)
        case "--config": configPath = try value(argument)
        case "--character": character = try value(argument)
        case "--environments": environments = try number(argument, Int.self)
        case "--threads": threads = try number(argument, Int.self)
        case "--budget-steps": budgetSteps = try number(argument, Int.self)
        case "--budget-minutes": budgetMinutes = try number(argument, Double.self)
        case "--seed": seed = try number(argument, UInt64.self)
        case "--reference": reference = try value(argument)
        case "--suite": suite = try value(argument)
        case "--no-evaluator": evaluate = false
        case "--preflight-only": preflightOnly = true
        case "--resume": resume = true
        case "--draft": draft = true
        case "--no-serve": serve = false
        case "--help", "-h":
            print(trainUsage)
            return 0
        default: throw BipedError("Unknown option \"\(argument)\".", recovery: trainUsage)
        }
    }
    guard let folder else { throw BipedError("--run <folder> is required.", recovery: trainUsage) }
    let run = URL(fileURLWithPath: folder).standardizedFileURL
    guard !TrainingRun.isReferencePlayback(in: run) else {
        throw BipedError("This is a reference replay. Choose a separate training folder.")
    }
    let runFile = RunLayout.url(RunLayout.configuration, in: run)
    let exists = FileManager.default.fileExists(atPath: runFile.path)

    var configuration: RunConfiguration
    var presetNote: String?
    guard !(resume && draft) else { throw BipedError("--resume and --draft cannot be combined.") }
    if resume || draft {
        guard exists else { throw BipedError("There is no saved run configuration in \(run.path).", recovery: "Start one without --resume.") }
        guard configPath == nil, character == nil, environments == nil, threads == nil, budgetSteps == nil, budgetMinutes == nil, seed == nil,
              suite == nil else {
            throw BipedError("A saved run keeps its configuration; --config, --character, --environments, --threads, --budget-*, --seed "
                             + "and --suite cannot be combined with --resume or --draft.", recovery: "Edit run.json instead, or start a new run.")
        }
        if draft { try TrainingRun.validateDraft(in: run) }
        configuration = try RunConfiguration.read(from: runFile)
        // A run started without an evaluator stays without one: adding it would change what promotes a stage.
        if configuration.evaluation.enabled == false { evaluate = false }
    } else {
        guard !exists else {
            throw BipedError("\(run.path) already holds a run.", recovery: "Pass --resume to continue it, or choose another folder.")
        }
        if let configPath {
            configuration = try RunConfiguration.read(from: URL(fileURLWithPath: configPath))
        } else {
            configuration = try RunConfiguration.defaults(
                character: .builtIn(name: character ?? CharacterRegistry.defaultName, options: [:]),
                environmentCount: environments ?? RunConfiguration.defaultEnvironmentCount, seed: seed ?? 0, relativeTo: run)
        }
        if let environments { configuration.environmentCount = environments }
        if let threads {
            guard threads >= 1 else { throw BipedError("--threads must be at least 1.") }
            configuration.threadCount = threads
        } else if configPath == nil, let preset = HardwarePreset.load() {
            configuration.threadCount = preset.threadCount
            presetNote = "Using \(preset.threadCount) threads, from this Mac's benchmark of \(preset.measuredAt)."
        }
        if let budgetSteps { configuration.budget.maximumSamples = budgetSteps }
        if let budgetMinutes { configuration.budget.maximumMinutes = budgetMinutes }
        if let seed { configuration.seed = seed }
        if let suite { configuration.evaluation.suite = suite }
        if !evaluate { configuration.evaluation.enabled = false }
    }
    if let reference {
        guard !resume, !draft, case .builtIn(let name, _) = configuration.character, ReferencePlayback.supports(name) else {
            throw BipedError("--reference is available only for a new bundled humanoid run.")
        }
        configuration.environment.referenceStride = try ReferenceStride(from: URL(fileURLWithPath:reference))
        if let start = configuration.environment.referenceInitialisation, start.needsFrames {
            configuration.environment.referenceInitialisation = try start.filled(from: URL(fileURLWithPath:reference), character: name)
        }
    }
    // Built before anything is written, so an unknown suite or an unjudgeable curriculum stage stops here.
    let evaluator = evaluate ? try configuration.makeEvaluator(relativeTo: run) : nil

    try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
    let log = try RunLog(run: run) { print($0) }
    if let presetNote { log.write(presetNote) }
    log.write("Dry run for \(run.path)…")
    let report = TrainingRun.preflight(configuration, evaluatorAvailable: evaluator != nil, folder: run)
    try FormatsJSON.write(report, to: run.appendingPathComponent("preflight.json"))
    for line in report.summary.split(separator: "\n") { log.write(String(line)) }
    guard report.outcome != .fail else {
        log.write("Dry run failed; not training.")
        return 3
    }
    if preflightOnly { return 0 }

    let training = resume ? try TrainingRun.resume(from: run, evaluator: evaluator)
                          : draft ? try TrainingRun.startDraft(from: run, evaluator: evaluator)
                          : try TrainingRun(creating: run, configuration: configuration, evaluator: evaluator)
    // SIGINT and SIGTERM stop the run after a checkpoint; a second signal exits at once.
    let signals = Atomic<Int>(0)
    var sources: [any DispatchSourceSignal] = []
    for number in [SIGINT, SIGTERM] {
        signal(number, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
        source.setEventHandler {
            if signals.add(1, ordering: .relaxed).newValue > 1 { exit(130) }
            log.write("Signal received: checkpointing and stopping.")
            training.control.stop()
        }
        source.resume()
        sources.append(source)
    }
    defer { sources.forEach { $0.cancel() } }
    if serve {
        log.write("Control socket \(RunLayout.controlSocket(for: run).path); viewer socket \(RunLayout.viewerSocket(for: run).path).")
    }
    try training.start(serve: serve) { print($0) }
    switch training.wait() {
    case .passed, .finished, .stopped:
        return 0
    case let .stoppedBySupervisor(diagnosis):
        try? FileHandle.standardError.write(contentsOf: Data("Stopped by the supervisor: \(diagnosis)\n".utf8))
        return 2
    case let .failed(message):
        try? FileHandle.standardError.write(contentsOf: Data("Training failed: \(message)\n".utf8))
        return 1
    }
}
