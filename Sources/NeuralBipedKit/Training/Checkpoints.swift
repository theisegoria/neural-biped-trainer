import Foundation

/// The run's own state saved beside the learner in every checkpoint.
public struct RunProgress: Codable, Sendable, Equatable {
    /// Updates the run has performed, including ones discarded by rollbacks. Metrics and checkpoint names use it,
    /// so they never repeat.
    public var updatesPerformed = 0
    /// Samples collected by updates a rollback discarded; they still count against the budget.
    public var discardedSamples = 0
    /// Training seconds so far, excluding time paused, across resumes.
    public var elapsedSeconds = 0.0
    public var curriculum: CurriculumState
    public var supervisor = SupervisorState()
    /// Best evaluation, ranked by stage then score (`stage index + fraction passed`); nil before any evaluation.
    public var bestEvaluationRank: Double?
    /// Score (fraction passed) of the best evaluation.
    public var bestEvaluationScore: Double?
    public var latestEvaluationScore: Double?
    /// Best score on the whole suite, which only the final stage is judged on; nil before the first such evaluation.
    public var bestWholeSuiteScore: Double?
    /// Healthy updates with the rate at its lowered ceiling so far; nil in checkpoints written before it was saved.
    public var ceilingRecoveryStreak: Int?
    /// Best smoothed training return, used for `best` when there is no evaluator.
    public var bestTrainingReturn: Double?
    /// The most recent training returns (for smoothing).
    public var recentReturns: [Double] = []
    /// Highest independently evaluated score in each stage participating in stage-best recovery.
    public var stageBestScores: [Int: Double]?
    /// Stage index to producing run update. Only snapshots referenced by the resumed timeline are eligible.
    public var verifiedPromotionUpdates: [Int: Int]?
    public var evaluations = 0
    /// Whether the updates since the previous checkpoint were all healthy.
    public var healthy = true

    public init(curriculum: CurriculumState) {
        self.curriculum = curriculum
    }
}

/// A checkpoint: the whole learner state and the run's state. One `TensorArchive`: parameters and Adam moments as
/// tensors, everything else (configuration, normalisers in double precision, random generator, counters, curriculum,
/// supervisor, best scores) in the JSON header, so restoring is exact.
public struct Checkpoint: Sendable, Equatable {
    public static let schema = "neural-biped-checkpoint/1"

    public var trainer: PPOTrainerState
    public var progress: RunProgress

    public init(trainer: PPOTrainerState, progress: RunProgress) {
        self.trainer = trainer
        self.progress = progress
    }

    private struct Header: Codable {
        var schema: String
        var kitVersion: String
        var configuration: PPOConfiguration
        var observationNormalizer: RunningNormalizer
        var returnNormalizer: RunningNormalizer
        var generator: SeededGenerator
        var learningRate: Float
        var updateCount: Int
        var environmentSteps: Int
        /// The seed environments restart from on resume (`PPOTrainerState.environmentSeed`), for reference.
        var environmentSeed: UInt64
        var optimizerNames: [String]
        var progress: RunProgress
    }

    public func archive() throws -> TensorArchive {
        let t = trainer
        var archive = try TensorArchive(header: Header(
            schema: Self.schema, kitVersion: NeuralBipedKit.version, configuration: t.configuration,
            observationNormalizer: t.observationNormalizer, returnNormalizer: t.returnNormalizer, generator: t.generator,
            learningRate: t.learningRate, updateCount: t.updateCount, environmentSteps: t.environmentSteps,
            environmentSeed: t.environmentSeed, optimizerNames: t.optimizer.names, progress: progress))
        try archive.store(t.parameters.actor, prefix: "actor")
        try archive.store(t.parameters.critic, prefix: "critic")
        try archive.set("logStd", floats: t.parameters.logStd)
        for (index, tensor) in t.optimizer.tensors.enumerated() {
            try archive.set("optimizer.\(index)", floats: tensor)
        }
        return archive
    }

    public init(archive: TensorArchive) throws {
        let header = try archive.header(as: Header.self)
        guard header.schema == Self.schema else {
            throw BipedError("The checkpoint has schema \"\(header.schema)\", expected \"\(Self.schema)\".")
        }
        let actor = try archive.loadMLP(prefix: "actor")
        let critic = try archive.loadMLP(prefix: "critic")
        let logStd = try archive.floats("logStd", shape: [actor.outputCount])
        guard critic.outputCount == 1, critic.inputCount == actor.inputCount else {
            throw BipedError("The checkpoint's critic does not match its actor.")
        }
        let tensors = try header.optimizerNames.indices.map { try archive.floats("optimizer.\($0)") }
        trainer = PPOTrainerState(configuration: header.configuration,
                                  parameters: ActorCriticParameters(actor: actor, logStd: logStd, critic: critic),
                                  optimizer: OptimizerState(names: header.optimizerNames, tensors: tensors),
                                  observationNormalizer: header.observationNormalizer,
                                  returnNormalizer: header.returnNormalizer, generator: header.generator,
                                  learningRate: header.learningRate, updateCount: header.updateCount,
                                  environmentSteps: header.environmentSteps)
        progress = header.progress
    }

    public static func read(from url: URL) throws -> Checkpoint {
        try Checkpoint(archive: TensorArchive(contentsOf: url))
    }

    /// Writes atomically.
    public func write(to url: URL) throws {
        try archive().write(to: url)
    }
}

/// The checkpoints folder of a run: `latest`, `best`, and a rolling window of healthy checkpoints named by the run's
/// update count (`update-000120.nbcheckpoint`).
public struct CheckpointStore: Sendable {
    public static let fileExtension = "nbcheckpoint"
    public let folder: URL
    public let healthyWindow: Int

    public init(run: URL, healthyWindow: Int) {
        folder = RunLayout.url(RunLayout.checkpoints, in: run)
        self.healthyWindow = healthyWindow
    }

    public var latestURL: URL { folder.appendingPathComponent("latest.\(Self.fileExtension)") }
    public var bestURL: URL { folder.appendingPathComponent("best.\(Self.fileExtension)") }

    func stageBestURL(_ stage: Int) -> URL {
        folder.appendingPathComponent("stage-\(stage)-best.\(Self.fileExtension)")
    }

    func stageBest(for stage: Int, progress: RunProgress) throws -> Checkpoint? {
        guard let score = progress.stageBestScores?[stage] else { return nil }
        let candidate = try Checkpoint.read(from: stageBestURL(stage))
        guard candidate.progress.curriculum.stageIndex == stage,
              candidate.progress.latestEvaluationScore == score,
              candidate.progress.updatesPerformed <= progress.updatesPerformed else { return nil }
        return candidate
    }

    public func selectedURL(stem: String) throws -> URL {
        func valid(_ name: String) -> Bool {
            name == "best" || name == "latest" || name.wholeMatch(of: /update-[0-9]{6}/) != nil
        }
        if valid(stem) {
            let file = folder.appendingPathComponent(stem).appendingPathExtension(Self.fileExtension)
            var directory: ObjCBool = false
            if FileManager.default.fileExists(atPath: file.path, isDirectory: &directory), !directory.boolValue { return file }
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        let available = entries.filter { $0.pathExtension == Self.fileExtension }.map { $0.deletingPathExtension().lastPathComponent }.filter(valid).sorted()
        throw BipedError("Unknown or unavailable checkpoint.", recovery: "Available checkpoints: " + (available.isEmpty ? "none" : available.joined(separator: ", ")))
    }

    func verifiedURL(stage: Int, update: Int) -> URL {
        folder.appendingPathComponent("verified-stage-\(stage)-update-\(update).\(Self.fileExtension)")
    }

    func verified(for stage: Int, progress: RunProgress) throws -> Checkpoint? {
        guard let update = progress.verifiedPromotionUpdates?[stage], update <= progress.updatesPerformed else { return nil }
        let checkpoint = try Checkpoint.read(from: verifiedURL(stage: stage, update: update))
        guard checkpoint.progress.curriculum.stageIndex == stage, checkpoint.progress.updatesPerformed == update else {
            throw BipedError("The saved promotion checkpoint does not match the stage and update.")
        }
        return checkpoint
    }

    public func healthyURL(update: Int) -> URL {
        folder.appendingPathComponent(String(format: "update-%06d.%@", update, Self.fileExtension))
    }

    /// Writes `latest`, and a healthy copy when `checkpoint.progress.healthy`, then prunes the window.
    public func save(_ checkpoint: Checkpoint) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let data = try checkpoint.archive().encoded()
        if checkpoint.progress.healthy {
            try FormatsJSON.writeAtomically(data, to: healthyURL(update: checkpoint.progress.updatesPerformed))
            try prune()
        }
        try FormatsJSON.writeAtomically(data, to: latestURL)
    }

    public func saveBest(_ checkpoint: Checkpoint) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try checkpoint.write(to: bestURL)
    }

    /// The healthy checkpoints on disk, oldest first, by the run update they were taken after.
    public func healthyCheckpoints() -> [(update: Int, url: URL)] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        return names.compactMap { name -> (Int, URL)? in
            guard name.hasPrefix("update-"), name.hasSuffix(".\(Self.fileExtension)"),
                  let update = Int(name.dropFirst("update-".count).dropLast(Self.fileExtension.count + 1)) else { return nil }
            return (update, folder.appendingPathComponent(name))
        }.sorted { $0.0 < $1.0 }
    }

    /// Deletes healthy checkpoints beyond the window, oldest first.
    public func prune() throws {
        let all = healthyCheckpoints()
        guard all.count > healthyWindow else { return }
        for entry in all.prefix(all.count - healthyWindow) {
            try FileManager.default.removeItem(at: entry.url)
        }
    }

    /// The newest healthy checkpoint that reads, skipping unreadable ones; `notAfter` limits it to checkpoints taken
    /// at or before that run update.
    public func newestHealthy(notAfter limit: Int? = nil) -> (checkpoint: Checkpoint, url: URL)? {
        for entry in healthyCheckpoints().reversed() where limit.map({ entry.update <= $0 }) ?? true {
            if let checkpoint = try? Checkpoint.read(from: entry.url) { return (checkpoint, entry.url) }
        }
        return nil
    }

    /// The checkpoint to resume from: `latest`, or, if it is missing or unreadable, the newest healthy one. The
    /// second value describes the fallback when there was one.
    public func checkpointForResume() throws -> (checkpoint: Checkpoint, fallback: String?) {
        let problem: String
        do {
            return (try Checkpoint.read(from: latestURL), nil)
        } catch {
            problem = "\(latestURL.lastPathComponent) could not be read (\(error))"
        }
        guard let healthy = newestHealthy() else {
            throw BipedError("Cannot resume: \(problem), and there is no readable healthy checkpoint.",
                             recovery: "Start a new run in another folder.")
        }
        return (healthy.checkpoint, "\(problem); resumed from \(healthy.url.lastPathComponent) instead.")
    }
}

extension ActorCriticParameters {
    /// Whether every weight, bias and log-std is finite.
    var allFinite: Bool {
        logStd.allSatisfy(\.isFinite)
            && (actor.layers + critic.layers).allSatisfy { $0.weights.allSatisfy(\.isFinite) && $0.biases.allSatisfy(\.isFinite) }
    }
}
