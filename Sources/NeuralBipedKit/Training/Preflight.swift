import Foundation

/// The result of one dry-run check.
public enum PreflightOutcome: Int, Codable, Sendable, Comparable {
    case pass, warn, fail
    public static func < (a: PreflightOutcome, b: PreflightOutcome) -> Bool { a.rawValue < b.rawValue }

    public var label: String {
        switch self {
        case .pass: "pass"
        case .warn: "warn"
        case .fail: "FAIL"
        }
    }
}

/// One check of the dry run, in plain words.
public struct PreflightCheck: Codable, Sendable, Equatable {
    public var name: String
    public var outcome: PreflightOutcome
    public var message: String
    /// What to do about a warning or failure.
    public var fix: String?

    public init(_ name: String, _ outcome: PreflightOutcome, _ message: String, fix: String? = nil) {
        self.name = name
        self.outcome = outcome
        self.message = message
        self.fix = fix
    }
}

/// Sizes the dry run derived, so the cost of a run is known before it starts.
public struct DerivedSizes: Codable, Sendable, Equatable {
    public var observationCount: Int
    public var actionCount: Int
    public var environmentCount: Int
    public var threadCount: Int
    public var actorParameters: Int
    public var criticParameters: Int
    public var parameterCount: Int { actorParameters + criticParameters }
    public var samplesPerUpdate: Int
    /// Rows per GPU minibatch, mirrored rows included.
    public var minibatchRows: Int
    public var mirrorSymmetry: Bool
    public var estimatedMemoryBytes: Int
    public var memoryBudgetBytes: Int
    /// Environment steps per second with policy sampling, measured for about a second at full size.
    public var collectionSamplesPerSecond: Double?
    /// Graph rows per second of full-size minibatch updates, measured on zero data.
    public var updateRowsPerSecond: Double?
    /// Samples per second of collection and update together, from the two figures above.
    public var estimatedSamplesPerSecond: Double?
    /// Seconds the character stands under a zero action with no assist.
    public var standingSeconds: Double?
}

/// What `TrainingRun.preflight` found.
public struct PreflightReport: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-preflight/1"
    public var schema = PreflightReport.currentSchema
    public var checks: [PreflightCheck] = []
    public var sizes: DerivedSizes?
    public var seconds = 0.0

    /// The worst outcome of any check.
    public var outcome: PreflightOutcome { checks.map(\.outcome).max() ?? .pass }

    /// One line per check, then the sizes.
    public var summary: String {
        var lines = checks.map { "[\($0.outcome.label)] \($0.name): \($0.message)" + ($0.fix.map { " \($0)" } ?? "") }
        if let s = sizes {
            lines.append("observations \(s.observationCount), actions \(s.actionCount), environments \(s.environmentCount) "
                         + "on \(s.threadCount) threads, parameters \(s.parameterCount), samples/update \(s.samplesPerUpdate), "
                         + "minibatch rows \(s.minibatchRows), mirror \(s.mirrorSymmetry ? "on" : "off")")
            lines.append(String(format: "memory ≈ %.0f MB of a %.0f MB budget", Double(s.estimatedMemoryBytes) / 1e6,
                                Double(s.memoryBudgetBytes) / 1e6))
            if let c = s.collectionSamplesPerSecond {
                lines.append(String(format: "collection %.0f samples/s; estimated %.0f samples/s with updates", c,
                                    s.estimatedSamplesPerSecond ?? 0))
            }
        }
        return lines.joined(separator: "\n")
    }
}

/// What the dry run does beyond checking and building.
public struct PreflightOptions: Sendable {
    /// Run the tiny collect+update, the checkpoint round trip and the throughput measurement (these use the GPU).
    public var runUpdate: Bool
    /// How long to measure collection throughput, in seconds.
    public var measurementSeconds: Double

    public init(runUpdate: Bool = true, measurementSeconds: Double = 1) {
        self.runUpdate = runUpdate
        self.measurementSeconds = measurementSeconds
    }
}

extension TrainingRun {
    /// The dry run: validates the configuration, builds the model, checks its physics, steps every environment,
    /// runs one collect+update at tiny scale, writes and reloads a checkpoint and checks that the restored trainer's
    /// next update is identical, and measures throughput. Never throws: every problem is a failed check.
    /// `scratch` receives the round-trip checkpoint (a temporary folder when nil).
    public static func preflight(_ configuration: RunConfiguration, task givenTask: (any TrainingTask)? = nil,
                                 evaluatorAvailable: Bool = false, folder: URL? = nil, scratch: URL? = nil,
                                 options: PreflightOptions = PreflightOptions()) -> PreflightReport {
        let clock = ContinuousClock()
        let started = clock.now
        var report = PreflightReport()
        defer { report.seconds = Double((clock.now - started).components.seconds) }
        func add(_ check: PreflightCheck) { report.checks.append(check) }

        let issues = configuration.issues(evaluatorAvailable: evaluatorAvailable)
        for issue in issues {
            add(PreflightCheck("configuration", issue.severity == .error ? .fail : .warn, "\(issue.field): \(issue.message)",
                               fix: issue.fix))
        }
        let configurationValid = !issues.contains { $0.severity == .error }
        if issues.isEmpty { add(PreflightCheck("configuration", .pass, "Every setting is valid.")) }

        let task: any TrainingTask
        do {
            task = try givenTask ?? BipedTrainingTask(configuration: configuration, relativeTo: folder)
            add(PreflightCheck("model", .pass, "Built the model: \(task.observationCount) observations, \(task.actionCount) actions."))
        } catch {
            add(PreflightCheck("model", .fail, "The character could not be built: \(error)"))
            return report
        }

        let network = configuration.ppo.network
        guard network.observationCount == task.observationCount, network.actionCount == task.actionCount else {
            add(PreflightCheck("network", .fail,
                               "ppo.network expects \(network.observationCount) observations and \(network.actionCount) actions; the environment has \(task.observationCount) and \(task.actionCount).",
                               fix: "Set the network's counts to the environment's, or regenerate the configuration."))
            return report
        }

        // Mirror symmetry.
        let mirror: MirrorSymmetry? = switch configuration.mirrorSymmetry {
        case .off: nil
        case .automatic: configuration.ppo.mirror ?? task.mirror
        }
        let notes = (task as? BipedTrainingTask)?.mirrorNotes ?? []
        if configuration.mirrorSymmetry == .off {
            add(PreflightCheck("mirror symmetry", .pass, "Off by configuration."))
        } else if mirror != nil {
            add(PreflightCheck("mirror symmetry", notes.isEmpty ? .pass : .warn,
                               notes.isEmpty ? "On: every sample is also learned mirrored." : "On. \(notes.joined(separator: " "))"))
        } else {
            add(PreflightCheck("mirror symmetry", .pass, "Off: " + (notes.isEmpty ? "the task has no mirror maps." : notes.joined(separator: " "))))
        }

        // Sizes and memory.
        // Size reports are still useful for ordinary configuration errors,
        // but a malformed draft may not have a representable byte count.
        guard var sizes = try? Self.sizes(configuration, task: task, mirror: mirror != nil) else {
            add(PreflightCheck("memory", .fail, "Cannot represent the training memory estimate.",
                               fix: "Reduce the environment count, rollout length or network size."))
            return report
        }
        report.sizes = sizes
        if sizes.estimatedMemoryBytes > sizes.memoryBudgetBytes {
            let perEnvironment = max(1, sizes.estimatedMemoryBytes / max(1, configuration.environmentCount))
            let fits = max(1, sizes.memoryBudgetBytes / perEnvironment)
            add(PreflightCheck("memory", .fail,
                               String(format: "The run needs about %.0f MB, more than its %.0f MB budget.",
                                      Double(sizes.estimatedMemoryBytes) / 1e6, Double(sizes.memoryBudgetBytes) / 1e6),
                               fix: "Use at most about \(fits) environments, fewer steps per rollout, or a larger memoryBudgetBytes."))
        } else {
            add(PreflightCheck("memory", .pass, String(format: "About %.0f MB of a %.0f MB budget.",
                                                        Double(sizes.estimatedMemoryBytes) / 1e6, Double(sizes.memoryBudgetBytes) / 1e6)))
        }
        guard configurationValid else {
            add(PreflightCheck("environments", .fail, "Skipped: fix the configuration errors first."))
            return report
        }

        // Physics.
        let physics = task.physicsChecks(configuration: configuration)
        report.checks += physics.checks
        sizes.standingSeconds = physics.standingSeconds
        report.sizes = sizes

        // Every environment, a few steps.
        let curriculum = Curriculum(stages: configuration.curriculum)
        let environmentConfiguration = curriculum.environment(base: configuration.environment)
        let environment: any VectorEnvironment
        do {
            environment = try task.makeEnvironment(configuration: environmentConfiguration, count: configuration.environmentCount,
                                                   threads: configuration.threadCount)
            let buffers = StepBuffers(environmentCount: environment.environmentCount, observationCount: environment.observationCount)
            environment.reset(seed: configuration.seed, into: buffers)
            var generator = SeededGenerator(seed: configuration.seed)
            var finite = buffers.observations.allSatisfy(\.isFinite)
            for _ in 0..<5 {
                let actions = (0..<(environment.environmentCount * environment.actionCount)).map { _ in Float.random(in: -1...1, using: &generator) }
                environment.step(actions: actions, into: buffers)
                finite = finite && buffers.observations.allSatisfy(\.isFinite) && buffers.rewards.allSatisfy(\.isFinite)
            }
            if finite {
                add(PreflightCheck("environments", .pass, "Stepped all \(environment.environmentCount) environments 5 times; every value is finite."))
            } else {
                add(PreflightCheck("environments", .fail, "Stepping the environments produced non-finite observations or rewards.",
                                   fix: "Check the character's masses, gains and timestep."))
                return report
            }
        } catch {
            add(PreflightCheck("environments", .fail, "The environments could not be built: \(error)"))
            return report
        }

        guard options.runUpdate else { return report }
        var ppo = configuration.ppo
        ppo.seed = configuration.seed
        ppo.mirror = mirror
        let update = Self.tinyUpdate(ppo: ppo, task: task, environmentConfiguration: environmentConfiguration,
                                     fullRows: sizes.minibatchRows, scratch: scratch)
        report.checks += update.checks
        sizes.updateRowsPerSecond = update.rowsPerSecond

        // Throughput: full-size collection with policy sampling.
        let measured = Self.measureCollection(environment: environment, network: ppo.network, seconds: options.measurementSeconds)
        sizes.collectionSamplesPerSecond = measured
        if let rows = update.rowsPerSecond, rows > 0, measured > 0 {
            let rowsPerSample = Double(ppo.epochs) * (mirror == nil ? 1 : 2)
            sizes.estimatedSamplesPerSecond = 1 / (1 / measured + rowsPerSample / rows)
        }
        report.sizes = sizes
        add(PreflightCheck("throughput", .pass,
                           String(format: "Collection %.0f samples/s at full size (policy sampling, no critic); about %.0f samples/s with updates.",
                                  measured, sizes.estimatedSamplesPerSecond ?? 0)))
        return report
    }

    static func sizes(_ c: RunConfiguration, task: any TrainingTask, mirror: Bool) throws -> DerivedSizes {
        let n = c.ppo.network
        func checked(_ result: (partialValue: Int, overflow: Bool)) throws -> Int {
            guard !result.overflow, result.partialValue >= 0 else { throw BipedError("Invalid training size.") }
            return result.partialValue
        }
        func sum(_ terms: Int...) throws -> Int {
            try terms.reduce(0) { try checked($0.addingReportingOverflow($1)) }
        }
        func product(_ factors: Int...) throws -> Int {
            try factors.reduce(1) { try checked($0.multipliedReportingOverflow(by: $1)) }
        }
        func parameters(_ widths: [Int]) throws -> Int {
            try zip(widths, widths.dropFirst()).reduce(0) { try sum($0, product($1.0, $1.1), $1.1) }
        }
        let actor = try sum(parameters([n.observationCount] + n.actorHidden + [n.actionCount]), n.actionCount)
        let critic = try parameters([n.observationCount] + n.criticHidden + [1])
        let samples = try product(max(1, c.ppo.stepsPerRollout), max(1, c.environmentCount))
        let factor = mirror ? 2 : 1
        let rows = try product(samples / max(1, c.ppo.minibatchCount), factor)
        let O = n.observationCount, A = n.actionCount
        let hidden = try (n.actorHidden + n.criticHidden).reduce(0) { try sum($0, $1) }
        // Parameters, two Adam moments, gradients and a working copy; activations kept for the backward pass;
        // the rollout (and its mirrored copy); per-environment simulation memory.
        let training = try product(5, 4, sum(actor, critic))
        let activations = try product(3, 4, rows, sum(O, product(2, hidden), product(6, A), 8))
        let rollout = try product(4, samples, sum(O, product(2, A), 10), factor)
        let widest = (n.actorHidden + n.criticHidden).max() ?? 0
        let inference = try product(4, c.environmentCount, sum(O, product(3, A), product(2, widest)))
        let environments = try product(c.environmentCount, task.bytesPerEnvironment)
        return DerivedSizes(observationCount: O, actionCount: A, environmentCount: c.environmentCount,
                            threadCount: min(c.threadCount, c.environmentCount), actorParameters: actor,
                            criticParameters: critic, samplesPerUpdate: samples, minibatchRows: rows, mirrorSymmetry: mirror,
                            estimatedMemoryBytes: try sum(training, activations, rollout, inference, environments),
                            memoryBudgetBytes: c.resolvedMemoryBudget)
    }

    /// One collect+update on two environments, then a checkpoint written and read back, and the next update of a
    /// trainer restored from the file compared with one restored from memory.
    private static func tinyUpdate(ppo full: PPOConfiguration, task: any TrainingTask,
                                   environmentConfiguration: BipedEnvironmentConfiguration,
                                   fullRows: Int, scratch: URL?) -> (checks: [PreflightCheck], rowsPerSecond: Double?) {
        var checks: [PreflightCheck] = []
        var ppo = full
        ppo.stepsPerRollout = 8
        ppo.minibatchCount = 2
        ppo.epochs = 1
        do {
            func environment() throws -> any VectorEnvironment {
                try task.makeEnvironment(configuration: environmentConfiguration, count: 2, threads: 1)
            }
            let trainer = try PPOTrainer(environment: environment(), configuration: ppo)
            let first = trainer.update()
            guard first.isFinite, trainer.parameters.allFinite else {
                checks.append(PreflightCheck("update", .fail, "A tiny update produced non-finite losses or parameters.",
                                             fix: "Lower the learning rate, check reward weights, or check observation scales."))
                return (checks, nil)
            }
            checks.append(PreflightCheck("update", .pass, String(format: "One collect+update at tiny scale: policy loss %.3g, value loss %.3g, KL %.3g.",
                                                                 first.policyLoss, first.valueLoss, first.approximateKL)))

            let directory = scratch ?? FileManager.default.temporaryDirectory.appendingPathComponent("nbs-preflight-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { if scratch == nil { try? FileManager.default.removeItem(at: directory) } }
            let url = directory.appendingPathComponent("preflight.\(CheckpointStore.fileExtension)")
            let saved = Checkpoint(trainer: trainer.state(), progress: RunProgress(curriculum: CurriculumState(assist: 0)))
            try saved.write(to: url)
            let loaded = try Checkpoint.read(from: url)
            guard loaded == saved else {
                checks.append(PreflightCheck("checkpoint", .fail, "A checkpoint read back differs from the state written."))
                return (checks, nil)
            }
            let fromMemory = try PPOTrainer(environment: environment(), state: saved.trainer)
            let fromFile = try PPOTrainer(environment: environment(), state: loaded.trainer)
            let a = fromMemory.update(), b = fromFile.update()
            let same = fromMemory.parameters == fromFile.parameters
                && a.policyLoss.bitPattern == b.policyLoss.bitPattern && a.valueLoss.bitPattern == b.valueLoss.bitPattern
            checks.append(same
                ? PreflightCheck("checkpoint", .pass, "A checkpoint written and read back restores a trainer whose next update is identical.")
                : PreflightCheck("checkpoint", .fail, "A restored trainer's next update differs from the original's.",
                                 fix: "Resume would not be exact; report this as a bug."))
            return (checks, Self.measureUpdateRows(graph: fromFile.graph, rows: fullRows))
        } catch {
            checks.append(PreflightCheck("update", .fail, "The tiny update could not run: \(error)"))
            return (checks, nil)
        }
    }

    /// Graph rows per second of full-size minibatch updates (zero data, negligible learning rate): the fastest of
    /// several timed updates after a warm-up, since the first few include graph compilation and GPU ramp-up.
    private static func measureUpdateRows(graph: ActorCriticGraph, rows: Int) -> Double? {
        guard rows > 0, let batch = try? graph.makeMinibatch(capacity: rows) else { return nil }
        batch.rows = rows
        for _ in 0..<3 { _ = graph.update(batch, learningRate: 1e-12, clipRange: 0.2) }
        let clock = ContinuousClock()
        var fastest = Double.infinity
        for _ in 0..<8 {
            let start = clock.now
            _ = graph.update(batch, learningRate: 1e-12, clipRange: 0.2)
            let d = (clock.now - start).components
            fastest = min(fastest, Double(d.seconds) + Double(d.attoseconds) * 1e-18)
        }
        return Double(rows) / max(fastest, 1e-9)
    }

    private static func measureCollection(environment: any VectorEnvironment, network: ActorCriticConfiguration,
                                          seconds: Double) -> Double {
        var generator = SeededGenerator(seed: 1)
        let parameters = ActorCriticParameters.initial(network, generator: &generator)
        let n = environment.environmentCount
        let policy = PolicyInference(snapshot: PolicySnapshot(actor: parameters.actor,
                                                              observationNormalizer: .identity(count: network.observationCount),
                                                              logStd: parameters.logStd), capacity: n)
        let buffers = StepBuffers(environmentCount: n, observationCount: environment.observationCount)
        environment.reset(seed: 1, into: buffers)
        var actions = [Float](repeating: 0, count: n * environment.actionCount)
        var preTanh = actions
        var logProbabilities = [Float](repeating: 0, count: n)
        let clock = ContinuousClock()
        let start = clock.now
        var steps = 0
        while clock.now - start < .seconds(seconds) || steps == 0 {
            policy.sample(observations: buffers.observations, count: n, generator: &generator, actions: &actions,
                          preTanh: &preTanh, logProbabilities: &logProbabilities)
            environment.step(actions: actions, into: buffers)
            steps += 1
        }
        let d = (clock.now - start).components
        let elapsed = Double(d.seconds) + Double(d.attoseconds) * 1e-18
        return Double(steps * n) / max(elapsed, 1e-9)
    }
}
