import Foundation

/// The training loop of one run, confined to the run's thread. `TrainingRun` creates it there and is the only way
/// in from outside.
final class RunLoop {
    private let run: TrainingRun
    private let log: RunLog
    private let viewer: ViewerServer?
    private let store: CheckpointStore
    private let metrics: MetricsLog<MetricsRecord>
    private let interventions: MetricsLog<InterventionRecord>
    private var configuration: RunConfiguration { run.configuration }

    private var environment: InstrumentedEnvironment
    private var trainer: PPOTrainer
    private var curriculum: Curriculum
    private var supervisor: Supervisor
    private var progress: RunProgress

    private let clock = ContinuousClock()
    private var segmentStart: ContinuousClock.Instant
    private var elapsedAtSegmentStart: Double
    private var paused = false
    private var ceilingAtFloorReported = false
    private var lastStatusWrite: ContinuousClock.Instant?
    private var lastCheckpointUpdate: Int
    private var lastCheckpointElapsed: Double
    private var lastSamplesPerSecond = 0.0
    private var frameStep: UInt64 = 0
    private var state = RunStatus.State.preparing
    private var message: String?
    /// Watch-level signals reported at the previous update, so a lasting condition is recorded once.
    private var watchedSignals: Set<String> = []
    /// Healthy updates in a row with the learning rate held against a lowered ceiling.
    private var ceilingRecoveryStreak = 0

    init(run: TrainingRun, log: RunLog, viewer: ViewerServer?) throws {
        self.run = run
        self.log = log
        self.viewer = viewer
        let folder = run.folder
        let configuration = run.configuration
        store = CheckpointStore(run: folder, healthyWindow: configuration.checkpoints.healthyWindow)
        for name in [RunLayout.checkpoints, RunLayout.evaluations] {
            try FileManager.default.createDirectory(at: RunLayout.url(name, in: folder), withIntermediateDirectories: true)
        }

        var fallback: String?
        let start: Checkpoint?
        if run.resuming {
            let found = try store.checkpointForResume()
            start = found.checkpoint
            fallback = found.fallback
            try Self.truncateMetrics(in: folder, after: found.checkpoint.progress.updatesPerformed)
            try Self.truncateInterventions(in: folder, after: found.checkpoint.progress.updatesPerformed)
        } else {
            start = nil
        }
        metrics = try MetricsLog(url: RunLayout.url(RunLayout.metrics, in: folder))
        interventions = try MetricsLog(url: RunLayout.url(RunLayout.interventions, in: folder))

        curriculum = Curriculum(stages: configuration.curriculum, state: start?.progress.curriculum)
        supervisor = Supervisor(configuration: configuration.supervisor, state: start?.progress.supervisor ?? SupervisorState())
        progress = start?.progress ?? RunProgress(curriculum: curriculum.state)
        environment = try Self.makeEnvironment(run: run, curriculum: curriculum)
        if let start {
            trainer = try PPOTrainer(environment: environment, state: start.trainer)
        } else {
            trainer = try PPOTrainer(environment: environment, configuration: Self.ppoConfiguration(run: run))
        }
        trainer.skipsFirstTruncationInStatistics = Self.staggers(environment)
        supervisor.environmentRestarted(afterUpdate: trainer.updateCount)
        ceilingRecoveryStreak = start?.progress.ceilingRecoveryStreak ?? 0
        segmentStart = clock.now
        elapsedAtSegmentStart = progress.elapsedSeconds
        lastCheckpointUpdate = progress.updatesPerformed
        lastCheckpointElapsed = progress.elapsedSeconds
        environment.afterStep = { [weak self] in self?.publishFrame($0) }

        let mirror = trainer.configuration.mirror == nil ? "off" : "on"
        if let start {
            log.write("Resumed at update \(start.progress.updatesPerformed) (\(start.trainer.environmentSteps) samples) in stage "
                      + "\"\(curriculum.stage.name)\"; environments restart their episodes.")
            if let fallback {
                log.write(fallback)
                try record(signal: "checkpoint-unreadable", action: "fallback-checkpoint", detail: fallback)
            }
        } else {
            log.write("Started: \(environment.environmentCount) environments, \(environment.observationCount) observations, "
                      + "\(environment.actionCount) actions, mirror symmetry \(mirror), stage \"\(curriculum.stage.name)\"; "
                      + (run.evaluator == nil ? "no evaluator, so the run cannot pass and promotes on training statistics."
                                              : "evaluator \"\(run.evaluator?.suiteName ?? "")\"."))
            try checkpoint()
        }
    }

    // MARK: Building

    private static func ppoConfiguration(run: TrainingRun) throws -> PPOConfiguration {
        var ppo = run.configuration.ppo
        ppo.seed = run.configuration.seed
        guard ppo.network.observationCount == run.task.observationCount, ppo.network.actionCount == run.task.actionCount else {
            throw BipedError("ppo.network expects \(ppo.network.observationCount) observations and \(ppo.network.actionCount) actions; "
                             + "the environment has \(run.task.observationCount) and \(run.task.actionCount).",
                             recovery: "Set the network's counts to the environment's, or regenerate the configuration.")
        }
        switch run.configuration.mirrorSymmetry {
        case .off: ppo.mirror = nil
        case .automatic: if ppo.mirror == nil { ppo.mirror = run.task.mirror }
        }
        return ppo
    }

    private static func makeEnvironment(run: TrainingRun, curriculum: Curriculum) throws -> InstrumentedEnvironment {
        let configuration = curriculum.environment(base: run.configuration.environment)
        return InstrumentedEnvironment(try run.task.makeEnvironment(configuration: configuration,
                                                                    count: run.configuration.environmentCount,
                                                                    threads: run.configuration.threadCount))
    }

    private static func staggers(_ environment: InstrumentedEnvironment) -> Bool {
        (environment.base as? BipedVectorEnvironment)?.staggersFirstEpisodes ?? false
    }

    /// Replaces the trainer with one restored from `state` (environments restart their episodes from
    /// `state.environmentSeed`), on a new environment when `rebuildEnvironment`.
    private func restore(_ state: PPOTrainerState, freshOptimizer: Bool, rebuildEnvironment: Bool) throws {
        if rebuildEnvironment {
            environment = try Self.makeEnvironment(run: run, curriculum: curriculum)
            environment.afterStep = { [weak self] in self?.publishFrame($0) }
        }
        trainer = try PPOTrainer(environment: environment, state: state)
        trainer.skipsFirstTruncationInStatistics = Self.staggers(environment)
        supervisor.environmentRestarted(afterUpdate: trainer.updateCount)
        if freshOptimizer { trainer.graph.resetOptimizer() }
    }

    /// Drops interventions written after the checkpoint being resumed from, for the same reason as the metrics.
    private static func truncateInterventions(in folder: URL, after update: Int) throws {
        let url = RunLayout.url(RunLayout.interventions, in: folder)
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let records = try MetricsLog<InterventionRecord>.read(url)
        guard records.contains(where: { $0.updateIndex > update }) else { return }
        let encoder = FormatsJSON.compactEncoder()
        var data = Data()
        for record in records where record.updateIndex <= update {
            data.append(try encoder.encode(record))
            data.append(0x0A)
        }
        try data.write(to: url, options: .atomic)
    }

    /// Drops metric lines written after the checkpoint being resumed from, so update indices never repeat.
    private static func truncateMetrics(in folder: URL, after update: Int) throws {
        let url = RunLayout.url(RunLayout.metrics, in: folder)
        let records = try MetricsLog<MetricsRecord>.read(url)
        guard records.contains(where: { $0.updateIndex > update }) else { return }
        let encoder = FormatsJSON.compactEncoder()
        var data = Data()
        for record in records where record.updateIndex <= update {
            data.append(try encoder.encode(record))
            data.append(0x0A)
        }
        try FormatsJSON.writeAtomically(data, to: url)
    }

    // MARK: The loop

    /// Trains until the run passes, a budget ends, it is stopped, or it fails.
    func train() -> RunOutcome {
        do {
            state = .training
            writeStatus(force: true)
            if progress.updatesPerformed == 0 { decideWhetherToAssist() }
            while true {
                let pending = run.control.takePending()
                if pending.checkpoint {
                    try checkpoint()
                    log.write("Checkpoint written on request at update \(progress.updatesPerformed).")
                }
                if pending.evaluate, let outcome = try evaluate() { return outcome }
                if pending.stop { return try finish(.stopped, state: .stopped, message: "Stopped on request.") }
                if run.control.isPaused {
                    enterPause()
                    // Keeps the status fresh: the app reads a live status that stopped updating as a crashed helper.
                    writeStatus(force: false)
                    Thread.sleep(forTimeInterval: 0.05)
                    continue
                }
                leavePause()
                if let reason = budgetReason() { return try finish(.finished(reason: reason), state: .finished, message: reason) }
                if let outcome = try performUpdate() { return outcome }
            }
        } catch let abandoned as Abandoned {
            return .failed(message: abandoned.message)
        } catch {
            log.write("Run failed: \(error)")
            state = .failed
            message = "\(error)"
            writeStatus(force: true)
            return .failed(message: "\(error)")
        }
    }

    /// Before the first update: if the untrained policy already manages the first stage's scenarios without the
    /// assist (it passes them, or survives most of every one), the assist is left off for the whole run. The assist
    /// is for characters that cannot stay up at first; given to one that can, the policy learns to lean on it.
    private func decideWhetherToAssist() {
        guard let evaluator = run.evaluator, !curriculum.isFinalStage, curriculum.assistStrength > 0,
              let report = try? evaluator.evaluate(trainer.policySnapshot, stage: curriculum.stage.name),
              !report.scenarios.isEmpty else { return }
        let standsUnaided = report.passed
            || report.scenarios.allSatisfy { ($0.metrics["survivalFraction"] ?? 0) >= 0.75 }
        guard standsUnaided else {
            log.write("The untrained policy does not manage \"\(curriculum.stage.name)\" unaided; training starts with the balance assist.")
            return
        }
        curriculum.disableAssist()
        log.write("The untrained policy already manages \"\(curriculum.stage.name)\" unaided; the balance assist is left off for this run.")
        try? record(signal: "assist-not-needed", action: "watch",
                    detail: "The untrained policy manages the first stage without the balance assist, so the assist is left off.")
    }

    /// Thrown by the abandon fault: unwinds without writing anything.
    private struct Abandoned: Error { let message: String }

    private var elapsed: Double {
        paused ? elapsedAtSegmentStart : elapsedAtSegmentStart + Self.seconds(clock.now - segmentStart)
    }

    private var totalSamples: Int { trainer.environmentSteps + progress.discardedSamples }

    private func enterPause() {
        guard !paused else { return }
        elapsedAtSegmentStart = elapsed
        paused = true
        state = .paused
        log.write("Paused at update \(progress.updatesPerformed).")
        writeStatus(force: true)
    }

    private func leavePause() {
        guard paused else { return }
        paused = false
        segmentStart = clock.now
        state = .training
        log.write("Resumed training.")
        writeStatus(force: true)
    }

    private func budgetReason() -> String? {
        if let samples = configuration.budget.maximumSamples, totalSamples >= samples {
            return "Sample budget reached (\(totalSamples) of \(samples))."
        }
        if let minutes = configuration.budget.maximumMinutes, elapsed >= minutes * 60 {
            return String(format: "Time budget reached (%.1f of %.1f minutes).", elapsed / 60, minutes)
        }
        return nil
    }

    private func finish(_ outcome: RunOutcome, state: RunStatus.State, message: String) throws -> RunOutcome {
        try checkpoint()
        self.state = state
        self.message = message
        log.write(message)
        writeStatus(force: true)
        return outcome
    }

    // MARK: One update

    private func performUpdate() throws -> RunOutcome? {
        try applyFaults()
        let assist = run.control.assistOverride ?? curriculum.assistStrength
        (environment.base as? any AssistControllable)?.assistStrength = assist
        let report = trainer.update()
        progress.updatesPerformed += 1
        let update = progress.updatesPerformed
        let counters = environment.takeCounters()
        lastSamplesPerSecond = report.samplesPerSecond
        var metricsRow = MetricsRecord(
            updateIndex: update, totalSteps: totalSamples, wallTimeSeconds: elapsed,
            meanReturn: Double(report.meanEpisodeReturn ?? .nan), meanEpisodeLength: Double(report.meanEpisodeLength ?? .nan),
            policyLoss: Double(report.policyLoss), valueLoss: Double(report.valueLoss),
            approximateKL: Double(report.approximateKL), clipFraction: Double(report.clipFraction),
            entropy: Double(report.entropy), learningRate: Double(report.learningRate),
            gradientNorm: Double(report.gradientNorm), rewardTerms: counters.rewardTermMeans,
            collectSamplesPerSecond: report.collectionSamplesPerSecond, updateSamplesPerSecond: report.updateSamplesPerSecond)
        metricsRow.work = .init(collectionSeconds: report.collectionSeconds, updateSeconds: report.updateSeconds,
                            assistStrength: Double(assist), saturationFraction: Double(counters.saturationFraction),
                            minibatches: report.minibatches, nonFiniteMinibatches: report.nonFiniteMinibatches,
                            epochsCompleted: report.epochsCompleted, completedEpisodes: report.completedEpisodes,
                            earlyStopped: report.earlyStopped, stage: curriculum.stage.name,
                            maximumKL: Double(report.maximumKL), maximumGradientNorm: Double(report.maximumGradientNorm),
                            minimumLogStd: Double(report.minimumLogStd), meanLogStd: Double(report.meanLogStd),
                            maximumLogStd: Double(report.maximumLogStd), explainedVariance: Double(report.explainedVariance))
        try metrics.append(metricsRow)
        if let value = report.meanEpisodeReturn, value.isFinite {
            progress.recentReturns.append(Double(value))
            if progress.recentReturns.count > 5 { progress.recentReturns.removeFirst() }
        }

        let observation = UpdateObservation(
            report: report, samples: trainer.rollout.sampleCount, instabilityResets: counters.instabilityResets,
            sanitizedSamples: counters.sanitizedSamples, saturationFraction: counters.saturationFraction,
            parametersFinite: trainer.parameters.allFinite)
        let decision = supervisor.observe(observation)
        try record(decision)
        switch decision.response {
        case .stop:
            return try stopForSupervisor(decision)
        case .rollBack:
            if let outcome = try rollBack(decision, toBest: false) { return outcome }
            writeStatus(force: true)
            return nil
        case .lowerLearningRate:
            ceilingRecoveryStreak = 0
            try lowerLearningRate(decision)
        case .watch, .none:
            try recoverLearningRateCeiling(after: report, healthy: decision.response == .none)
        }

        if run.evaluator == nil {
            let previousAssist = curriculum.assistStrength
            if let event = curriculum.observe(meanEpisodeLength: report.meanEpisodeLength.map(Double.init),
                                              meanReturn: report.meanEpisodeReturn.map(Double.init)) {
                try apply(event, previousAssist: previousAssist)
            }
        } else {
            // Evaluation is unassisted, so it cannot be what first lowers the assist: training statistics do.
            curriculum.annealOnTraining(meanEpisodeLength: report.meanEpisodeLength.map(Double.init),
                                        meanReturn: report.meanEpisodeReturn.map(Double.init))
            if update % configuration.evaluation.everyUpdates == 0, let outcome = try evaluate() { return outcome }
        }
        if update - lastCheckpointUpdate >= configuration.checkpoints.everyUpdates
            || elapsed - lastCheckpointElapsed >= configuration.checkpoints.everySeconds {
            try checkpoint()
        }
        if update == 1 || update % 10 == 0 {
            log.write(String(format: "update %d  samples %d  return %@  length %@  %.0f samples/s  lr %.2e  stage %@  health %@",
                             update, totalSamples, (report.meanEpisodeReturn.map(Double.init) ?? progress.recentReturns.last).map { String(format: "%.2f", $0) } ?? "-",
                             report.meanEpisodeLength.map { String(format: "%.0f", $0) } ?? "-", report.samplesPerSecond,
                             report.learningRate, curriculum.stage.name, supervisor.state.health.rawValue))
        }
        writeStatus(force: false)
        return nil
    }

    private func applyFaults() throws {
        for fault in run.control.takeFaults(afterUpdate: progress.updatesPerformed) {
            var state = trainer.state()
            switch fault {
            case .nonFiniteParameters:
                state.parameters.actor.layers[0].weights[0] = .nan
                log.write("Fault injected: NaN in the actor's weights.")
            case let .learningRate(rate, _):
                state.learningRate = rate
                state.configuration.maximumLearningRate = max(state.configuration.maximumLearningRate, rate)
                log.write("Fault injected: learning rate \(rate).")
            case let .learningRateCeiling(ceiling, _):
                state.configuration.maximumLearningRate = max(ceiling, state.configuration.minimumLearningRate)
                state.configuration.initialLearningRate = min(state.configuration.initialLearningRate, state.configuration.maximumLearningRate)
                state.learningRate = min(state.learningRate, state.configuration.maximumLearningRate)
                log.write("Fault injected: learning-rate ceiling \(ceiling).")
            case .abandon:
                _ = trainer.update()
                throw Abandoned(message: "The run was abandoned in update \(progress.updatesPerformed + 1) (fault injection).")
            }
            try restore(state, freshOptimizer: false, rebuildEnvironment: false)
        }
    }

    // MARK: Supervisor actions

    private func record(signal: String, action: String, detail: String) throws {
        try interventions.append(InterventionRecord(timeSeconds: elapsed, updateIndex: progress.updatesPerformed,
                                                    signal: signal, action: action, detail: detail))
    }

    /// Writes an intervention for each finding; a watch-level signal is written when it first appears. Findings that
    /// a rollback or learning-rate change acts on are written by that action instead, with what it did.
    private func record(_ decision: SupervisorDecision) throws {
        var watched: Set<String> = []
        let acting = decision.response == .rollBack || decision.response == .lowerLearningRate
        for finding in decision.findings where !(acting && finding.response > .watch) {
            let response = min(finding.response, decision.response == .stop ? .rollBack : decision.response)
            if response == .watch {
                watched.insert(finding.signal)
                if watchedSignals.contains(finding.signal) { continue }
            }
            let action = decision.response == .stop && finding.response >= .rollBack ? SupervisorResponse.stop : response
            try record(signal: finding.signal, action: action.actionName, detail: finding.detail)
            log.write("Supervisor: \(finding.signal) → \(action.actionName). \(finding.detail)")
        }
        watchedSignals = watched
    }

    /// One intervention per finding the action responds to, each with the finding's detail and what was done.
    private func recordAction(_ action: String, for decision: SupervisorDecision, detail: String) throws {
        let findings = decision.findings.filter { $0.response > .watch }
        for finding in findings {
            try record(signal: finding.signal, action: action, detail: "\(finding.detail) \(detail)")
        }
        if findings.isEmpty { try record(signal: "unhealthy", action: action, detail: detail) }
    }

    /// Undoes one lowering of the learning-rate ceiling once the run has been healthy for a while with the adaptive
    /// rate pressed against it (so the KL rule would go higher if it could). The ceiling never passes the configured
    /// one. Lowering is fast and raising is slow, so a run that keeps misbehaving still settles at a low ceiling.
    private func recoverLearningRateCeiling(after report: UpdateReport, healthy: Bool) throws {
        let needed = configuration.supervisor.learningRateRecoveryUpdates ?? 10
        let configured = configuration.ppo.maximumLearningRate
        let ceiling = trainer.configuration.maximumLearningRate
        guard needed > 0, healthy, ceiling < configured, report.learningRate >= 0.9 * ceiling else {
            ceilingRecoveryStreak = 0
            return
        }
        ceilingRecoveryStreak += 1
        guard ceilingRecoveryStreak >= needed else { return }
        ceilingRecoveryStreak = 0
        // In place: rebuilding the trainer would restart every environment's episode and recompile the graph.
        trainer.setLearningRateCeiling(min(ceiling / configuration.supervisor.learningRateReduction, configured))
        let detail = String(format: "Healthy for %d updates with the rate at its ceiling. Ceiling raised from %.3g to %.3g.",
                            needed, ceiling, trainer.configuration.maximumLearningRate)
        try record(signal: "learning-rate-at-ceiling", action: "raise-learning-rate", detail: detail)
        log.write("Supervisor: learning-rate-at-ceiling → \(detail)")
    }

    private func lowerLearningRate(_ decision: SupervisorDecision) throws {
        let before = trainer.configuration.maximumLearningRate
        trainer.setLearningRateCeiling(before * configuration.supervisor.learningRateReduction)
        let after = trainer.configuration.maximumLearningRate
        supervisor.loweredLearningRate()
        guard after < before else {
            // Already at the floor: there is nothing lower to try, so say so once instead of repeating a no-op.
            if !ceilingAtFloorReported {
                ceilingAtFloorReported = true
                let detail = String(format: "The learning-rate ceiling is already at its minimum (%.3g); it cannot be lowered further.", after)
                try recordAction("watch", for: decision, detail: detail)
                log.write("Supervisor: \(decision.findings.map(\.signal).joined(separator: ", ")) → \(detail)")
            }
            return
        }
        ceilingAtFloorReported = false
        let detail = String(format: "Learning-rate ceiling lowered to %.3g; rate now %.3g.", after, trainer.learningRate)
        try recordAction("lower-learning-rate", for: decision, detail: detail)
        log.write("Supervisor: \(decision.findings.map(\.signal).joined(separator: ", ")) → \(detail)")
    }

    /// Returns to the newest healthy checkpoint (or `best`) with a smaller learning rate and fresh Adam moments. The
    /// trainer's random stream and environment seed are perturbed by the rollback count, deterministically, so the
    /// run does not replay the exact rollout that went wrong.
    private func rollBack(_ decision: SupervisorDecision, toBest: Bool) throws -> RunOutcome? {
        let causes = decision.findings.filter { $0.response >= .rollBack }.map(\.signal)
        var target: (checkpoint: Checkpoint, name: String)?
        // `best` may have been saved in an earlier stage; going back to it would undo the promotion.
        if toBest, let best = try? Checkpoint.read(from: store.bestURL),
           best.progress.curriculum.stageIndex == curriculum.state.stageIndex {
            target = (best, store.bestURL.lastPathComponent)
        }
        if target == nil, let healthy = store.newestHealthy() { target = (healthy.checkpoint, healthy.url.lastPathComponent) }
        guard let target else {
            let diagnosis = "Training failed (\(causes.joined(separator: ", "))) and there is no healthy checkpoint to roll back to."
            return try stopForSupervisor(SupervisorDecision(response: .stop, findings: [], health: .failing, diagnosis: diagnosis))
        }
        let f = configuration.supervisor.rollbackLearningRateReduction
        let current = trainer.configuration
        var state = target.checkpoint.trainer
        var c = state.configuration
        // The configured minimum is a floor for the ceiling and the rate, however many rollbacks there are.
        let floor = configuration.ppo.minimumLearningRate
        c.minimumLearningRate = floor
        c.maximumLearningRate = max(current.maximumLearningRate * f, floor)
        let rate = max(min(min(state.learningRate, trainer.learningRate) * f, c.maximumLearningRate), floor)
        c.initialLearningRate = min(max(c.initialLearningRate, c.minimumLearningRate), c.maximumLearningRate)
        let number = UInt64(supervisor.state.rollbacks + 1)
        c.seed ^= number &* 0x9E37_79B9_7F4A_7C15
        state.configuration = c
        state.learningRate = rate
        state.generator = state.generator.split(number)
        progress.discardedSamples += max(0, trainer.environmentSteps - state.environmentSteps)
        let targetStage = target.checkpoint.progress.curriculum
        let stageChanged = targetStage.stageIndex != curriculum.state.stageIndex
        curriculum = Curriculum(stages: configuration.curriculum, state: targetStage)
        progress.recentReturns = target.checkpoint.progress.recentReturns
        try restore(state, freshOptimizer: true, rebuildEnvironment: stageChanged)
        supervisor.rolledBack(toUpdate: state.updateCount, causes: causes)
        let detail = String(format: "Rolled back to %@ (run update %d) with learning rate %.3g, ceiling %.3g and fresh optimiser moments.",
                            target.name, target.checkpoint.progress.updatesPerformed, rate, c.maximumLearningRate)
        try recordAction("rollback", for: decision, detail: detail)
        log.write("Supervisor: \(causes.joined(separator: ", ")) → \(detail)")
        return nil
    }

    private func stopForSupervisor(_ decision: SupervisorDecision) throws -> RunOutcome {
        let diagnosis = decision.diagnosis ?? "The supervisor stopped the run."
        try record(signal: "unrecoverable", action: "stop", detail: diagnosis)
        progress.supervisor = supervisor.state
        try checkpoint()
        state = .failed
        message = diagnosis
        log.write("Stopped by the supervisor: \(diagnosis)")
        writeStatus(force: true)
        return .stoppedBySupervisor(diagnosis: diagnosis)
    }

    // MARK: Curriculum and evaluation

    private func apply(_ event: CurriculumEvent, previousAssist: Double) throws {
        switch event {
        case let .promoted(from, to, byFallback):
            message = "Promoted from \"\(from)\" to \"\(to)\"" + (byFallback ? " on training statistics (weaker than evaluation)." : ".")
        case let .demoted(from, to):
            message = "Stepped back from \"\(from)\" to \"\(to)\" after a regression."
        }
        log.write("Curriculum: \(message ?? "")")
        let previousStage = curriculum.state.stageIndex + 1
        let restoreBest = curriculum.stages.indices.contains(previousStage) && curriculum.stages[previousStage].demotion?.restoreStageBest == true
        if case .demoted = event, restoreBest || configuration.checkpoints.recoverVerifiedPromotions == true {
            let stage = curriculum.state.stageIndex
            let saved: Checkpoint?
            do {
                saved = try restoreBest ? store.stageBest(for: stage, progress: progress) : store.verified(for: stage, progress: progress)
            } catch {
                saved = nil
                try record(signal: "verified-checkpoint-unavailable", action: "watch", detail: error.localizedDescription)
            }
            if let saved {
                // Keep the current clock, sample budget, random stream, learning-rate limits and assist state.
                // Only the learned parameters and their two normalizers come from the verified policy.
                curriculum.limitAssist(to: previousAssist)
                var state = trainer.state()
                state.parameters = saved.trainer.parameters
                state.observationNormalizer = saved.trainer.observationNormalizer
                state.returnNormalizer = saved.trainer.returnNormalizer
                try restore(state, freshOptimizer: true, rebuildEnvironment: true)
                progress.recentReturns.removeAll()
                ceilingRecoveryStreak = 0
                let detail = "Recovered \(curriculum.stage.name) from verified update \(saved.progress.updatesPerformed) with fresh Adam moments."
                try record(signal: "curriculum-regression", action: restoreBest ? "restore-stage-best" : "restore-verified-stage", detail: detail)
                log.write(detail)
                try checkpoint()
                return
            }
            try record(signal: "curriculum-regression", action: "keep-current", detail: "No matching evaluated checkpoint was available for this stage.")
        }
        try restore(trainer.state(), freshOptimizer: false, rebuildEnvironment: true)
    }

    /// Evaluates the current policy (the stage's scenarios, or the whole suite in the final stage). Returns
    /// `.passed` when the whole suite passes.
    private func evaluate() throws -> RunOutcome? {
        guard let evaluator = run.evaluator else { return nil }
        state = .evaluating
        writeStatus(force: true)
        defer { if state == .evaluating { state = .training } }
        let final = curriculum.isFinalStage
        let report: EvaluationReport
        do {
            report = try evaluator.evaluate(trainer.policySnapshot, stage: final ? nil : curriculum.stage.name)
        } catch {
            try record(signal: "evaluation-failed", action: "watch", detail: "\(error)")
            log.write("Evaluation failed: \(error)")
            return nil
        }
        progress.evaluations += 1
        let folder = RunLayout.url(RunLayout.evaluations, in: run.folder)
        try FormatsJSON.write(report, to: folder.appendingPathComponent(String(format: "update-%06d.json", progress.updatesPerformed)))
        try FormatsJSON.write(report, to: folder.appendingPathComponent("latest.json"))
        let score = Curriculum.score(report)
        progress.latestEvaluationScore = score
        let stage = curriculum.state.stageIndex
        if curriculum.stages.indices.contains(stage + 1), curriculum.stages[stage + 1].demotion?.restoreStageBest == true,
           !report.scenarios.isEmpty, score > (progress.stageBestScores?[stage] ?? -.infinity) {
            var scores = progress.stageBestScores ?? [:]
            scores[stage] = score
            progress.stageBestScores = scores
            try currentCheckpoint(healthy: progress.healthy).write(to: store.stageBestURL(stage))
        }
        let rank = Double(stage) + score
        // The best whole-suite score so far. A stage's own score is on other scenarios and is not comparable.
        let bestFinal = progress.bestWholeSuiteScore
        if final { progress.bestWholeSuiteScore = max(progress.bestWholeSuiteScore ?? 0, score) }
        log.write(String(format: "Evaluation at update %d (%@): %.0f%% of %d scenarios passed.", progress.updatesPerformed,
                         final ? "whole suite" : "stage \(curriculum.stage.name)", 100 * score, report.scenarios.count))
        if rank > (progress.bestEvaluationRank ?? -.infinity) {
            progress.bestEvaluationRank = rank
            progress.bestEvaluationScore = score
            supervisor.noteProgress()
            try store.saveBest(currentCheckpoint(healthy: progress.healthy))
        }
        if final {
            if report.passed && configuration.budget.stopOnPass != false {
                return try finish(.passed, state: .finished, message: "Passed evaluation at update \(progress.updatesPerformed).")
            }
            let decision = supervisor.observeEvaluation(score: score, best: bestFinal)
            try record(decision)
            if decision.response == .stop { return try stopForSupervisor(decision) }
            if decision.response == .rollBack {
                return try rollBack(decision, toBest: true)
            }
        }
        let evaluatedStage = curriculum.state
        let previousAssist = curriculum.assistStrength
        let event = curriculum.observe(evaluation: report)
        // The pass count toward the next stage, while it is building or has just been reset, so a run's log shows how
        // long a stage was held before it promoted.
        if event == nil, curriculum.stages.indices.contains(curriculum.state.stageIndex + 1),
           curriculum.state.consecutivePasses > 0 || evaluatedStage.consecutivePasses > 0 {
            log.write("Curriculum: \(curriculum.state.consecutivePasses) of \(curriculum.stage.promotion.consecutivePasses) "
                      + "passes in a row toward leaving \"\(curriculum.stage.name)\".")
        }
        if let event {
            if case .promoted(_, _, false) = event, configuration.checkpoints.recoverVerifiedPromotions == true {
                let index = evaluatedStage.stageIndex, update = progress.updatesPerformed
                var verified = currentCheckpoint(healthy: progress.healthy)
                verified.progress.curriculum = evaluatedStage
                try verified.write(to: store.verifiedURL(stage: index, update: update))
                var pins = progress.verifiedPromotionUpdates ?? [:]
                pins[index] = update
                progress.verifiedPromotionUpdates = pins
                try record(signal: "verified-promotion", action: "save-stage", detail: "Saved \(configuration.curriculum[index].name) at update \(update).")
            }
            try apply(event, previousAssist: previousAssist)
            if configuration.checkpoints.recoverVerifiedPromotions == true, case .promoted = event { try checkpoint() }
        }
        return nil
    }

    // MARK: Checkpoints and status

    private func currentCheckpoint(healthy: Bool) -> Checkpoint {
        var snapshot = progress
        snapshot.elapsedSeconds = elapsed
        snapshot.curriculum = curriculum.state
        snapshot.supervisor = supervisor.state
        snapshot.ceilingRecoveryStreak = ceilingRecoveryStreak
        snapshot.healthy = healthy
        return Checkpoint(trainer: trainer.state(), progress: snapshot)
    }

    /// Writes `latest` (and a healthy copy when the updates since the last checkpoint were healthy). Without an
    /// evaluator, `best` follows the smoothed training return, judged here.
    private func checkpoint() throws {
        var improved = false
        if run.evaluator == nil, !progress.recentReturns.isEmpty {
            let smoothed = progress.recentReturns.reduce(0, +) / Double(progress.recentReturns.count)
            if smoothed > (progress.bestTrainingReturn ?? -.infinity) {
                progress.bestTrainingReturn = smoothed
                supervisor.noteProgress()
                improved = true
            }
        }
        progress.healthy = supervisor.checkpointWritten()
        let checkpoint = currentCheckpoint(healthy: progress.healthy)
        progress = checkpoint.progress
        try store.save(checkpoint)
        if improved { try store.saveBest(checkpoint) }
        lastCheckpointUpdate = progress.updatesPerformed
        lastCheckpointElapsed = progress.elapsedSeconds
    }

    private func writeStatus(force: Bool) {
        let now = clock.now
        if !force, let last = lastStatusWrite, now - last < .seconds(1) { return }
        lastStatusWrite = now
        var fraction = 0.0
        if let samples = configuration.budget.maximumSamples { fraction = max(fraction, Double(totalSamples) / Double(samples)) }
        if let minutes = configuration.budget.maximumMinutes { fraction = max(fraction, elapsed / (minutes * 60)) }
        if state == .finished { fraction = 1 }
        let status = RunStatus(state: state, progress: min(fraction, 1), totalSteps: totalSamples,
                               updateIndex: progress.updatesPerformed, elapsedSeconds: elapsed,
                               samplesPerSecond: lastSamplesPerSecond, curriculumStage: curriculum.stage.name,
                               latestEvaluationScore: progress.latestEvaluationScore,
                               bestEvaluationScore: progress.bestEvaluationScore, health: supervisor.state.health,
                               message: message)
        do { try FormatsJSON.write(status, to: RunLayout.url(RunLayout.status, in: run.folder)) } catch {
            log.write("Could not write the status: \(error)")
        }
    }

    // MARK: Viewer

    private func publishFrame(_ environment: InstrumentedEnvironment) {
        if let push = run.control.takePush(), let biped = environment.base as? BipedVectorEnvironment {
            biped.push(environment: push.environment, force: push.force)
        }
        frameStep &+= 1
        guard let viewer, viewer.wantsFrame(), let provider = environment.base as? any FrameProviding else { return }
        let index = min(run.control.viewedEnvironment, environment.environmentCount - 1)
        let frame = provider.viewerFrame(environment: index)
        var positions: [Float] = []
        positions.reserveCapacity(frame.bodyPositions.count * 3)
        for p in frame.bodyPositions { positions += [p.x, p.y, p.z] }
        var orientations: [Float] = []
        orientations.reserveCapacity(frame.bodyOrientations.count * 4)
        for q in frame.bodyOrientations { orientations += [q.w, q.x, q.y, q.z] }
        var contacts: [Float] = []
        for c in frame.contactPoints.prefix(FrameLimits.maxContacts) { contacts += [c.x, c.y, c.z, 0] }
        let terms = (environment.base as? any RewardTermReporting)?.rewardTerms(environment: index).map(Float.init) ?? []
        var packet = FramePacket(step: frameStep, time: frame.time, centerOfMass: frame.centerOfMass, bodyPositions: positions,
                                 bodyOrientations: orientations, contacts: contacts,
                                 command: [frame.command.x, frame.command.y, frame.command.z], rewardTerms: terms)
        if configuration.environment.trainingCourseSeed != nil {
            packet.liveCourseSlot = index % BipedEnvironmentConfiguration.Terrain.trainingOrder.count
        }
        do { try viewer.publish(packet) } catch {
            log.write("Could not send a viewer frame: \(error)")
        }
    }

    private static func seconds(_ d: Duration) -> Double {
        Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }
}
