import Foundation

/// Supervisor thresholds and responses. Learning signals come from `TrainingHealth` (thresholds relative to the run's
/// own statistics); the rest are computed by the run.
public struct SupervisorConfiguration: Codable, Sendable, Equatable {
    public var health = HealthThresholds()
    /// Factor applied to the learning-rate ceiling when the supervisor lowers it.
    public var learningRateReduction: Float = 0.5
    /// Factor applied to the learning rate and its ceiling on a rollback.
    public var rollbackLearningRateReduction: Float = 0.5
    /// Healthy updates in a row, with the learning rate held against a lowered ceiling, after which the ceiling is
    /// raised one step back toward the configured one. Without this a noisy stretch early in a run would cap the
    /// rate for the rest of it. `nil` (run files written before this setting) means 10; 0 never raises it.
    public var learningRateRecoveryUpdates: Int? = 10
    /// Updates after the environments restart before reward per step is used as a collapse baseline (10 when unset).
    public var settlingUpdates: Int? = 10
    /// Updates after a learning-rate change during which another change for the same reason is only watched.
    public var cooldownUpdates = 3
    /// Rollbacks without a new best (score or return) before the run stops itself.
    public var maximumRollbacksWithoutProgress = 3
    /// Samples per second below this fraction of the recent median is noted.
    public var samplesPerSecondDropFraction = 0.5
    public var samplesPerSecondWindow = 10
    /// Unstable-physics resets per collected sample above which the run notes it.
    public var instabilityRate = 0.001
    /// Fraction of action values within 1% of ±1 that is noted...
    public var saturationWatchFraction = 0.5
    /// ...and that, held for `saturationConsecutiveUpdates`, lowers the learning-rate ceiling.
    public var saturationAdjustFraction = 0.85
    public var saturationConsecutiveUpdates = 5
    /// An evaluation score this far below the best, `evaluationRegressionConsecutive` times in a row, rolls back to
    /// the best checkpoint.
    public var evaluationRegression = 0.25
    public var evaluationRegressionConsecutive = 2
    /// Healthy updates in a row after which a recovering run counts as healthy again.
    public var healthyUpdatesToRecover = 5
    /// Update reports kept for the health assessment (the first report is kept as well, as its baseline).
    public var historyWindow = 50

    public init() {}

    func issues() -> [ConfigurationIssue] {
        var issues: [ConfigurationIssue] = []
        func error(_ field: String, _ message: String) { issues.append(.init(.error, "supervisor.\(field)", message)) }
        if !(learningRateReduction > 0 && learningRateReduction < 1) { error("learningRateReduction", "must lie in (0, 1).") }
        if !(rollbackLearningRateReduction > 0 && rollbackLearningRateReduction < 1) {
            error("rollbackLearningRateReduction", "must lie in (0, 1).")
        }
        if maximumRollbacksWithoutProgress < 1 { error("maximumRollbacksWithoutProgress", "must be at least 1.") }
        if cooldownUpdates < 0 || samplesPerSecondWindow < 1 || saturationConsecutiveUpdates < 1
            || evaluationRegressionConsecutive < 1 || healthyUpdatesToRecover < 1 {
            error("cooldownUpdates", "counts must be positive (cooldown may be zero).")
        }
        if historyWindow < health.baselineWindow + 1 {
            error("historyWindow", "must exceed health.baselineWindow (\(health.baselineWindow)).")
        }
        return issues
    }
}

/// What one update produced, for the supervisor.
public struct UpdateObservation: Sendable, Equatable {
    public var report: UpdateReport
    /// Samples collected in this update.
    public var samples: Int
    /// Environments reset because their physics became unstable during this update.
    public var instabilityResets: Int
    /// Samples whose observation or reward was non-finite and was replaced before it reached the learner.
    public var sanitizedSamples: Int
    /// Fraction of action values within 1% of ±1.
    public var saturationFraction: Double
    /// Whether every parameter is finite after the update.
    public var parametersFinite: Bool

    public init(report: UpdateReport, samples: Int, instabilityResets: Int = 0, sanitizedSamples: Int = 0,
                saturationFraction: Double = 0, parametersFinite: Bool = true) {
        self.report = report
        self.samples = samples
        self.instabilityResets = instabilityResets
        self.sanitizedSamples = sanitizedSamples
        self.saturationFraction = saturationFraction
        self.parametersFinite = parametersFinite
    }
}

/// The supervisor's responses, from least to most drastic.
public enum SupervisorResponse: Int, Codable, Sendable, Comparable {
    case none, watch, lowerLearningRate, rollBack, stop
    public static func < (a: SupervisorResponse, b: SupervisorResponse) -> Bool { a.rawValue < b.rawValue }

    /// The name written to `InterventionRecord.action`.
    public var actionName: String {
        switch self {
        case .none: "none"
        case .watch: "watch"
        case .lowerLearningRate: "lower-learning-rate"
        case .rollBack: "rollback"
        case .stop: "stop"
        }
    }
}

/// One signal and what it calls for.
public struct SupervisorFinding: Codable, Sendable, Equatable {
    /// Written to `InterventionRecord.signal`, e.g. "kl-beyond-bound".
    public var signal: String
    public var detail: String
    public var response: SupervisorResponse
}

/// What the supervisor decided after an observation.
public struct SupervisorDecision: Sendable, Equatable {
    /// The most drastic response called for, after cooldown and the rollback limit.
    public var response: SupervisorResponse
    public var findings: [SupervisorFinding]
    public var health: RunStatus.Health
    /// Set when `response` is `.stop`: why the run cannot be recovered, in plain words.
    public var diagnosis: String?
}

/// The supervisor's memory. Saved in every checkpoint so a resumed run judges the same way.
public struct SupervisorState: Codable, Sendable, Equatable {
    /// The run's first report, kept as the baseline for log-std and return.
    public var firstReport: UpdateReport?
    /// The most recent reports, oldest first.
    public var recentReports: [UpdateReport] = []
    public var recentSamplesPerSecond: [Double] = []
    public var saturationStreak = 0
    public var evaluationRegressionStreak = 0
    public var cooldownRemaining = 0
    public var rollbacksWithoutProgress = 0
    public var rollbacks = 0
    public var learningRateReductions = 0
    public var healthyStreak = 0
    public var health = RunStatus.Health.healthy
    /// Set by any unhealthy update since the last checkpoint; a checkpoint is healthy only if it is clear.
    public var unhealthySinceCheckpoint = false
    /// The collapse rule uses updates after this one; nil in checkpoints written before it existed.
    public var collapseStartUpdate: Int?
    /// The signals behind each rollback, for the diagnosis.
    public var rollbackCauses: [String] = []

    public init() {}

    /// The reports `TrainingHealth` assesses: the first report, then the recent ones.
    var history: [UpdateReport] {
        guard let first = firstReport else { return recentReports }
        if let oldest = recentReports.first, oldest.update == first.update { return recentReports }
        return [first] + recentReports
    }
}

/// Graded responses to training health: note and watch, lower the learning-rate ceiling, roll back to the newest
/// healthy checkpoint, and stop with a diagnosis after repeated rollbacks that did not help. Pure: it decides, the
/// run acts.
public struct Supervisor: Sendable, Equatable {
    public var configuration: SupervisorConfiguration
    public var state: SupervisorState

    public init(configuration: SupervisorConfiguration, state: SupervisorState = SupervisorState()) {
        self.configuration = configuration
        self.state = state
    }

    /// Judges one update.
    public mutating func observe(_ o: UpdateObservation) -> SupervisorDecision {
        let c = configuration
        if state.firstReport == nil { state.firstReport = o.report }
        state.recentReports.append(o.report)
        if state.recentReports.count > c.historyWindow { state.recentReports.removeFirst(state.recentReports.count - c.historyWindow) }

        var findings: [SupervisorFinding] = []
        let assessment = TrainingHealth.assess(state.history, thresholds: c.health, rewardsAfterUpdate: state.collapseStartUpdate ?? 0)
        for finding in assessment.findings {
            let response: SupervisorResponse = switch finding.action {
            case .none, .skipUpdate: .watch
            case .lowerLearningRate: .lowerLearningRate
            case .rollBack: .rollBack
            }
            findings.append(Self.describe(finding.signal, response: response))
        }
        if !o.parametersFinite {
            findings.append(SupervisorFinding(signal: "non-finite-parameters",
                                              detail: "The network's parameters contain NaN or infinity.", response: .rollBack))
        }

        // Throughput against its recent level.
        // Collection only: the update's time depends on how many minibatches ran before a KL stop, which is not a
        // change in the machine.
        let sps = o.report.collectionSamplesPerSecond
        if let median = Self.median(state.recentSamplesPerSecond), state.recentSamplesPerSecond.count >= 3,
           sps.isFinite, sps < c.samplesPerSecondDropFraction * median {
            findings.append(SupervisorFinding(signal: "samples-per-second-drop",
                                              detail: String(format: "%.0f samples/s against a recent median of %.0f (thermal or memory pressure?).", sps, median),
                                              response: .watch))
        }
        if sps.isFinite {
            state.recentSamplesPerSecond.append(sps)
            if state.recentSamplesPerSecond.count > c.samplesPerSecondWindow { state.recentSamplesPerSecond.removeFirst() }
        }

        // Physics.
        if o.samples > 0, Double(o.instabilityResets) / Double(o.samples) > c.instabilityRate {
            findings.append(SupervisorFinding(signal: "environment-instability",
                                              detail: "\(o.instabilityResets) environments were reset for unstable physics in \(o.samples) samples.",
                                              response: .watch))
        }
        if o.sanitizedSamples > 0 {
            findings.append(SupervisorFinding(signal: "non-finite-observation",
                                              detail: "\(o.sanitizedSamples) samples had non-finite observations or rewards; they were zeroed and truncated.",
                                              response: .watch))
        }

        // Actions pinned at their limits.
        if o.saturationFraction > c.saturationAdjustFraction {
            state.saturationStreak += 1
        } else {
            state.saturationStreak = 0
        }
        if state.saturationStreak >= c.saturationConsecutiveUpdates {
            findings.append(SupervisorFinding(signal: "action-saturation",
                                              detail: String(format: "%.0f%% of actions at their limits for %d updates.", 100 * o.saturationFraction, state.saturationStreak),
                                              response: .lowerLearningRate))
        } else if o.saturationFraction > c.saturationWatchFraction {
            findings.append(SupervisorFinding(signal: "action-saturation",
                                              detail: String(format: "%.0f%% of actions at their limits.", 100 * o.saturationFraction),
                                              response: .watch))
        }

        let learningUnhealthy = assessment.status != .healthy || !o.parametersFinite
        return decide(findings, learningUnhealthy: learningUnhealthy)
    }

    /// Judges an evaluation score (fraction of scenarios passed) against the best so far. Only scores of the same
    /// suite are comparable; the run passes only whole-suite scores.
    public mutating func observeEvaluation(score: Double, best: Double?) -> SupervisorDecision {
        var findings: [SupervisorFinding] = []
        if let best, score < best - configuration.evaluationRegression {
            state.evaluationRegressionStreak += 1
            let response: SupervisorResponse = state.evaluationRegressionStreak >= configuration.evaluationRegressionConsecutive
                ? .rollBack : .watch
            findings.append(SupervisorFinding(signal: "evaluation-regression",
                                              detail: String(format: "Evaluation score %.2f against a best of %.2f (%d in a row).", score, best, state.evaluationRegressionStreak),
                                              response: response))
        } else {
            state.evaluationRegressionStreak = 0
        }
        return decide(findings, learningUnhealthy: false)
    }

    /// A new best score or return: rollbacks since then count as having helped.
    public mutating func noteProgress() {
        state.rollbacksWithoutProgress = 0
    }

    /// The run rolled back to the checkpoint taken after update `update` (the run's own update count): forget the
    /// reports after it, so the signals that caused the rollback do not fire again on the restored state.
    public mutating func rolledBack(toUpdate update: Int, causes: [String]) {
        state.recentReports.removeAll { $0.update > update }
        if let first = state.firstReport, first.update > update { state.firstReport = nil }
        state.rollbacks += 1
        state.rollbacksWithoutProgress += 1
        state.rollbackCauses.append(causes.joined(separator: ", "))
        state.cooldownRemaining = configuration.cooldownUpdates
        state.evaluationRegressionStreak = 0
        state.saturationStreak = 0
        state.unhealthySinceCheckpoint = false
    }

    /// The learning-rate ceiling was lowered.
    /// The environments were restarted (a new run, a resume, a rollback or a stage change), after the trainer's
    /// update `update`. They all begin an episode on the same step, so reward per step swings for a few updates as
    /// they pass through the same phase together, and a stage change also changes what is rewarded. The collapse
    /// rule starts a new baseline once that has settled.
    public mutating func environmentRestarted(afterUpdate update: Int) {
        state.collapseStartUpdate = update + (configuration.settlingUpdates ?? 10)
    }

    public mutating func loweredLearningRate() {
        state.learningRateReductions += 1
        state.cooldownRemaining = configuration.cooldownUpdates
        // The lowering gets a fresh run of updates to show an effect before saturation is flagged again.
        state.saturationStreak = 0
    }

    /// A checkpoint is being written: returns whether it is healthy, and starts a new healthy interval.
    public mutating func checkpointWritten() -> Bool {
        defer { state.unhealthySinceCheckpoint = false }
        return !state.unhealthySinceCheckpoint
    }

    private mutating func decide(_ findings: [SupervisorFinding], learningUnhealthy: Bool) -> SupervisorDecision {
        var response = findings.map(\.response).max() ?? .none
        if response == .lowerLearningRate && state.cooldownRemaining > 0 { response = .watch }
        if state.cooldownRemaining > 0 { state.cooldownRemaining -= 1 }
        var diagnosis: String?
        if response == .rollBack, state.rollbacksWithoutProgress >= configuration.maximumRollbacksWithoutProgress {
            response = .stop
            diagnosis = diagnose(findings)
        }
        if learningUnhealthy || response >= .lowerLearningRate { state.unhealthySinceCheckpoint = true }

        switch response {
        case .stop:
            state.health = .failing
            state.healthyStreak = 0
        case .rollBack, .lowerLearningRate:
            state.health = .recovering
            state.healthyStreak = 0
        case .watch:
            state.healthyStreak = 0
            if state.health == .healthy { state.health = .watching }
        case .none:
            state.healthyStreak += 1
            if state.healthyStreak >= configuration.healthyUpdatesToRecover { state.health = .healthy }
        }
        return SupervisorDecision(response: response, findings: findings, health: state.health, diagnosis: diagnosis)
    }

    private func diagnose(_ findings: [SupervisorFinding]) -> String {
        let now = findings.filter { $0.response >= .rollBack }.map(\.signal)
        let causes = (state.rollbackCauses + [now.joined(separator: ", ")]).filter { !$0.isEmpty }
        var advice: [String] = []
        let all = causes.joined(separator: ", ")
        if all.contains("non-finite") { advice.append("check the reward weights and observation scales for values that blow up") }
        if all.contains("kl") || all.contains("gradient") || all.contains("value-loss") {
            advice.append("start from a smaller initial learning rate or use fewer epochs")
        }
        if all.contains("log-std") { advice.append("raise the entropy coefficient or the initial log-std") }
        if all.contains("return-collapsed") || all.contains("evaluation-regression") {
            advice.append("make the curriculum gentler (smaller steps between stages)")
        }
        if advice.isEmpty { advice.append("inspect metrics.jsonl around the rollbacks") }
        return "Training kept failing after \(state.rollbacks) rollback\(state.rollbacks == 1 ? "" : "s") without improving "
            + "(causes: \(causes.joined(separator: "; "))). Suggested: \(advice.joined(separator: "; "))."
    }

    static func describe(_ signal: HealthSignal, response: SupervisorResponse) -> SupervisorFinding {
        func f(_ value: Float) -> String { String(format: "%.3g", value) }
        let (name, detail): (String, String) = switch signal {
        case let .nonFinite(skipped, minibatches):
            ("non-finite-loss", "\(skipped) of \(minibatches) minibatches had a non-finite loss or gradient.")
        case let .klBeyondBound(kl, bound, updates):
            ("kl-beyond-bound", "KL \(f(kl)) above its bound \(f(bound)) for \(updates) updates.")
        case let .valueLossExploding(ratio):
            ("value-loss-exploding", "Value loss is \(f(ratio))× its recent median.")
        case let .gradientNormExploding(ratio):
            ("gradient-norm-exploding", "Gradient norm is \(f(ratio))× its recent median.")
        case let .logStdCollapsed(minimum, drop):
            ("log-std-collapsed", "Smallest log-std \(f(minimum)), \(f(drop)) nats below the start.")
        case let .logStdSaturated(maximum, rise):
            ("log-std-saturated", "Largest log-std \(f(maximum)), \(f(rise)) nats above the start.")
        case let .returnCollapsed(current, best, fraction, updates):
            ("return-collapsed", "Reward per step \(f(current)) lost \(f(100 * fraction))% of its gain to the best \(f(best)) for \(updates) updates.")
        }
        return SupervisorFinding(signal: name, detail: detail, response: response)
    }

    private static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let s = values.sorted()
        return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
    }
}
