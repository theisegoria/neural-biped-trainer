import Foundation

/// Environment settings a curriculum stage replaces. A nil field keeps the run's environment setting.
///
/// Locking joint groups is not offered: the environment has no way to hold joints at a fixed target yet.
public struct StageOverrides: Codable, Sendable, Equatable {
    public var commands: BipedEnvironmentConfiguration.Commands?
    /// Push force range in newtons; `0...0` disables pushes.
    public var pushForceNewtons: ClosedRange<Double>?
    public var randomization: BipedEnvironmentConfiguration.DomainRandomization?

    public init(commands: BipedEnvironmentConfiguration.Commands? = nil, pushForceNewtons: ClosedRange<Double>? = nil,
                randomization: BipedEnvironmentConfiguration.DomainRandomization? = nil) {
        self.commands = commands
        self.pushForceNewtons = pushForceNewtons
        self.randomization = randomization
    }

    /// `base` with these overrides applied and the assist set to `assist`.
    public func applied(to base: BipedEnvironmentConfiguration, assist: Double) -> BipedEnvironmentConfiguration {
        var copy = base
        if let commands { copy.commands = commands }
        if let pushForceNewtons { copy.pushes.forceNewtons = pushForceNewtons }
        if let randomization { copy.randomization = randomization }
        copy.assistStrength = assist
        return copy
    }
}

/// Balance assist within a stage: it starts at `start` and anneals towards `end` as competence grows (it never rises
/// within a stage). The final stage's must be zero throughout.
///
/// Two things lower it. An evaluation, which runs unassisted, sets it no higher than `strength(competence:)` of the
/// fraction passed. Training with the assist on lowers it one step of `trainingSteps` at a time, each time an
/// update's episodes meet the stage's training thresholds: the policy copes at this level, so it gets less. Without
/// the second, a policy that stands only with full assist would never pass an unassisted evaluation and the assist
/// would never come down.
public struct AssistSchedule: Codable, Sendable, Equatable {
    public var start: Double
    public var end: Double

    public init(start: Double, end: Double) {
        self.start = start
        self.end = end
    }

    public static let off = AssistSchedule(start: 0, end: 0)

    /// Updates meeting the training thresholds that take the assist from `start` to `end`.
    public static let trainingSteps = 20

    /// The assist one training step below `current`, not below `end`.
    public func lowered(from current: Double) -> Double {
        max(end, current - (start - end) / Double(Self.trainingSteps))
    }

    /// The assist at a competence in 0...1.
    public func strength(competence: Double) -> Double {
        start + (end - start) * min(max(competence, 0), 1)
    }
}

/// Promotion when no evaluator is available: training statistics over consecutive updates. This is weaker than
/// evaluation (it is measured with the assist on, on the training distribution) and the run says so when it uses it.
public struct TrainingThresholds: Codable, Sendable, Equatable {
    /// Mean episode length in control steps.
    public var minimumMeanEpisodeLength: Double?
    /// Mean undiscounted episode return.
    public var minimumMeanReturn: Double?
    public var consecutiveUpdates: Int

    public init(minimumMeanEpisodeLength: Double? = nil, minimumMeanReturn: Double? = nil, consecutiveUpdates: Int = 5) {
        self.minimumMeanEpisodeLength = minimumMeanEpisodeLength
        self.minimumMeanReturn = minimumMeanReturn
        self.consecutiveUpdates = consecutiveUpdates
    }

    /// Competence in 0...1: the episode-length ratio when a length is set, otherwise 1 once the return is reached.
    func competence(meanEpisodeLength: Double, meanReturn: Double) -> Double {
        if let length = minimumMeanEpisodeLength, length > 0 { return min(max(meanEpisodeLength / length, 0), 1) }
        if let target = minimumMeanReturn { return meanReturn >= target ? 1 : 0 }
        return 0
    }

    func met(meanEpisodeLength: Double, meanReturn: Double) -> Bool {
        guard minimumMeanEpisodeLength != nil || minimumMeanReturn != nil else { return false }
        if let length = minimumMeanEpisodeLength, meanEpisodeLength < length { return false }
        if let target = minimumMeanReturn, meanReturn < target { return false }
        return true
    }
}

/// When a stage is passed.
public struct PromotionRule: Codable, Sendable, Equatable {
    /// Fraction of stage scenarios required for promotion; nil requires the whole stage to pass.
    public var minimumScore: Double?
    /// Evaluations of the stage's scenarios that must pass in a row.
    public var consecutivePasses: Int
    /// Used only when the run has no evaluator.
    public var fallback: TrainingThresholds?

    public init(consecutivePasses: Int = 2, fallback: TrainingThresholds? = nil) {
        self.consecutivePasses = consecutivePasses
        self.fallback = fallback
    }
}

/// When a stage steps back to the one before it: the fraction passed of the scenarios it was promoted on (of all
/// its scenarios when those are not known) stays below `scoreBelow` for `consecutiveEvaluations` evaluations. Without an evaluator: the mean episode length stays below
/// half of the previous stage's fallback length for `consecutiveEvaluations × 5` updates.
public struct DemotionRule: Codable, Sendable, Equatable {
    /// On regression, recover the highest independently evaluated score in the destination stage.
    public var restoreStageBest: Bool?
    public var scoreBelow: Double
    public var consecutiveEvaluations: Int

    public init(scoreBelow: Double = 0.25, consecutiveEvaluations: Int = 3) {
        self.scoreBelow = scoreBelow
        self.consecutiveEvaluations = consecutiveEvaluations
    }
}

/// One stage of a competence-based curriculum.
public struct CurriculumStage: Codable, Sendable, Equatable {
    /// Passed to the evaluator as the stage whose scenarios gate promotion.
    public var name: String
    public var overrides: StageOverrides
    public var assist: AssistSchedule
    public var promotion: PromotionRule
    /// nil: this stage never steps back.
    public var demotion: DemotionRule?

    public init(name: String, overrides: StageOverrides = StageOverrides(), assist: AssistSchedule = .off,
                promotion: PromotionRule = PromotionRule(), demotion: DemotionRule? = DemotionRule()) {
        self.name = name
        self.overrides = overrides
        self.assist = assist
        self.promotion = promotion
        self.demotion = demotion
    }

    /// Assisted standing (no commands or pushes, assist 1 → 0.3), assisted walking (gentle commands and pushes,
    /// assist 0.3 → 0), then the full task with no assist. Without an evaluator, the first two are passed by mean
    /// episode length: half and then 60% of the episode.
    public static func locomotionDefaults(environment: BipedEnvironmentConfiguration, episodeSteps: Double) -> [CurriculumStage] {
        var still = BipedEnvironmentConfiguration.Commands()
        still.forwardVelocity = 0...0
        still.lateralVelocity = 0...0
        still.yawRate = 0...0
        still.standingProbability = 1
        var gentle = BipedEnvironmentConfiguration.Commands()
        gentle.forwardVelocity = 0...0.5
        gentle.lateralVelocity = -0.1...0.1
        gentle.yawRate = -0.3...0.3
        var mild = BipedEnvironmentConfiguration.DomainRandomization()
        mild.massScale = 0.95...1.05
        mild.frictionScale = 0.9...1.1
        mild.stiffnessScale = 0.95...1.05
        mild.dampingScale = 0.9...1.1
        return [
            CurriculumStage(name: "assisted-standing",
                            overrides: StageOverrides(commands: still, pushForceNewtons: 0...0, randomization: mild),
                            assist: AssistSchedule(start: 1, end: 0.3),
                            promotion: PromotionRule(fallback: TrainingThresholds(minimumMeanEpisodeLength: 0.5 * episodeSteps)),
                            demotion: nil),
            CurriculumStage(name: "assisted-walking",
                            overrides: StageOverrides(commands: gentle, pushForceNewtons: 0...50, randomization: mild),
                            assist: AssistSchedule(start: 0.3, end: 0),
                            promotion: PromotionRule(fallback: TrainingThresholds(minimumMeanEpisodeLength: 0.6 * episodeSteps))),
            CurriculumStage(name: "walking", assist: .off, promotion: PromotionRule()),
        ]
    }

    /// Problems with a list of stages.
    static func issues(_ stages: [CurriculumStage], environment: BipedEnvironmentConfiguration, evaluatorAvailable: Bool,
                       episodeSteps: Double) -> [ConfigurationIssue] {
        var issues: [ConfigurationIssue] = []
        func error(_ field: String, _ message: String, fix: String? = nil) { issues.append(.init(.error, field, message, fix: fix)) }
        var names = Set<String>()
        for (index, stage) in stages.enumerated() {
            let field = "curriculum[\(index)]"
            let last = index == stages.count - 1
            if stage.name.isEmpty { error("\(field).name", "is empty.") }
            if !names.insert(stage.name).inserted { error("\(field).name", "\"\(stage.name)\" is used by two stages.") }
            let a = stage.assist
            if !(0...1).contains(a.start) || !(0...1).contains(a.end) {
                error("\(field).assist", "assist strengths must lie in 0...1.")
            }
            if a.end > a.start { error("\(field).assist", "the assist must anneal downwards (end ≤ start).") }
            if last && (a.start != 0 || a.end != 0) {
                error("\(field).assist", "the final stage must have no assist, so the policy is trained for how it is evaluated.",
                      fix: "Set its assist to start 0, end 0, or add an unassisted final stage.")
            }
            if let score = stage.promotion.minimumScore, !(0...1).contains(score) {
                error("\(field).promotion.minimumScore", "must lie in 0...1.")
            }
            if stage.promotion.consecutivePasses < 1 { error("\(field).promotion.consecutivePasses", "must be at least 1.") }
            if let demotion = stage.demotion {
                if demotion.consecutiveEvaluations < 1 { error("\(field).demotion.consecutiveEvaluations", "must be at least 1.") }
                if !(0...1).contains(demotion.scoreBelow) { error("\(field).demotion.scoreBelow", "must lie in 0...1.") }
            }
            if let fallback = stage.promotion.fallback {
                if fallback.consecutiveUpdates < 1 { error("\(field).promotion.fallback.consecutiveUpdates", "must be at least 1.") }
                if let length = fallback.minimumMeanEpisodeLength, length > episodeSteps {
                    error("\(field).promotion.fallback.minimumMeanEpisodeLength",
                          "\(Int(length)) steps can never be reached: episodes end after \(Int(episodeSteps)) steps.",
                          fix: "Use at most \(Int(episodeSteps)) steps, or lengthen environment.episodeSeconds.")
                }
            }
            if !last && !evaluatorAvailable {
                let f = stage.promotion.fallback
                if f == nil || (f?.minimumMeanEpisodeLength == nil && f?.minimumMeanReturn == nil) {
                    error("\(field).promotion", "stage \"\(stage.name)\" can never be passed: there is no evaluator and no fallback threshold.",
                          fix: "Add promotion.fallback thresholds, or run with an evaluator.")
                }
            }
            let applied = stage.overrides.applied(to: environment, assist: 0)
            do { try applied.validate() } catch let e as BipedError {
                error("\(field).overrides", e.message, fix: e.recovery)
            } catch {
                issues.append(.init(.error, "\(field).overrides", "\(error)"))
            }
            if let c = stage.overrides.commands,
               [c.forwardVelocity, c.lateralVelocity, c.yawRate].contains(where: { !$0.lowerBound.isFinite || !$0.upperBound.isFinite }) {
                error("\(field).overrides.commands", "command ranges must be finite.")
            }
        }
        return issues
    }
}

/// Where a curriculum stands. Saved in every checkpoint.
public struct CurriculumState: Codable, Sendable, Equatable {
    public var stageIndex = 0
    public var consecutivePasses = 0
    public var consecutiveFailures = 0
    /// Consecutive updates meeting the fallback thresholds (no evaluator).
    public var fallbackStreak = 0
    /// Consecutive updates below the demotion fallback (no evaluator).
    public var regressionStreak = 0
    /// The lowest assist reached in this stage; the assist never rises within a stage.
    public var assist: Double
    public var promotions = 0
    public var demotions = 0
    /// Set when the run found, before training, that the untrained policy already manages the first stage unaided:
    /// the assist is then left off for the whole run. `nil` in checkpoints written before this existed.
    public var assistDisabled: Bool?
    /// The scenarios of the evaluation that promoted the run into this stage. Stepping back is judged on these:
    /// what the policy had learned, not what this stage is still teaching. `nil` after a promotion on training
    /// statistics, after a step back, and in checkpoints written before this existed.
    public var promotedOn: [String]?

    public init(assist: Double) {
        self.assist = assist
    }
}

/// What a curriculum observation changed.
public enum CurriculumEvent: Sendable, Equatable {
    case promoted(from: String, to: String, byFallback: Bool)
    case demoted(from: String, to: String)
}

/// Competence-based curriculum over ordered stages. An empty stage list behaves as one final stage named
/// "default" with no overrides and no assist.
public struct Curriculum: Sendable, Equatable {
    public let stages: [CurriculumStage]
    public private(set) var state: CurriculumState

    public init(stages: [CurriculumStage], state: CurriculumState? = nil) {
        self.stages = stages.isEmpty ? [CurriculumStage(name: "default", demotion: nil)] : stages
        self.state = state ?? CurriculumState(assist: self.stages[0].assist.start)
        self.state.stageIndex = min(max(self.state.stageIndex, 0), self.stages.count - 1)
    }

    public var stage: CurriculumStage { stages[state.stageIndex] }
    public var isFinalStage: Bool { state.stageIndex == stages.count - 1 }
    /// The assist to train with: zero in the final stage, whatever the schedule says.
    public var assistStrength: Double { isFinalStage || state.assistDisabled == true ? 0 : state.assist }

    /// A verified policy recovery must never raise the effective support used on the preceding update.
    mutating func limitAssist(to previousStrength: Double) {
        state.assist = min(state.assist, previousStrength)
    }

    /// Leaves the balance assist off for the rest of the run. An assist the character does not need teaches the
    /// policy to lean on it: measured on the built-in humanoid, which stands unaided before any training, 90
    /// seconds of training with the assist cut unassisted survival from 10 s to about 2 s, and without it survival
    /// stayed at 8 to 10 s.
    public mutating func disableAssist() { state.assistDisabled = true }

    /// The environment configuration for the current stage.
    public func environment(base: BipedEnvironmentConfiguration) -> BipedEnvironmentConfiguration {
        stage.overrides.applied(to: base, assist: assistStrength)
    }

    /// Takes an evaluation of the current stage's scenarios (or of the whole suite in the final stage).
    public mutating func observe(evaluation report: EvaluationReport) -> CurriculumEvent? {
        let score = Self.score(report)
        anneal(competence: score)
        if report.passed || (!isFinalStage && stage.promotion.minimumScore.map { score >= $0 } == true) {
            state.consecutivePasses += 1
            state.consecutiveFailures = 0
        } else {
            state.consecutivePasses = 0
        }
        // A stage is stepped back from when the policy loses what it was promoted on. A low score on the stage's
        // new scenarios is the stage doing its work, not a regression.
        var retained = score
        if let names = state.promotedOn {
            let earlier = report.scenarios.filter { names.contains($0.name) }
            if !earlier.isEmpty { retained = Double(earlier.filter(\.passed).count) / Double(earlier.count) }
        }
        if let demotion = stage.demotion, retained < demotion.scoreBelow {
            state.consecutiveFailures += 1
        } else {
            state.consecutiveFailures = 0
        }
        if !isFinalStage, state.consecutivePasses >= stage.promotion.consecutivePasses {
            let event = move(by: 1, byFallback: false)
            state.promotedOn = report.scenarios.map(\.name)
            return event
        }
        if let demotion = stage.demotion, state.stageIndex > 0, state.consecutiveFailures >= demotion.consecutiveEvaluations {
            return move(by: -1, byFallback: false)
        }
        return nil
    }

    /// Takes one update's training statistics. Used only when there is no evaluator; `nil` statistics (no episode
    /// finished in the update) change nothing.
    public mutating func observe(meanEpisodeLength: Double?, meanReturn: Double?) -> CurriculumEvent? {
        guard let length = meanEpisodeLength, let value = meanReturn else { return nil }
        annealOnTraining(meanEpisodeLength: length, meanReturn: value)
        if let fallback = stage.promotion.fallback {
            if fallback.met(meanEpisodeLength: length, meanReturn: value) {
                state.fallbackStreak += 1
            } else {
                state.fallbackStreak = 0
            }
            if !isFinalStage, state.fallbackStreak >= fallback.consecutiveUpdates { return move(by: 1, byFallback: true) }
        }
        if let demotion = stage.demotion, state.stageIndex > 0,
           let previous = stages[state.stageIndex - 1].promotion.fallback?.minimumMeanEpisodeLength {
            state.regressionStreak = length < previous / 2 ? state.regressionStreak + 1 : 0
            if state.regressionStreak >= demotion.consecutiveEvaluations * 5 { return move(by: -1, byFallback: true) }
        }
        return nil
    }

    /// Lowers the assist one step when an update's finished episodes meet the stage's training thresholds. Called
    /// for every update, with or without an evaluator; it never promotes.
    public mutating func annealOnTraining(meanEpisodeLength: Double?, meanReturn: Double?) {
        guard !isFinalStage, let length = meanEpisodeLength, let value = meanReturn,
              let fallback = stage.promotion.fallback, fallback.met(meanEpisodeLength: length, meanReturn: value) else { return }
        state.assist = min(state.assist, stage.assist.lowered(from: state.assist))
    }

    /// Fraction of scenarios passed, 0 for an empty report.
    public static func score(_ report: EvaluationReport) -> Double {
        report.scenarios.isEmpty ? 0 : Double(report.scenarios.filter(\.passed).count) / Double(report.scenarios.count)
    }

    private mutating func anneal(competence: Double) {
        state.assist = min(state.assist, stage.assist.strength(competence: competence))
    }

    private mutating func move(by step: Int, byFallback: Bool) -> CurriculumEvent {
        let from = stage.name
        state.stageIndex += step
        state.consecutivePasses = 0
        state.consecutiveFailures = 0
        state.fallbackStreak = 0
        state.regressionStreak = 0
        state.assist = stage.assist.start
        state.promotedOn = nil
        if step > 0 {
            state.promotions += 1
            return .promoted(from: from, to: stage.name, byFallback: byFallback)
        }
        state.demotions += 1
        return .demoted(from: from, to: stage.name)
    }
}
