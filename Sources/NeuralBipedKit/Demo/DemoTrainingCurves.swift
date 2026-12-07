import Foundation

/// Generates believable training curves and the supervisor's interventions for a demo run, one update at a time,
/// so even a 100,000-update run never holds all its records in memory.
///
/// Underneath is one number, the policy's skill in 0...1: a logistic curve over "effective" updates. A rollback takes
/// effective updates away, so the curves dip and recover; every metric is a noisy function of skill.
struct DemoTrainingCurves {
    struct Update {
        var metrics: MetricsRecord
        var interventions: [InterventionRecord]
        var skill: Double
    }

    static let stages = ["stand", "assisted-walk", "walk", "robust-walk"]
    static let stageThresholds = [0.15, 0.45, 0.8]
    static let initialLearningRate = 3e-4
    static let episodeCap = 1_000.0
    /// The KL above which the supervisor acts.
    static let klLimit = 0.05

    let timeline: DemoTimeline
    private var generator: SeededGenerator
    private(set) var nextUpdate = 0
    private var effective = 0.0
    private var pendingRollback = 0
    private(set) var learningRate = DemoTrainingCurves.initialLearningRate
    private(set) var wallTime = 0.0
    private(set) var stageIndex = 0
    private(set) var collectRate = 0.0
    /// Updates whose checkpoints were restored by rollbacks, in order.
    private(set) var rollbackTargets: [Int] = []

    init(timeline: DemoTimeline, seed: UInt64) {
        self.timeline = timeline
        generator = SeededGenerator(seed: seed ^ 0xC0_FFEE)
    }

    var stage: String { Self.stages[stageIndex] }

    var skill: Double {
        let planned = Double(timeline.plannedUpdates)
        return 1 / (1 + exp(-(effective - 0.3 * planned) / (0.07 * planned)))
    }

    private mutating func gaussian() -> Double { Double(generator.nextGaussian()) }

    private static func rate(_ value: Double) -> String { String(format: "%.1e", value) }

    /// Generates the next update's metrics and any interventions it triggered.
    mutating func next() -> Update {
        let k = nextUpdate
        nextUpdate += 1
        if pendingRollback > 0 {
            effective = max(0, effective - Double(pendingRollback))
            pendingRollback = 0
        }
        effective += timeline.pace
        let s = skill
        let event = timeline.events[k]
        let nonFinite = event == .failure || { if case .nonFiniteLoss = event { true } else { false } }()

        let steps = Double(timeline.stepsPerUpdate)
        collectRate = 14_200 * (1 + 0.04 * gaussian()) * (k % 97 == 13 ? 0.82 : 1)
        let updateRate = 96_000 * (1 + 0.05 * gaussian())
        wallTime += steps / collectRate + steps / updateRate

        let noise = 12 * (1 - 0.6 * s) + 4
        let meanReturn = -15 + 455 * s + noise * gaussian()
        let length = min(Self.episodeCap, max(12, Self.episodeCap * (0.04 + 0.96 * pow(s, 0.85)) * (1 + 0.03 * gaussian())))
        var kl = 0.0095 * exp(0.25 * gaussian())
        if event == .klSpike { kl = 0.065 + 0.04 * Double.random(in: 0..<1, using: &generator) }
        if k >= timeline.writtenUpdates - timeline.watchingTail { kl = 0.028 + 0.004 * gaussian() }
        var policyLoss = -0.012 + 0.006 * gaussian()
        var valueLoss = 45 * exp(-3 * s) + 1.5 + abs(gaussian())
        var gradientNorm = 0.55 + 0.25 * (1 - s) + 0.08 * abs(gaussian())
        if event == .klSpike { gradientNorm *= 4 }
        if nonFinite {
            policyLoss = .nan; valueLoss = .nan; kl = .nan; gradientNorm = .infinity
        }
        let clipFraction = kl.isFinite ? min(0.6, max(0.01, 0.08 + 4 * (kl - 0.01) + 0.01 * gaussian())) : 0.6
        let entropy = 1.35 - 0.9 * s + 0.02 * gaussian()

        func term(_ start: Double, _ end: Double, _ spread: Double) -> Double { start + (end - start) * s + spread * gaussian() }
        let terms: [RewardTerm: Double] = [
            .linearVelocityTracking: term(0.08, 0.88, 0.02), .yawRateTracking: term(0.3, 0.84, 0.02),
            .uprightness: term(0.62, 0.98, 0.01), .height: term(0.35, 0.93, 0.015), .alive: term(0.9, 1.0, 0.003),
            .actionRate: term(-0.42, -0.07, 0.01), .jointLimit: term(-0.16, -0.015, 0.004),
            .energy: term(-1.25, -0.48, 0.03), .footSlip: term(-0.32, -0.04, 0.01), .feetAirTime: term(-0.2, 0.11, 0.01),
        ]
        let metrics = MetricsRecord(
            updateIndex: k, totalSteps: (k + 1) * timeline.stepsPerUpdate, wallTimeSeconds: wallTime,
            meanReturn: meanReturn, meanEpisodeLength: length, policyLoss: policyLoss, valueLoss: valueLoss,
            approximateKL: kl, clipFraction: clipFraction, entropy: entropy, learningRate: learningRate,
            gradientNorm: gradientNorm, rewardTerms: Dictionary(uniqueKeysWithValues: terms.map { ($0.key.rawValue, $0.value) }),
            collectSamplesPerSecond: collectRate, updateSamplesPerSecond: updateRate)

        var interventions: [InterventionRecord] = []
        func intervene(_ signal: String, _ action: String, _ detail: String) {
            interventions.append(InterventionRecord(timeSeconds: wallTime, updateIndex: k, signal: signal, action: action, detail: detail))
        }
        let lowered = max(1e-5, learningRate / 2)
        switch event {
        case .klSpike:
            intervene("kl-spike", "lower-learning-rate",
                      String(format: "Approximate KL %.3f exceeded the %.2f limit (target 0.01); ", kl, Self.klLimit)
                          + "learning rate \(Self.rate(learningRate)) → \(Self.rate(lowered)).")
            learningRate = lowered
        case .nonFiniteLoss(let depth):
            let target = max(0, k - depth)
            rollbackTargets.append(target)
            intervene("non-finite-loss", "rollback",
                      "Policy and value losses were NaN (gradient norm inf). Restored the checkpoint from update \(target) "
                          + "and halved the learning rate to \(Self.rate(lowered)).")
            pendingRollback = depth
            learningRate = lowered
        case .plateau:
            intervene("return-plateau", "lower-learning-rate",
                      "Mean return changed by less than 1% over 40 updates; learning rate \(Self.rate(learningRate)) → \(Self.rate(lowered)).")
            learningRate = lowered
        case .failure:
            intervene("repeated-rollbacks", "stop-run", Self.failureDiagnosis(rollbacks: rollbackTargets, at: k, learningRate: learningRate, stage: stage))
        case nil:
            break
        }
        if !nonFinite, stageIndex < Self.stageThresholds.count, s >= Self.stageThresholds[stageIndex] {
            stageIndex += 1
            intervene("stage-gate", "advance-curriculum",
                      "Gate for '\(Self.stages[stageIndex - 1])' passed; curriculum moved to '\(Self.stages[stageIndex])'.")
        }
        return Update(metrics: metrics, interventions: interventions, skill: s)
    }

    /// The supervisor's diagnosis when it gives up.
    static func failureDiagnosis(rollbacks: [Int], at update: Int, learningRate: Double, stage: String) -> String {
        let list = rollbacks.map(String.init).joined(separator: ", ")
        let cut = Int((initialLearningRate / learningRate).rounded())
        return "Losses became non-finite \(rollbacks.count + 1) times in \(update - (rollbacks.first ?? update)) updates, "
            + "all after the curriculum reached '\(stage)' and its push perturbations; rollbacks to updates \(list) and a learning rate cut to "
            + "1/\(cut) did not help. The value loss diverges first, so the critic is the likely cause: try value "
            + "clipping at 0.2, a learning rate of 5e-5, or a gentler push-force ramp."
    }
}
