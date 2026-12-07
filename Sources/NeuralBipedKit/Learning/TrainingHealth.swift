import Foundation

/// How a run is doing after its latest update.
public enum HealthStatus: Int, Codable, Sendable, Comparable {
    case healthy, needsAdjustment, diverged
    public static func < (a: HealthStatus, b: HealthStatus) -> Bool { a.rawValue < b.rawValue }
}

/// What a supervisor should do, from least to most drastic.
public enum RecommendedAction: Int, Codable, Sendable, Comparable {
    case none
    /// Discard the update just made and continue from the state before it.
    case skipUpdate
    /// Keep going with a smaller learning rate.
    case lowerLearningRate
    /// Return to the last healthy checkpoint (with a smaller step and fresh optimiser state).
    case rollBack
    public static func < (a: RecommendedAction, b: RecommendedAction) -> Bool { a.rawValue < b.rawValue }
}

/// A specific problem found in the latest update.
public enum HealthSignal: Codable, Sendable, Equatable {
    /// Some (or all) minibatches were skipped as non-finite, or a reported figure is non-finite.
    case nonFinite(skippedMinibatches: Int, minibatches: Int)
    /// Mean KL above `bound` for `consecutiveUpdates` updates in a row.
    case klBeyondBound(kl: Float, bound: Float, consecutiveUpdates: Int)
    /// Value loss is `ratio` times its running baseline (median of recent updates).
    case valueLossExploding(ratio: Float)
    /// Gradient norm is `ratio` times its running baseline.
    case gradientNormExploding(ratio: Float)
    /// The smallest log-std has fallen `drop` nats below the run's starting mean log-std.
    case logStdCollapsed(minimum: Float, drop: Float)
    /// The largest log-std has risen `rise` nats above the run's starting mean log-std.
    case logStdSaturated(maximum: Float, rise: Float)
    /// Mean episode return has lost `fraction` of the run's gain from its first value to its best, for
    /// `consecutiveUpdates` updates in a row.
    case returnCollapsed(current: Float, best: Float, fraction: Float, consecutiveUpdates: Int)
}

public struct HealthFinding: Codable, Sendable, Equatable {
    public var signal: HealthSignal
    public var status: HealthStatus
    public var action: RecommendedAction
}

public struct HealthAssessment: Codable, Sendable, Equatable {
    /// The most severe status among the findings (healthy when there are none).
    public var status: HealthStatus
    /// The most drastic action among the findings.
    public var action: RecommendedAction
    public var findings: [HealthFinding]
}

/// Thresholds, all relative to the run's own statistics or to the KL target the run reports.
public struct HealthThresholds: Codable, Sendable, Equatable {
    /// KL bound as a multiple of the report's `targetKL`.
    public var klBoundMultiple: Float = 2
    /// Consecutive updates over the KL bound before it is flagged (lower the rate), and twice this to roll back.
    public var klConsecutiveUpdates: Int = 3
    /// Updates in the running baseline for value loss and gradient norm.
    public var baselineWindow: Int = 20
    /// Updates needed before a baseline is trusted.
    public var minimumBaselineUpdates: Int = 5
    /// Ratio to the baseline that asks for a lower learning rate.
    public var explosionRatio: Float = 10
    /// Ratio to the baseline that asks for a rollback.
    public var divergenceRatio: Float = 100
    /// Nats the smallest log-std may fall below the starting mean before the policy counts as collapsed.
    public var logStdCollapseDrop: Float = 3
    /// Nats the largest log-std may rise above the starting mean before it counts as saturated.
    public var logStdSaturationRise: Float = 1.5
    /// Fraction of the gain in reward per step (starting level to best level) lost before it counts as collapsed.
    public var returnDropFraction: Float = 0.5
    /// Consecutive updates the return must stay collapsed.
    public var returnConsecutiveUpdates: Int = 2
    /// The fall must also exceed this many standard deviations of the return's usual change between updates
    /// (3 when unset; optional so that runs saved before it existed still load).
    public var returnNoiseMultiple: Float? = 3
    /// The fall must also exceed this fraction of the best level (0.25 when unset).
    public var returnLevelFraction: Float? = 0.25

    public init() {}
}

/// Pure classification of a run from its update history. The supervisor that acts on it is separate.
public enum TrainingHealth {
    /// Assesses the last report of `history` (oldest first) against the reports before it. The reward-collapse rule
    /// looks only at reports whose `update` is after `rewardsAfterUpdate`: see `Supervisor.environmentRestarted`.
    public static func assess(_ history: [UpdateReport], thresholds t: HealthThresholds = HealthThresholds(),
                              rewardsAfterUpdate: Int = 0) -> HealthAssessment {
        guard let latest = history.last else { return HealthAssessment(status: .healthy, action: .none, findings: []) }
        var findings: [HealthFinding] = []
        func flag(_ signal: HealthSignal, _ status: HealthStatus, _ action: RecommendedAction) {
            findings.append(HealthFinding(signal: signal, status: status, action: action))
        }

        // Non-finite values.
        if !latest.isFinite {
            let lost = latest.nonFiniteMinibatches >= latest.minibatches
                || ![latest.meanLogStd, latest.minimumLogStd, latest.maximumLogStd].allSatisfy(\.isFinite)
            flag(.nonFinite(skippedMinibatches: latest.nonFiniteMinibatches, minibatches: latest.minibatches),
                 lost ? .diverged : .needsAdjustment, lost ? .rollBack : .skipUpdate)
        }

        // KL beyond its bound for several updates.
        var klRun = 0
        for r in history.reversed() {
            guard r.approximateKL.isFinite, r.approximateKL > t.klBoundMultiple * r.targetKL else { break }
            klRun += 1
        }
        if klRun >= t.klConsecutiveUpdates {
            let rollBack = klRun >= 2 * t.klConsecutiveUpdates
            flag(.klBeyondBound(kl: latest.approximateKL, bound: t.klBoundMultiple * latest.targetKL, consecutiveUpdates: klRun),
                 rollBack ? .diverged : .needsAdjustment, rollBack ? .rollBack : .lowerLearningRate)
        }

        // Value loss and gradient norm against the median of the preceding window.
        let previous = history.dropLast().suffix(t.baselineWindow)
        func explosion(_ value: Float, _ past: [Float], _ make: (Float) -> HealthSignal) {
            let finite = past.filter { $0.isFinite && $0 > 0 }
            guard finite.count >= t.minimumBaselineUpdates, value.isFinite, let baseline = median(finite) else { return }
            let ratio = value / baseline
            if ratio >= t.divergenceRatio { flag(make(ratio), .diverged, .rollBack) }
            else if ratio >= t.explosionRatio { flag(make(ratio), .needsAdjustment, .lowerLearningRate) }
        }
        explosion(latest.valueLoss, previous.map(\.valueLoss)) { .valueLossExploding(ratio: $0) }
        explosion(latest.gradientNorm, previous.map(\.gradientNorm)) { .gradientNormExploding(ratio: $0) }

        // log-std relative to where the run started.
        if let start = history.first(where: { $0.meanLogStd.isFinite })?.meanLogStd {
            let drop = start - latest.minimumLogStd
            if latest.minimumLogStd.isFinite, drop > t.logStdCollapseDrop {
                flag(.logStdCollapsed(minimum: latest.minimumLogStd, drop: drop), .diverged, .rollBack)
            }
            let rise = latest.maximumLogStd - start
            if latest.maximumLogStd.isFinite, rise > t.logStdSaturationRise {
                flag(.logStdSaturated(maximum: latest.maximumLogStd, rise: rise), .needsAdjustment, .lowerLearningRate)
            }
        }

        // Reward per step falling sharply from its running best. It is judged on the mean reward of every sample
        // in the update, not on the returns of the episodes that happened to end in it: those are a handful, and
        // whether they were falls or time limits decides their mean more than the policy does. The best and the
        // starting level are medians of three updates, and a fall counts only when it is more than half the gain,
        // well outside the usual change from one update to the next, and a real share of the best level.
        let rewards = history.filter { $0.update > rewardsAfterUpdate }.map(\.meanReward).filter(\.isFinite)
        if rewards.count >= 4 {
            let steps = zip(rewards.dropFirst(), rewards).map { abs($0 - $1) }
            let noise = 1.4826 * (median(steps) ?? 0) / Float(2).squareRoot()
            let first = median(Array(rewards.prefix(3))) ?? rewards[0]
            var best = first, collapsedRun = 0, fraction: Float = 0
            for (i, r) in rewards.enumerated() {
                if i >= 2, let smoothed = median(Array(rewards[(i - 2)...i])) { best = max(best, smoothed) }
                let gain = best - first
                let fall = best - r
                let lost = gain > 0 ? fall / gain : 0
                if gain > 0, lost > t.returnDropFraction, fall > (t.returnNoiseMultiple ?? 3) * noise,
                   fall > (t.returnLevelFraction ?? 0.25) * abs(best) {
                    collapsedRun += 1; fraction = lost
                } else { collapsedRun = 0 }
            }
            if collapsedRun >= t.returnConsecutiveUpdates, let current = rewards.last {
                flag(.returnCollapsed(current: current, best: best, fraction: fraction, consecutiveUpdates: collapsedRun),
                     .diverged, .rollBack)
            }
        }

        return HealthAssessment(status: findings.map(\.status).max() ?? .healthy,
                                action: findings.map(\.action).max() ?? .none, findings: findings)
    }

    private static func median(_ values: [Float]) -> Float? {
        guard !values.isEmpty else { return nil }
        let s = values.sorted()
        return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
    }
}
