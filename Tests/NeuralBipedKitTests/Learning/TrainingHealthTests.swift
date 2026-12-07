import Foundation
import Testing
@testable import NeuralBipedKit

@Suite("Learning: training health") struct LearningHealthTests {
    /// A calm update, with small run-to-run noise. `return` sets the update's reward per step as well as the mean
    /// return of its finished episodes.
    static func report(_ i: Int, return episodeReturn: Float? = nil) -> UpdateReport {
        let wobble = Float(i % 3) * 0.05
        return UpdateReport(update: i, environmentSteps: i * 1000, policyLoss: -0.01, valueLoss: 0.5 + wobble, entropy: 2,
                            approximateKL: 0.008 + wobble * 0.01, maximumKL: 0.015, clipFraction: 0.1, gradientNorm: 0.8 + wobble,
                            maximumGradientNorm: 1.2, minibatches: 20, nonFiniteMinibatches: 0, epochsCompleted: 5,
                            earlyStopped: false, learningRateAtStart: 3e-4, learningRate: 3e-4, clipRange: 0.2, targetKL: 0.01,
                            meanLogStd: -0.5, minimumLogStd: -0.6, maximumLogStd: -0.4,
                            meanEpisodeReturn: episodeReturn ?? Float(i), meanEpisodeLength: 100, completedEpisodes: 10,
                            meanReward: episodeReturn ?? Float(i), explainedVariance: 0.8, collectionSeconds: 1, updateSeconds: 0.5,
                            collectionSamplesPerSecond: 1000, updateSamplesPerSecond: 5000, samplesPerSecond: 666)
    }

    static var calm: [UpdateReport] { (1...30).map { report($0) } }

    func signals(_ history: [UpdateReport]) -> [HealthSignal] { TrainingHealth.assess(history).findings.map(\.signal) }

    @Test func calmRunIsHealthy() {
        let a = TrainingHealth.assess(Self.calm)
        #expect(a.status == .healthy && a.action == .none && a.findings.isEmpty)
        #expect(TrainingHealth.assess([]).status == .healthy)
    }

    @Test func partialNonFiniteSkipsAndTotalNonFiniteRollsBack() {
        var h = Self.calm
        h[h.count - 1].nonFiniteMinibatches = 2
        var a = TrainingHealth.assess(h)
        #expect(a.status == .needsAdjustment && a.action == .skipUpdate)
        #expect(a.findings.first?.signal == .nonFinite(skippedMinibatches: 2, minibatches: 20))
        h[h.count - 1].nonFiniteMinibatches = 20
        h[h.count - 1].policyLoss = .nan
        a = TrainingHealth.assess(h)
        #expect(a.status == .diverged && a.action == .rollBack)
        h = Self.calm
        h[h.count - 1].meanLogStd = .infinity
        h[h.count - 1].maximumLogStd = .infinity
        #expect(TrainingHealth.assess(h).action == .rollBack)
    }

    @Test func sustainedKLLowersTheRateThenRollsBack() {
        var h = Self.calm
        for i in (h.count - 2)..<h.count { h[i].approximateKL = 0.05 }
        #expect(signals(h).isEmpty, "two updates over the bound are tolerated")
        h[h.count - 3].approximateKL = 0.05
        var a = TrainingHealth.assess(h)
        #expect(a.action == .lowerLearningRate)
        #expect(a.findings.first?.signal == .klBeyondBound(kl: 0.05, bound: 0.02, consecutiveUpdates: 3))
        for i in (h.count - 6)..<h.count { h[i].approximateKL = 0.05 }
        a = TrainingHealth.assess(h)
        #expect(a.status == .diverged && a.action == .rollBack)
    }

    @Test func valueLossAndGradientNormExplosionsAreRelativeToTheBaseline() {
        var h = Self.calm
        h[h.count - 1].valueLoss = 8          // ~14× the median of ~0.55
        var a = TrainingHealth.assess(h)
        #expect(a.action == .lowerLearningRate)
        if case .valueLossExploding(let ratio)? = a.findings.first?.signal { #expect(ratio > 10 && ratio < 20) } else { Issue.record("no value-loss signal") }
        h[h.count - 1].valueLoss = 0.6
        h[h.count - 1].gradientNorm = 200     // >100× the median
        a = TrainingHealth.assess(h)
        #expect(a.status == .diverged && a.action == .rollBack)
        // The same absolute values are fine for a run whose baseline is that large.
        var big = Self.calm.map { r -> UpdateReport in var r = r; r.valueLoss *= 20; r.gradientNorm *= 300; return r }
        big[big.count - 1].valueLoss = 8
        big[big.count - 1].gradientNorm = 200
        #expect(TrainingHealth.assess(big).findings.isEmpty)
        // Too little history: no baseline, no verdict.
        var short = Array(Self.calm.prefix(4))
        short[3].valueLoss = 100
        #expect(TrainingHealth.assess(short).findings.isEmpty)
    }

    @Test func logStdCollapseAndSaturation() {
        var h = Self.calm
        h[h.count - 1].minimumLogStd = -4
        var a = TrainingHealth.assess(h)
        #expect(a.action == .rollBack)
        #expect(a.findings.first?.signal == .logStdCollapsed(minimum: -4, drop: 3.5))
        h = Self.calm
        h[h.count - 1].maximumLogStd = 1.5
        a = TrainingHealth.assess(h)
        #expect(a.status == .needsAdjustment && a.action == .lowerLearningRate)
        #expect(a.findings.first?.signal == .logStdSaturated(maximum: 1.5, rise: 2))
    }

    @Test func returnCollapseFromRunningBest() {
        // Rises 1...30, then falls to 10 (lost 20 of a 29 gain) for two updates.
        var h = Self.calm
        h.append(Self.report(31, return: 10))
        #expect(signals(h).isEmpty, "one bad update is tolerated")
        h.append(Self.report(32, return: 9))
        let a = TrainingHealth.assess(h)
        #expect(a.status == .diverged && a.action == .rollBack)
        if case .returnCollapsed(let current, let best, _, let run)? = a.findings.first?.signal {
            #expect(current == 9 && best == 29 && run == 2)   // the best is a median of three
        } else { Issue.record("no return signal") }
        // A dip within half the gain is not a collapse.
        var mild = Self.calm
        mild.append(Self.report(31, return: 20)); mild.append(Self.report(32, return: 19))
        #expect(signals(mild).isEmpty)
    }

    /// After the environments restart, reward per step swings while they pass through the same phase together.
    /// Those updates are not a baseline, so the swing is not a collapse; a real one afterwards still is.
    @Test func rewardSwingAfterARestartIsNotACollapse() {
        var h = (1...20).map { Self.report($0, return: 0.8) }
        let swing: [Float] = [1.1, 1.0, 0.87, 0.67, 0.65, 0.66, 0.68, 0.67, 0.68, 0.68]
        for (i, r) in swing.enumerated() { h.append(Self.report(21 + i, return: r)) }
        #expect(TrainingHealth.assess(h).action == .rollBack, "judged from the start, the swing looks like a collapse")
        #expect(TrainingHealth.assess(h, rewardsAfterUpdate: 30).findings.isEmpty)
        for i in 31...40 { h.append(Self.report(i, return: 0.68 + Float(i - 30) * 0.05)) }   // learns: 0.73 … 1.18
        #expect(TrainingHealth.assess(h, rewardsAfterUpdate: 30).findings.isEmpty)
        h.append(Self.report(41, return: 0.3)); h.append(Self.report(42, return: 0.3))
        #expect(TrainingHealth.assess(h, rewardsAfterUpdate: 30).action == .rollBack)
    }

    @Test func noisyReturnIsNotACollapse() {
        // Returns as a small run reports them: a mean over a few episodes, jumping by tens between updates, with one
        // lucky spike. Later updates sit below the spike by more than half the gain, but inside the noise.
        let noisy: [Float] = [101, 119, 96, 140, 110, 157, 110, 121, 93, 118, 92, 95, 107, 94, 107]
        var h: [UpdateReport] = []
        for (i, r) in noisy.enumerated() {
            h.append(Self.report(i + 1, return: r))
            #expect(signals(h).isEmpty, "update \(i + 1)")
        }
        // The same run really collapsing is still caught.
        h.append(Self.report(16, return: 20)); h.append(Self.report(17, return: 18))
        #expect(TrainingHealth.assess(h).action == .rollBack)
    }

    @Test func mostDrasticActionWins() {
        var h = Self.calm
        h[h.count - 1].maximumLogStd = 1.5     // lower the rate
        h[h.count - 1].minimumLogStd = -4      // roll back
        let a = TrainingHealth.assess(h)
        #expect(a.findings.count == 2 && a.action == .rollBack && a.status == .diverged)
    }
}
