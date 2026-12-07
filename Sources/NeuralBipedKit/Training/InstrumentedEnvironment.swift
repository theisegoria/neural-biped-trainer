import Foundation

/// Wraps the task's environment for the run: counts saturated actions and unstable resets, averages the reward terms,
/// keeps non-finite values out of the learner, and lets the viewer take frames between steps. It changes nothing a
/// finite environment produces, so wrapping does not affect determinism.
final class InstrumentedEnvironment: VectorEnvironment {
    /// What the wrapper counted since the last `takeCounters()`.
    struct Counters {
        var steps = 0
        var saturatedActions = 0
        var actions = 0
        var sanitizedSamples = 0
        var instabilityResets = 0
        /// Mean of each reward term over the samples, by name.
        var rewardTermMeans: [String: Double] = [:]

        var saturationFraction: Double { actions > 0 ? Double(saturatedActions) / Double(actions) : 0 }
    }

    let base: any VectorEnvironment
    var environmentCount: Int { base.environmentCount }
    var observationCount: Int { base.observationCount }
    var actionCount: Int { base.actionCount }
    /// Called after every step, between steps, when the environment may be read (for viewer frames).
    var afterStep: ((InstrumentedEnvironment) -> Void)?

    private var counters = Counters()
    private var termSums: [Double]
    private var termSamples = 0
    private var instabilityBaseline: Int

    init(_ base: any VectorEnvironment) {
        self.base = base
        termSums = .init(repeating: 0, count: (base as? any RewardTermReporting)?.rewardTermNames.count ?? 0)
        instabilityBaseline = (base as? any InstabilityReporting)?.instabilityCount ?? 0
    }

    func reset(seed: UInt64, into buffers: StepBuffers) {
        base.reset(seed: seed, into: buffers)
        sanitize(buffers, markEnded: false)
    }

    func step(actions: [Float], into buffers: StepBuffers) {
        var saturated = 0
        for a in actions where abs(a) >= 0.99 { saturated += 1 }
        counters.saturatedActions += saturated
        counters.actions += actions.count
        base.step(actions: actions, into: buffers)
        counters.steps += 1
        sanitize(buffers, markEnded: true)
        if let reporter = base as? any RewardTermReporting, !termSums.isEmpty {
            for e in 0..<environmentCount {
                let terms = reporter.rewardTerms(environment: e)
                for (t, value) in terms.prefix(termSums.count).enumerated() where value.isFinite { termSums[t] += value }
            }
            termSamples += environmentCount
        }
        afterStep?(self)
    }

    /// The counters since the last call, and a fresh start.
    func takeCounters() -> Counters {
        var result = counters
        if let reporter = base as? any RewardTermReporting, termSamples > 0 {
            for (name, sum) in zip(reporter.rewardTermNames, termSums) { result.rewardTermMeans[name] = sum / Double(termSamples) }
        }
        if let instability = base as? any InstabilityReporting {
            result.instabilityResets = instability.instabilityCount - instabilityBaseline
            instabilityBaseline = instability.instabilityCount
        }
        counters = Counters()
        for t in termSums.indices { termSums[t] = 0 }
        termSamples = 0
        return result
    }

    /// Replaces non-finite observations and rewards with zeros and ends that environment's episode as truncated,
    /// so one bad environment cannot poison the normaliser or the batch.
    private func sanitize(_ buffers: StepBuffers, markEnded: Bool) {
        let n = buffers.observationCount
        for e in 0..<buffers.environmentCount {
            var bad = !buffers.rewards[e].isFinite
            let row = e * n
            for i in row..<(row + n) where !buffers.observations[i].isFinite {
                buffers.observations[i] = 0
                bad = true
            }
            if markEnded, buffers.terminated[e] || buffers.truncated[e] {
                for i in row..<(row + n) where !buffers.finalObservations[i].isFinite {
                    buffers.finalObservations[i] = 0
                    bad = true
                }
            }
            guard bad else { continue }
            counters.sanitizedSamples += 1
            buffers.rewards[e] = buffers.rewards[e].isFinite ? buffers.rewards[e] : 0
            if markEnded && !buffers.terminated[e] && !buffers.truncated[e] {
                buffers.truncated[e] = true
                for i in row..<(row + n) { buffers.finalObservations[i] = buffers.observations[i] }
            }
        }
    }
}
