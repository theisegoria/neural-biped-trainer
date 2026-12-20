import Foundation
import NeuralBipedKit

/// One plotted point. `id` is unique within its series.
struct ChartPoint: Identifiable, Sendable, Equatable {
    var id: Int
    var x: Double
    var y: Double
}

/// A named series, as the charts draw it.
struct ChartSeries: Identifiable, Sendable, Equatable {
    var id: String { name }
    var name: String
    var points: [ChartPoint]
}

/// Bounded decimation for long runs: a 100,000-update run draws as fast as a short one.
enum Decimation {
    /// At most about `2 * buckets + 1` points: the series split into `buckets` equal runs of samples, each kept as its
    /// minimum and maximum in order, so spikes survive. The last sample is always kept exactly. Non-finite values are
    /// dropped. Series of `2 * buckets` points or fewer come back whole.
    static func minMax(x: [Double], y: [Double], buckets: Int) -> [ChartPoint] {
        let pairs = zip(x, y).filter { $0.0.isFinite && $0.1.isFinite }
        let buckets = max(buckets, 1)
        guard pairs.count > 2 * buckets else {
            return pairs.enumerated().map { ChartPoint(id: $0.offset, x: $0.element.0, y: $0.element.1) }
        }
        var out: [(Double, Double)] = []
        out.reserveCapacity(2 * buckets + 1)
        for b in 0..<buckets {
            let lo = b * pairs.count / buckets, hi = (b + 1) * pairs.count / buckets
            guard lo < hi else { continue }
            var minI = lo, maxI = lo
            for i in lo..<hi {
                if pairs[i].1 < pairs[minI].1 { minI = i }
                if pairs[i].1 > pairs[maxI].1 { maxI = i }
            }
            if minI == maxI { out.append(pairs[minI]) } else {
                out.append(pairs[min(minI, maxI)])
                out.append(pairs[max(minI, maxI)])
            }
        }
        if let last = pairs.last, out.last?.0 != last.0 { out.append(last) }
        return out.enumerated().map { ChartPoint(id: $0.offset, x: $0.element.0, y: $0.element.1) }
    }

    /// Bucket means on shared bucket boundaries: series decimated from the same `x` get the same `x` values, so they
    /// can be stacked. Non-finite values count as zero.
    static func mean(x: [Double], y: [Double], buckets: Int) -> [ChartPoint] {
        let n = min(x.count, y.count)
        let buckets = max(buckets, 1)
        guard n > buckets else {
            return (0..<n).map { ChartPoint(id: $0, x: x[$0], y: y[$0].isFinite ? y[$0] : 0) }
        }
        return (0..<buckets).compactMap { b in
            let lo = b * n / buckets, hi = (b + 1) * n / buckets
            guard lo < hi else { return nil }
            var sx = 0.0, sy = 0.0
            for i in lo..<hi {
                sx += x[i]
                sy += y[i].isFinite ? y[i] : 0
            }
            let count = Double(hi - lo)
            return ChartPoint(id: b, x: sx / count, y: sy / count)
        }
    }
}

/// What the Training tab charts, decimated. Built off the main thread by `MetricsColumns`.
struct TrainingChartData: Sendable, Equatable {
    var meanReturn: [ChartPoint] = []
    var episodeLength: [ChartPoint] = []
    var policyLoss: [ChartPoint] = []
    var valueLoss: [ChartPoint] = []
    var kl: [ChartPoint] = []
    var learningRate: [ChartPoint] = []
    var entropy: [ChartPoint] = []
    /// Mean policy log-std derived from `entropy` (`PolicyNoise.meanLogStd`); empty when the action count is unknown.
    var meanLogStd: [ChartPoint] = []
    var samplesPerSecond: [ChartPoint] = []
    /// Reward terms on shared x values, in first-seen order, for stacking.
    var rewardTerms: [ChartSeries] = []
    /// Updates behind the charts (before decimation).
    var updateCount = 0
    /// The x range: total environment steps.
    var lastStep: Double = 0

    var isEmpty: Bool { updateCount == 0 }
}

/// Every `MetricsRecord` of a run as columns, appended to as the log grows. Not thread-safe: owned by one actor.
struct MetricsColumns: Sendable {
    /// Update indices, ascending (a resume truncates what it repeats).
    private(set) var updates: [Int] = []
    private(set) var steps: [Double] = []
    private(set) var meanReturn: [Double] = []
    private(set) var episodeLength: [Double] = []
    private(set) var policyLoss: [Double] = []
    private(set) var valueLoss: [Double] = []
    private(set) var kl: [Double] = []
    private(set) var learningRate: [Double] = []
    private(set) var entropy: [Double] = []
    private(set) var samplesPerSecond: [Double] = []
    /// Reward term names in first-seen order, and their values per update (NaN where a record lacks the term).
    private(set) var termNames: [String] = []
    private(set) var terms: [[Double]] = []
    private(set) var last: MetricsRecord?

    var count: Int { steps.count }

    mutating func append(_ r: MetricsRecord) {
        // A resumed run repeats updates from its checkpoint: drop what the log is about to say again.
        if let lastStep = steps.last, Double(r.totalSteps) < lastStep, let cut = steps.firstIndex(where: { $0 >= Double(r.totalSteps) }) {
            truncate(to: cut)
        }
        updates.append(r.updateIndex)
        steps.append(Double(r.totalSteps))
        meanReturn.append(r.meanReturn)
        episodeLength.append(r.meanEpisodeLength)
        policyLoss.append(r.policyLoss)
        valueLoss.append(r.valueLoss)
        kl.append(r.approximateKL)
        learningRate.append(r.learningRate)
        entropy.append(r.entropy)
        samplesPerSecond.append(r.collectSamplesPerSecond)
        for name in r.rewardTerms.keys.sorted() where !termNames.contains(name) {
            termNames.append(name)
            terms.append(Array(repeating: .nan, count: steps.count - 1))
        }
        for (i, name) in termNames.enumerated() { terms[i].append(r.rewardTerms[name] ?? .nan) }
        last = r
    }

    private mutating func truncate(to n: Int) {
        updates.removeSubrange(n...)
        steps.removeSubrange(n...); meanReturn.removeSubrange(n...); episodeLength.removeSubrange(n...)
        policyLoss.removeSubrange(n...); valueLoss.removeSubrange(n...); kl.removeSubrange(n...)
        learningRate.removeSubrange(n...); entropy.removeSubrange(n...); samplesPerSecond.removeSubrange(n...)
        for i in terms.indices { terms[i].removeSubrange(n...) }
    }

    /// Total environment steps at the end of `update` (or of the last update before it that has a record); nil outside
    /// the updates recorded.
    func step(atUpdate update: Int) -> Double? {
        guard let lastUpdate = updates.last, update <= lastUpdate else { return nil }
        var low = 0, high = updates.count
        while low < high {
            let mid = (low + high) / 2
            if updates[mid] <= update { low = mid + 1 } else { high = mid }
        }
        return low > 0 ? steps[low - 1] : nil
    }

    /// The charts' data with every series decimated to about `buckets` buckets. `actionCount`
    /// (`ppo.network.actionCount`) adds the mean log-std derived from the entropy.
    func chartData(buckets: Int = 240, actionCount: Int? = nil) -> TrainingChartData {
        func mm(_ y: [Double]) -> [ChartPoint] { Decimation.minMax(x: steps, y: y, buckets: buckets) }
        return TrainingChartData(
            meanReturn: mm(meanReturn), episodeLength: mm(episodeLength), policyLoss: mm(policyLoss),
            valueLoss: mm(valueLoss), kl: mm(kl), learningRate: mm(learningRate), entropy: mm(entropy),
            meanLogStd: actionCount.map { a in mm(entropy.map { PolicyNoise.meanLogStd(entropy: $0, actionCount: a) }) } ?? [],
            samplesPerSecond: mm(samplesPerSecond),
            rewardTerms: zip(termNames, terms).map { ChartSeries(name: $0.0, points: Decimation.mean(x: steps, y: $0.1, buckets: buckets / 2)) },
            updateCount: steps.count, lastStep: steps.last ?? 0)
    }
}
