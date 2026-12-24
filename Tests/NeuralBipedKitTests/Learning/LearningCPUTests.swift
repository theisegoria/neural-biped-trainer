import Foundation
import Testing
@testable import NeuralBipedKit

@Suite("Learning (CPU)") struct LearningCPUTests {

    // MARK: GAE

    @Test func gaeMatchesHandComputedValuesWithTerminationAndTruncation() {
        // T = 3, N = 2, time-major rows t * 2 + e. γ = 0.9, λ = 0.8.
        // Env 0: terminated at t = 1. Env 1: truncated at t = 0 with bootstrap value 10.
        let rewards: [Float] = [1, 1, 2, 1, 3, 1]
        let values: [Float] = [0.5, 1, 0.5, 2, 0.5, 3]
        let terminated = [false, false, true, false, false, false]
        let truncated = [false, true, false, false, false, false]
        let bootstrap: [Float] = [0, 10, 0, 0, 0, 0]
        let last: [Float] = [1, 4]
        var adv = [Float](repeating: 0, count: 6), ret = adv
        GeneralizedAdvantage.compute(rewards: rewards, values: values, terminated: terminated, truncated: truncated,
                                     bootstrapValues: bootstrap, lastValues: last, stepCount: 3, environmentCount: 2,
                                     gamma: 0.9, lambda: 0.8, advantages: &adv, returns: &ret)
        // Env 0: t2 δ = 3 + 0.9·1 − 0.5 = 3.4; t1 (terminated) δ = 2 − 0.5 = 1.5, no carry;
        //        t0 δ = 1 + 0.9·0.5 − 0.5 = 0.95, A = 0.95 + 0.72·1.5 = 2.03.
        // Env 1: t2 δ = 1 + 0.9·4 − 3 = 1.6; t1 δ = 1 + 0.9·3 − 2 = 1.7, A = 1.7 + 0.72·1.6 = 2.852;
        //        t0 (truncated) δ = 1 + 0.9·10 − 1 = 9, no carry.
        let expected: [Float] = [2.03, 9, 1.5, 2.852, 3.4, 1.6]
        for i in 0..<6 {
            #expect(abs(adv[i] - expected[i]) < 1e-5, "advantage \(i): \(adv[i]) vs \(expected[i])")
            #expect(abs(ret[i] - (expected[i] + values[i])) < 1e-5)
        }

        // Treating the truncation as a termination changes the value target there (9 → 0 advantage).
        var advT = [Float](repeating: 0, count: 6), retT = advT
        GeneralizedAdvantage.compute(rewards: rewards, values: values, terminated: [false, true, true, false, false, false],
                                     truncated: .init(repeating: false, count: 6), bootstrapValues: bootstrap, lastValues: last,
                                     stepCount: 3, environmentCount: 2, gamma: 0.9, lambda: 0.8, advantages: &advT, returns: &retT)
        #expect(abs(advT[1]) < 1e-6)
        #expect(abs(retT[1] - 1) < 1e-6 && abs(ret[1] - 10) < 1e-5)
    }

    // MARK: Tanh-Gaussian

    @Test func tanhGaussianLogProbabilityMatchesHighPrecisionReference() {
        let cases: [(u: Float, mean: Float, logStd: Float)] = [
            (0, 0, 0), (0.5, 0.2, -0.5), (-2, -1.5, 0.3), (6, 5, -1), (-9, -8.5, 0.1), (12, 11, 0), (20, 19, -0.2),
        ]
        for c in cases {
            let u = Double(c.u), m = Double(c.mean), s = Double(c.logStd)
            let z = (u - m) / Foundation.exp(s)
            // 1 − tanh²u = sech²u = 4 / (eᵘ + e⁻ᵘ)², exact in Double for these |u|.
            let logJacobian = Foundation.log(4) - 2 * Foundation.log(Foundation.exp(u) + Foundation.exp(-u))
            let reference = -0.5 * z * z - s - 0.5 * Foundation.log(2 * Double.pi) - logJacobian
            let value = TanhGaussian.logProbability(preTanh: [c.u], mean: [c.mean], logStd: [c.logStd])
            #expect(value.isFinite)
            #expect(abs(Double(value) - reference) <= 1e-5 * max(1, abs(reference)), "u = \(c.u): \(value) vs \(reference)")
        }
        // The naive Float form fails where the stable one does not.
        let naive = -Foundation.log(1 - Foundation.tanh(Float(12)) * Foundation.tanh(Float(12)))
        #expect(!naive.isFinite)
    }

    @Test func sampledLogProbabilitiesAgreeWithDirectEvaluation() {
        let snapshot = Self.snapshot(observations: 5, hidden: [16, 16], actions: 3, activation: .tanh, seed: 3)
        let policy = PolicyInference(snapshot: snapshot, capacity: 8)
        var g = SeededGenerator(seed: 11)
        let obs = (0..<40).map { _ in g.nextGaussian() }
        var actions = [Float](repeating: 0, count: 24), pre = actions, logp = [Float](repeating: 0, count: 8)
        policy.sample(observations: obs, count: 8, generator: &g, actions: &actions, preTanh: &pre, logProbabilities: &logp)
        var direct = [Float](repeating: 0, count: 8)
        policy.logProbabilities(observations: obs, preTanh: pre, count: 8, into: &direct)
        for e in 0..<8 { #expect(abs(logp[e] - direct[e]) < 1e-4) }
        for i in 0..<24 { #expect(abs(actions[i] - tanhf(pre[i])) < 1e-6) }
    }

    // MARK: Normaliser

    @Test func normalizerMatchesExactMomentsAndMergesAssociatively() {
        var g = SeededGenerator(seed: 5)
        let d = 3
        let rows = [37, 50, 13]
        let batches = rows.map { r in (0..<(r * d)).map { i in g.nextGaussian() * Float(i % d + 1) + Float(i % d) * 4 } }
        let all = batches.flatMap { $0 }
        let n = all.count / d
        var mean = [Double](repeating: 0, count: d), variance = mean
        for r in 0..<n { for i in 0..<d { mean[i] += Double(all[r * d + i]) / Double(n) } }
        for r in 0..<n { for i in 0..<d { variance[i] += pow(Double(all[r * d + i]) - mean[i], 2) / Double(n) } }

        var whole = RunningNormalizer(dimension: d)
        whole.update(batch: all, rows: n)
        var single = RunningNormalizer(dimension: d)
        for r in 0..<n { single.update(batch: Array(all[(r * d)..<((r + 1) * d)]), rows: 1) }
        let parts = zip(batches, rows).map { b, r -> RunningNormalizer in
            var x = RunningNormalizer(dimension: d); x.update(batch: b, rows: r); return x
        }
        var left = parts[0]; left.merge(parts[1]); left.merge(parts[2])
        var inner = parts[1]; inner.merge(parts[2])
        var right = parts[0]; right.merge(inner)
        for candidate in [whole, single, left, right] {
            #expect(candidate.count == Double(n))
            for i in 0..<d {
                #expect(abs(candidate.mean[i] - mean[i]) < 1e-9)
                #expect(abs(candidate.variance[i] - variance[i]) < 1e-9 * max(1, variance[i]))
            }
        }
        let state = whole.state(clip: 5)
        #expect(state.count == Double(n) && state.clip == 5)
        #expect(RunningNormalizer(dimension: d).state() == .identity(count: d))
    }

    @Test(arguments: [1, 37, 126, 165, 315])
    func signedColumnsMatchAnExplicitMirroredBatch(width: Int) throws {
        var g = SeededGenerator(seed: 87)
        let signs: [Float] = (0..<width).map { $0.isMultiple(of: 3) ? -1 : 1 }
        let map = SignedPermutation(indices: Array((0..<width).reversed()), signs: signs)
        var baseline = RunningNormalizer(dimension: width), fast = baseline
        for rows in [1, 33, 1024, 4, 125] {
            let batch: [Float] = (0..<(rows * width)).map { i in
                i.isMultiple(of: 7) ? 0 : g.nextGaussian() * Float(i % 25 + 1)
            }
            var flipped = [Float](repeating: 0, count: batch.count)
            batch.withUnsafeBufferPointer { src in
                flipped.withUnsafeMutableBufferPointer { dst in
                    map.apply(src.baseAddress!, dst.baseAddress!, rows: rows)
                }
                fast.update(batch: src, rows: rows, includingMirror: map)
            }
            baseline.update(batch: batch, rows: rows)
            baseline.update(batch: flipped, rows: rows)
            #expect(fast.count == baseline.count)
            #expect(fast.mean.map(\.bitPattern) == baseline.mean.map(\.bitPattern))
            #expect(fast.sumOfSquares.map(\.bitPattern) == baseline.sumOfSquares.map(\.bitPattern))
            #expect(fast.state() == baseline.state())
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_NORMALIZER_TIMING"] == "1"))
    func timeMirroredMoments() {
        let rows = 1024, width = 126, iterations = 120
        var g = SeededGenerator(seed: 61)
        let batch = (0..<(rows * width)).map { _ in g.nextGaussian() }
        let mirror = SignedPermutation(indices: Array((0..<width).reversed()),
                                       signs: (0..<width).map { $0.isMultiple(of: 3) ? -1 : 1 })
        var buffer = [Float](repeating: 0, count: batch.count)
        func measure(_ optimized: Bool) -> (Double, RunningNormalizer) {
            var stats = RunningNormalizer(dimension: width)
            let clock = ContinuousClock(), start = clock.now
            for _ in 0..<iterations {
                batch.withUnsafeBufferPointer { src in
                    if optimized {
                        stats.update(batch: src, rows: rows, includingMirror: mirror)
                    } else {
                        stats.update(batch: src, rows: rows)
                        buffer.withUnsafeMutableBufferPointer {
                            mirror.apply(src.baseAddress!, $0.baseAddress!, rows: rows)
                        }
                        stats.update(batch: buffer, rows: rows)
                    }
                }
            }
            return ((clock.now - start) / .milliseconds(1) / Double(iterations), stats)
        }
        for i in 0..<6 {
            let (old, new) = i.isMultiple(of: 2) ? (measure(false), measure(true)) : {
                let new = measure(true)
                return (measure(false), new)
            }()
            #expect(old.1 == new.1)
            print("Mirrored normalization ms per batch, explicit \(old.0), column statistics \(new.0)")
        }
    }

    // MARK: Inference

    static func snapshot(observations: Int, hidden: [Int], actions: Int, activation: Activation, seed: UInt64) -> PolicySnapshot {
        var g = SeededGenerator(seed: seed)
        let config = ActorCriticConfiguration(observationCount: observations, actionCount: actions, actorHidden: hidden,
                                              criticHidden: hidden, hiddenActivation: activation == .tanh ? .tanh : .elu)
        var p = ActorCriticParameters.initial(config, generator: &g)
        // Larger output weights and non-zero biases so the test exercises every term.
        for l in p.actor.layers.indices {
            p.actor.layers[l].weights = p.actor.layers[l].weights.map { $0 * (l == p.actor.layers.count - 1 ? 50 : 1) }
            p.actor.layers[l].biases = p.actor.layers[l].biases.map { _ in g.nextGaussian() * 0.1 }
        }
        p.actor.hiddenActivation = activation
        var normalizer = RunningNormalizer(dimension: observations)
        normalizer.update(batch: (0..<(observations * 20)).map { _ in g.nextGaussian() * 3 + 1 }, rows: 20)
        return PolicySnapshot(actor: p.actor, observationNormalizer: normalizer.state(clip: 4),
                              logStd: (0..<actions).map { _ in g.nextGaussian() * 0.3 - 0.5 })
    }

    /// Naive scalar forward in Double.
    static func referenceMeans(_ s: PolicySnapshot, _ obs: [Float], rows: Int) -> [Double] {
        var out: [Double] = []
        let n = s.observationNormalizer
        for r in 0..<rows {
            var x: [Double] = (0..<s.observationCount).map { i in
                let v = (Double(obs[r * s.observationCount + i]) - Double(n.mean[i])) / (Double(n.variance[i]) + 1e-8).squareRoot()
                return min(max(v, -Double(n.clip)), Double(n.clip))
            }
            for (l, layer) in s.actor.layers.enumerated() {
                var y = [Double](repeating: 0, count: layer.outputCount)
                for o in 0..<layer.outputCount {
                    var acc = Double(layer.biases[o])
                    for i in 0..<layer.inputCount { acc += Double(layer.weights[o * layer.inputCount + i]) * x[i] }
                    y[o] = acc
                }
                if l < s.actor.layers.count - 1 {
                    y = y.map { v in
                        switch s.actor.hiddenActivation {
                        case .tanh: Foundation.tanh(v)
                        case .elu: v > 0 ? v : Foundation.expm1(v)
                        case .relu: max(v, 0)
                        case .identity: v
                        }
                    }
                }
                x = y
            }
            out += x
        }
        return out
    }

    @Test(arguments: [Activation.tanh, .elu, .relu])
    func inferenceMatchesNaiveReference(activation: Activation) {
        let s = Self.snapshot(observations: 23, hidden: [64, 32], actions: 7, activation: activation, seed: 21)
        let rows = 9
        var g = SeededGenerator(seed: 2)
        let obs = (0..<(rows * 23)).map { _ in g.nextGaussian() * 5 }
        let policy = PolicyInference(snapshot: s, capacity: 16)
        var means = [Float](repeating: 0, count: rows * 7), actions = means
        policy.means(observations: obs, count: rows, into: &means)
        policy.deterministicActions(observations: obs, count: rows, into: &actions)
        let reference = Self.referenceMeans(s, obs, rows: rows)
        for i in 0..<(rows * 7) {
            #expect(abs(Double(means[i]) - reference[i]) <= 1e-5 * max(1, abs(reference[i])), "\(i): \(means[i]) vs \(reference[i])")
            #expect(abs(Double(actions[i]) - Foundation.tanh(reference[i])) <= 1e-5)
        }
        // Value inference shares the forward; a 1-output MLP with the same normaliser.
        var critic = s.actor
        critic.layers[critic.layers.count - 1] = DenseLayer(inputCount: 32, outputCount: 1,
                                                           weights: Array(s.actor.layers[2].weights.prefix(32)), biases: [0.25])
        let valueNet = ValueInference(critic: critic, observationNormalizer: s.observationNormalizer, capacity: 16)
        var values = [Float](repeating: 0, count: rows)
        valueNet.values(observations: obs, count: rows, into: &values)
        let valueSnapshot = PolicySnapshot(actor: critic, observationNormalizer: s.observationNormalizer, logStd: [0])
        let valueReference = Self.referenceMeans(valueSnapshot, obs, rows: rows)
        for r in 0..<rows { #expect(abs(Double(values[r]) - valueReference[r]) <= 1e-5 * max(1, abs(valueReference[r]))) }
    }

    @Test func samplingIsDeterministicFromASeed() {
        let s = Self.snapshot(observations: 6, hidden: [32], actions: 4, activation: .elu, seed: 8)
        func run(_ seed: UInt64) -> ([Float], [Float], [Float]) {
            let policy = PolicyInference(snapshot: s, capacity: 10)
            var g = SeededGenerator(seed: seed)
            let obs = (0..<60).map { Float($0 % 7) - 3 }
            var a = [Float](repeating: 0, count: 40), u = a, lp = [Float](repeating: 0, count: 10)
            policy.sample(observations: obs, count: 10, generator: &g, actions: &a, preTanh: &u, logProbabilities: &lp)
            return (a, u, lp)
        }
        let first = run(42), second = run(42), other = run(43)
        #expect(first.0 == second.0 && first.1 == second.1 && first.2 == second.2)
        #expect(first.0 != other.0)
    }

    @Test func mirrorPermutationAppliesSignsAndIndices() {
        let p = SignedPermutation(indices: [2, 1, 0], signs: [1, -1, 1])
        let input: [Float] = [1, 2, 3, 4, 5, 6]
        var output = [Float](repeating: 0, count: 6)
        input.withUnsafeBufferPointer { i in
            output.withUnsafeMutableBufferPointer { o in
                if let ib = i.baseAddress, let ob = o.baseAddress { p.apply(ib, ob, rows: 2) }
            }
        }
        #expect(output == [3, -2, 1, 6, -5, 4])
    }

    // MARK: Throughput

    @Test func cpuInferenceThroughputForTheHumanoidShape() {
        let s = Self.snapshot(observations: 300, hidden: [256, 256], actions: 97, activation: .elu, seed: 1)
        let policy = PolicyInference(snapshot: s, capacity: 64)
        var g = SeededGenerator(seed: 1)
        let obs = (0..<(64 * 300)).map { _ in g.nextGaussian() }
        var a = [Float](repeating: 0, count: 64 * 97), u = a, lp = [Float](repeating: 0, count: 64)
        for _ in 0..<20 { policy.sample(observations: obs, count: 64, generator: &g, actions: &a, preTanh: &u, logProbabilities: &lp) }
        let iterations = 200
        let clock = ContinuousClock()
        let start = clock.now
        for _ in 0..<iterations {
            policy.sample(observations: obs, count: 64, generator: &g, actions: &a, preTanh: &u, logProbabilities: &lp)
        }
        let elapsed = clock.now - start
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        let perBatch = seconds / Double(iterations) * 1e6
        print("CPU inference 64×(300→256→256→97) stochastic: \(String(format: "%.1f", perBatch)) µs/batch, "
              + "\(String(format: "%.0f", 64 / (seconds / Double(iterations)))) samples/s")
        #expect(perBatch > 0)
    }
}
