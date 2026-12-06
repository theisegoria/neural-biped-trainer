import Accelerate
import Foundation

/// Batched CPU inference of a `PolicySnapshot` for up to `capacity` environments.
///
/// `mean = actor(normalize(observation))`; deterministic action `tanh(mean)`; stochastic action
/// `tanh(mean + exp(logStd)·noise)` with standard normal noise from a `SeededGenerator` (Box–Muller, two values per
/// 64-bit draw, environment-major order), so the same generator state gives the same actions. All buffers are allocated at creation; the
/// calls below allocate nothing. Inputs and outputs are environment-major (`[e * width + i]`).
///
/// Not thread-safe: one caller at a time.
public final class PolicyInference {
    public let capacity: Int
    public private(set) var snapshot: PolicySnapshot
    private let actor: MLPForward
    private var transform: NormalizerTransform
    private var standardDeviation: [Float]
    private let normalized: UnsafeMutablePointer<Float>
    private let noise, work, radius, angle: UnsafeMutablePointer<Float>

    public init(snapshot: PolicySnapshot, capacity: Int) {
        precondition(snapshot.actor.outputActivation == .identity, "the actor's output activation must be identity")
        self.snapshot = snapshot
        self.capacity = capacity
        actor = MLPForward(weights: snapshot.actor, capacity: capacity)
        transform = NormalizerTransform(snapshot.observationNormalizer)
        standardDeviation = snapshot.logStd.map { expf($0) }
        normalized = .allocate(capacity: capacity * snapshot.observationCount)
        let even = capacity * snapshot.actionCount + 1
        noise = .allocate(capacity: even)
        work = .allocate(capacity: even)
        radius = .allocate(capacity: even)
        angle = .allocate(capacity: even)
    }

    deinit { [normalized, noise, work, radius, angle].forEach { $0.deallocate() } }

    public var observationCount: Int { snapshot.observationCount }
    public var actionCount: Int { snapshot.actionCount }

    /// Replaces the policy. Its network shape must match the one this inference was built for.
    public func load(_ newSnapshot: PolicySnapshot) {
        precondition(newSnapshot.observationCount == observationCount && newSnapshot.actionCount == actionCount,
                     "snapshot shape does not match")
        precondition(newSnapshot.actor.outputActivation == .identity, "the actor's output activation must be identity")
        actor.load(newSnapshot.actor)
        snapshot = newSnapshot
        transform = NormalizerTransform(newSnapshot.observationNormalizer)
        for j in standardDeviation.indices { standardDeviation[j] = expf(newSnapshot.logStd[j]) }
    }

    private func forward(_ observations: [Float], count: Int) -> UnsafePointer<Float> {
        precondition(count <= capacity && observations.count >= count * observationCount, "observation batch too small")
        observations.withUnsafeBufferPointer { o in
            if let base = o.baseAddress { transform.apply(base, normalized, rows: count) }
        }
        return actor.run(normalized, rows: count)
    }

    /// The actor's mean (pre-tanh) for `count` observations.
    public func means(observations: [Float], count: Int, into means: inout [Float]) {
        let m = forward(observations, count: count)
        let n = count * actionCount
        precondition(means.count >= n, "output too small")
        means.withUnsafeMutableBufferPointer { out in for i in 0..<n { out[i] = m[i] } }
    }

    /// Deterministic actions `tanh(mean)`.
    public func deterministicActions(observations: [Float], count: Int, into actions: inout [Float]) {
        let m = forward(observations, count: count)
        let n = count * actionCount
        precondition(actions.count >= n, "output too small")
        actions.withUnsafeMutableBufferPointer { out in for i in 0..<n { out[i] = tanhf(m[i]) } }
    }

    /// Stochastic actions. Writes the actions, the pre-tanh samples `u` and the tanh-Gaussian log-probability of
    /// each environment's action (change of variables included).
    public func sample(observations: [Float], count: Int, generator: inout SeededGenerator,
                       actions: inout [Float], preTanh: inout [Float], logProbabilities: inout [Float]) {
        let m = forward(observations, count: count)
        let a = actionCount, total = count * a
        precondition(actions.count >= total && preTanh.count >= total && logProbabilities.count >= count, "output too small")
        guard total > 0 else { return }
        fillNoise(total, &generator)
        var n = Int32(total)
        let noise = self.noise, work = self.work
        actions.withUnsafeMutableBufferPointer { act in
            preTanh.withUnsafeMutableBufferPointer { pre in
                guard let actBase = act.baseAddress, let preBase = pre.baseAddress else { return }
                standardDeviation.withUnsafeBufferPointer { std in
                    for e in 0..<count {
                        for j in 0..<a { let i = e * a + j; preBase[i] = m[i] + std[j] * noise[i] }
                    }
                }
                vvtanhf(actBase, preBase, &n)
                // work = log1p(exp(−2|u|)), the tail of softplus(−2u).
                for i in 0..<total { work[i] = -2 * abs(preBase[i]) }
                vvexpf(work, work, &n)
                vvlog1pf(work, work, &n)
                logProbabilities.withUnsafeMutableBufferPointer { logp in
                    snapshot.logStd.withUnsafeBufferPointer { logStd in
                        var constant: Float = 0
                        for j in 0..<a { constant -= logStd[j] + TanhGaussian.logSquareRootTwoPi }
                        for e in 0..<count {
                            var sum = constant
                            for j in 0..<a {
                                let i = e * a + j, u = preBase[i], z = noise[i]
                                // log(1 − tanh²u) = 2·(log 2 − u − softplus(−2u))
                                let logTanhDerivative = 2 * (0.693_147_2 - u - (max(-2 * u, 0) + work[i]))
                                sum += -0.5 * z * z - logTanhDerivative
                            }
                            logp[e] = sum
                        }
                    }
                }
            }
        }
    }

    /// Standard normal noise by Box–Muller, vectorised: each 64-bit draw gives two 24-bit uniforms and two normals.
    private func fillNoise(_ count: Int, _ generator: inout SeededGenerator) {
        let pairs = (count + 1) / 2
        let scale: Float = 1.0 / 16_777_216
        for k in 0..<pairs {
            let r = generator.next()
            radius[k] = Float((r >> 40) + 1) * scale                  // (0, 1]
            angle[k] = Float((r >> 16) & 0xFF_FFFF) * scale * 2 * .pi
        }
        var n = Int32(pairs)
        vvlogf(radius, radius, &n)
        for k in 0..<pairs { radius[k] = (-2 * radius[k]).squareRoot() }
        vvsincosf(work, angle, angle, &n)                               // sin → work, cos → angle
        for k in 0..<pairs {
            noise[2 * k] = radius[k] * angle[k]
            noise[2 * k + 1] = radius[k] * work[k]
        }
    }

    /// Log-probabilities of given pre-tanh samples under this policy.
    public func logProbabilities(observations: [Float], preTanh: [Float], count: Int, into logProbabilities: inout [Float]) {
        let m = forward(observations, count: count)
        let a = actionCount
        precondition(preTanh.count >= count * a && logProbabilities.count >= count, "buffer too small")
        let mean = UnsafeBufferPointer(start: m, count: count * a)
        preTanh.withUnsafeBufferPointer { pre in
            snapshot.logStd.withUnsafeBufferPointer { logStd in
                logProbabilities.withUnsafeMutableBufferPointer { out in
                    for e in 0..<count {
                        let row = e * a ..< (e + 1) * a
                        out[e] = TanhGaussian.logProbability(preTanh: UnsafeBufferPointer(rebasing: pre[row]),
                                                             mean: UnsafeBufferPointer(rebasing: mean[row]), logStd: logStd)
                    }
                }
            }
        }
    }

    /// Copies the normalised observations of the last call (`count` rows) into `destination` at `offset`.
    public func copyLastNormalizedObservations(count: Int, into destination: inout [Float], offset: Int) {
        let n = count * observationCount
        precondition(count <= capacity && offset + n <= destination.count, "destination too small")
        destination.withUnsafeMutableBufferPointer { out in for i in 0..<n { out[offset + i] = normalized[i] } }
    }
}

/// Batched CPU inference of a value network (`MLPWeights` with one output) for up to `capacity` rows.
/// With an observation normaliser it normalises its input first; without one it expects normalised input.
/// Not thread-safe: one caller at a time.
public final class ValueInference {
    public let capacity: Int
    private let critic: MLPForward
    private var transform: NormalizerTransform?
    private let normalized: UnsafeMutablePointer<Float>

    public init(critic: MLPWeights, observationNormalizer: NormalizerState?, capacity: Int) {
        precondition(critic.outputCount == 1, "a value network has one output")
        if let n = observationNormalizer { precondition(n.mean.count == critic.inputCount, "normaliser does not match") }
        self.capacity = capacity
        self.critic = MLPForward(weights: critic, capacity: capacity)
        transform = observationNormalizer.map(NormalizerTransform.init)
        normalized = .allocate(capacity: capacity * critic.inputCount)
    }

    deinit { normalized.deallocate() }

    public var weights: MLPWeights { critic.weights }

    /// Replaces the weights (same shape) and, optionally, the normaliser.
    public func load(critic weights: MLPWeights, observationNormalizer: NormalizerState?) {
        critic.load(weights)
        transform = observationNormalizer.map(NormalizerTransform.init)
    }

    /// Values for `count` rows of `observations` starting at row `firstRow`.
    public func values(observations: [Float], firstRow: Int = 0, count: Int, into values: inout [Float], offset: Int = 0) {
        let d = critic.inputCount
        precondition(count <= capacity && observations.count >= (firstRow + count) * d && values.count >= offset + count,
                     "buffer too small")
        let out: UnsafePointer<Float> = observations.withUnsafeBufferPointer { o in
            guard let base = o.baseAddress else { return UnsafePointer(normalized) }
            let input = base + firstRow * d
            if let transform {
                transform.apply(input, normalized, rows: count)
                return critic.run(normalized, rows: count)
            }
            return critic.run(input, rows: count)
        }
        values.withUnsafeMutableBufferPointer { v in for i in 0..<count { v[offset + i] = out[i] } }
    }
}
