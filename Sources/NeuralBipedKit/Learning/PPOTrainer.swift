import Foundation

/// The whole learner state, for checkpoints: parameters, Adam state, normalisers, the random generator, the
/// adapted learning rate and the counters. Restoring it gives the same next update as the trainer it came from,
/// except that environments start new episodes (their state belongs to the environment, not the learner).
public struct PPOTrainerState: Codable, Sendable, Equatable {
    public var configuration: PPOConfiguration
    public var parameters: ActorCriticParameters
    public var optimizer: OptimizerState
    public var observationNormalizer: RunningNormalizer
    public var returnNormalizer: RunningNormalizer
    public var generator: SeededGenerator
    public var learningRate: Float
    public var updateCount: Int
    public var environmentSteps: Int

    /// The seed environments are reset with when a trainer starts from this state.
    public var environmentSeed: UInt64 { configuration.seed &+ UInt64(updateCount) &* 0x9E37_79B9_7F4A_7C15 }
}

/// PPO against any `VectorEnvironment`: CPU inference collects a rollout, normalisers update, GAE computes
/// advantages, then K epochs of shuffled minibatches run on the GPU with KL early stop and a KL-adapted learning
/// rate (rule in `PPOConfiguration`).
///
/// Data flow: observations are normalised with the statistics fixed at the start of the rollout (the same ones the
/// sampled actions' log-probabilities were computed with), and the observation normaliser absorbs the rollout's
/// raw observations for the next one. The critic predicts normalised returns; GAE runs in return units; the return
/// normaliser is updated with the new returns before the value targets are normalised.
///
/// Reproducibility: collection, GAE, shuffling and minibatch assembly are deterministic from the seed. Two runs
/// from one seed on the same machine and OS were bit-identical through the GPU update (tested); MPSGraph makes no
/// such promise across GPU families or OS versions, so runs on different machines may drift apart in the last bits.
///
/// Not thread-safe; use from one thread. The environment is driven only by this trainer while it runs.
public final class PPOTrainer {
    public private(set) var configuration: PPOConfiguration
    public let environment: any VectorEnvironment
    public let graph: ActorCriticGraph
    public let rollout: RolloutBuffer

    public private(set) var parameters: ActorCriticParameters
    public private(set) var observationNormalizer: RunningNormalizer
    public private(set) var returnNormalizer: RunningNormalizer
    public private(set) var generator: SeededGenerator
    public private(set) var learningRate: Float
    public private(set) var updateCount: Int
    public private(set) var environmentSteps: Int

    private let step: StepBuffers
    private let policy: PolicyInference
    private let critic: ValueInference
    private let minibatch: Minibatch
    private let minibatchSize: Int
    private var order: [Int]
    private var actions: [Float], preTanh: [Float], logProbabilities: [Float]
    private var scratchObservations: [Float], scratchValues: [Float], scratchRows: [Int]
    private var scratchPreTanh: [Float]
    private var mirroredObservations: [Float], mirroredPreTanh: [Float], mirroredLogProbabilities: [Float]
    private var normalizedReturns: [Float], normalizedOldValues: [Float]
    private var episodeReturn: [Float], episodeLength: [Int]
    /// Set when the environment cuts its first episodes short to spread their time limits: such a cut-off is not
    /// an episode, so an environment's first ending is left out of the statistics when it is a truncation.
    public var skipsFirstTruncationInStatistics = false
    private var firstEpisodePending: [Bool]

    /// A new run: initial parameters drawn from `configuration.seed`, environments reset with the same seed.
    public convenience init(environment: any VectorEnvironment, configuration: PPOConfiguration) throws {
        let root = SeededGenerator(seed: configuration.seed)
        var parameterGenerator = root.split(1)
        let parameters = ActorCriticParameters.initial(configuration.network, generator: &parameterGenerator)
        let state = PPOTrainerState(configuration: configuration, parameters: parameters,
                                    optimizer: OptimizerState(names: [], tensors: []),
                                    observationNormalizer: RunningNormalizer(dimension: configuration.network.observationCount),
                                    returnNormalizer: RunningNormalizer(dimension: 1), generator: root.split(2),
                                    learningRate: configuration.initialLearningRate, updateCount: 0, environmentSteps: 0)
        try self.init(environment: environment, state: state, freshOptimizer: true)
    }

    /// Resumes from a checkpointed state. Environments are reset with `state.environmentSeed`.
    public convenience init(environment: any VectorEnvironment, state: PPOTrainerState) throws {
        try self.init(environment: environment, state: state, freshOptimizer: false)
    }

    private init(environment: any VectorEnvironment, state: PPOTrainerState, freshOptimizer: Bool) throws {
        let c = state.configuration
        guard environment.observationCount == c.network.observationCount, environment.actionCount == c.network.actionCount else {
            throw BipedError("The environment has \(environment.observationCount) observations and \(environment.actionCount) actions; "
                             + "the network expects \(c.network.observationCount) and \(c.network.actionCount).",
                             recovery: "Build the network configuration from the environment's sizes.")
        }
        let n = environment.environmentCount, samples = c.stepsPerRollout * n
        guard samples % c.minibatchCount == 0 else {
            throw BipedError("A rollout of \(samples) samples does not split into \(c.minibatchCount) equal minibatches.",
                             recovery: "Choose a minibatch count that divides steps per rollout × environments.")
        }
        configuration = c
        self.environment = environment
        graph = try ActorCriticGraph(configuration: c.lossNetwork, parameters: state.parameters)
        if !freshOptimizer { try graph.load(state.optimizer) }
        let O = c.network.observationCount, A = c.network.actionCount
        rollout = RolloutBuffer(stepCount: c.stepsPerRollout, environmentCount: n, observationCount: O, actionCount: A)
        minibatchSize = samples / c.minibatchCount
        minibatch = try graph.makeMinibatch(capacity: minibatchSize * (c.mirror == nil ? 1 : 2))
        parameters = state.parameters
        observationNormalizer = state.observationNormalizer
        returnNormalizer = state.returnNormalizer
        generator = state.generator
        learningRate = state.learningRate
        updateCount = state.updateCount
        environmentSteps = state.environmentSteps
        step = StepBuffers(environmentCount: n, observationCount: O)
        policy = PolicyInference(snapshot: Self.snapshot(state.parameters, state.observationNormalizer, clip: c.observationClip), capacity: n)
        critic = ValueInference(critic: state.parameters.critic, observationNormalizer: nil, capacity: n)
        order = Array(0..<samples)
        actions = .init(repeating: 0, count: n * A)
        preTanh = actions
        logProbabilities = .init(repeating: 0, count: n)
        scratchObservations = .init(repeating: 0, count: n * O)
        scratchValues = .init(repeating: 0, count: n)
        scratchRows = .init(repeating: 0, count: n)
        scratchPreTanh = .init(repeating: 0, count: n * A)
        let mirrored = c.mirror == nil ? 0 : samples
        mirroredObservations = .init(repeating: 0, count: mirrored * O)
        mirroredPreTanh = .init(repeating: 0, count: mirrored * A)
        mirroredLogProbabilities = .init(repeating: 0, count: mirrored)
        normalizedReturns = .init(repeating: 0, count: samples)
        normalizedOldValues = normalizedReturns
        episodeReturn = .init(repeating: 0, count: n)
        episodeLength = .init(repeating: 0, count: n)
        firstEpisodePending = .init(repeating: true, count: n)
        environment.reset(seed: freshOptimizer ? c.seed : state.environmentSeed, into: step)
    }

    private static func snapshot(_ p: ActorCriticParameters, _ normalizer: RunningNormalizer, clip: Float) -> PolicySnapshot {
        PolicySnapshot(actor: p.actor, observationNormalizer: normalizer.state(clip: clip), logStd: p.logStd)
    }

    /// The current policy with the current observation normaliser: what evaluation and export consume.
    public var policySnapshot: PolicySnapshot { Self.snapshot(parameters, observationNormalizer, clip: configuration.observationClip) }

    /// The full learner state for a checkpoint.
    public func state() -> PPOTrainerState {
        PPOTrainerState(configuration: configuration, parameters: parameters, optimizer: graph.optimizerState(),
                        observationNormalizer: observationNormalizer, returnNormalizer: returnNormalizer, generator: generator,
                        learningRate: learningRate, updateCount: updateCount, environmentSteps: environmentSteps)
    }

    // MARK: One update

    /// Sets the learning-rate ceiling, and the rate to at most it, without touching anything else: the graph, the
    /// optimiser moments, the environments and their running episodes all carry on. The ceiling is kept at or above
    /// the minimum rate.
    public func setLearningRateCeiling(_ ceiling: Float) {
        let c = max(ceiling, configuration.minimumLearningRate)
        configuration.maximumLearningRate = c
        configuration.initialLearningRate = min(max(configuration.initialLearningRate, configuration.minimumLearningRate), c)
        learningRate = min(learningRate, c)
    }

    /// Collects one rollout and runs one PPO update on it.
    public func update() -> UpdateReport {
        let clock = ContinuousClock()
        let collectionStart = clock.now
        let episodes = collect()
        prepareTargets()
        if configuration.mirror != nil { prepareMirroredSamples() }
        let collectionSeconds = Self.seconds(clock.now - collectionStart)

        let updateStart = clock.now
        let c = configuration
        let startRate = learningRate
        var sums = (policy: 0.0, value: 0.0, entropy: 0.0, kl: 0.0, clip: 0.0, norm: 0.0)
        var maxKL: Float = 0, maxNorm: Float = 0, finalKL = Float.nan
        var applied = 0, skipped = 0, ran = 0, epochsCompleted = 0, earlyStopped = false
        epochs: for _ in 0..<c.epochs {
            shuffleOrder()
            for m in 0..<c.minibatchCount {
                fillMinibatch(m)
                let d = graph.update(minibatch, learningRate: learningRate, clipRange: c.clipRange)
                ran += 1
                if d.nonFinite { skipped += 1; continue }
                applied += 1
                sums.policy += Double(d.policyLoss); sums.value += Double(d.valueLoss); sums.entropy += Double(d.entropy)
                sums.kl += Double(d.approximateKL); sums.clip += Double(d.clipFraction); sums.norm += Double(d.gradientNorm)
                maxKL = max(maxKL, d.approximateKL); maxNorm = max(maxNorm, d.gradientNorm)
                finalKL = d.approximateKL
                if d.approximateKL > c.earlyStopKLMultiple * c.targetKL { earlyStopped = true; break epochs }
            }
            epochsCompleted += 1
        }
        // One rate for the whole update, judged once on where the update ended. The policy starts every update
        // with no drift, so judging after each minibatch raised the rate on the first few regardless of its level.
        learningRate = c.adaptedLearningRate(learningRate, kl: finalKL)
        parameters = graph.parameters()
        let updateSeconds = Self.seconds(clock.now - updateStart)
        updateCount += 1

        let samples = Double(rollout.sampleCount)
        let mean = { (s: Double) -> Float in applied > 0 ? Float(s / Double(applied)) : .nan }
        let logStd = parameters.logStd
        return UpdateReport(
            update: updateCount, environmentSteps: environmentSteps,
            policyLoss: mean(sums.policy), valueLoss: mean(sums.value), entropy: mean(sums.entropy),
            approximateKL: mean(sums.kl), maximumKL: applied > 0 ? maxKL : .nan, clipFraction: mean(sums.clip),
            gradientNorm: mean(sums.norm), maximumGradientNorm: applied > 0 ? maxNorm : .nan,
            minibatches: ran, nonFiniteMinibatches: skipped, epochsCompleted: epochsCompleted, earlyStopped: earlyStopped,
            learningRateAtStart: startRate, learningRate: learningRate, clipRange: c.clipRange, targetKL: c.targetKL,
            meanLogStd: logStd.reduce(0, +) / Float(logStd.count), minimumLogStd: logStd.min() ?? .nan,
            maximumLogStd: logStd.max() ?? .nan,
            meanEpisodeReturn: episodes.count > 0 ? episodes.returnSum / Float(episodes.count) : nil,
            meanEpisodeLength: episodes.count > 0 ? Float(episodes.lengthSum) / Float(episodes.count) : nil,
            completedEpisodes: episodes.count, meanReward: rollout.rewards.reduce(0, +) / Float(rollout.sampleCount),
            explainedVariance: explainedVariance(),
            collectionSeconds: collectionSeconds, updateSeconds: updateSeconds,
            collectionSamplesPerSecond: samples / max(collectionSeconds, 1e-9),
            updateSamplesPerSecond: Double(ran * minibatch.rows) / max(updateSeconds, 1e-9),
            samplesPerSecond: samples / max(collectionSeconds + updateSeconds, 1e-9))
    }

    private static func seconds(_ d: Duration) -> Double {
        Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    // MARK: Collection

    private func collect() -> (count: Int, returnSum: Float, lengthSum: Int) {
        let c = configuration
        let n = rollout.environmentCount, O = rollout.observationCount, A = rollout.actionCount
        let snap = policySnapshot
        policy.load(snap)
        critic.load(critic: parameters.critic, observationNormalizer: nil)
        let observationTransform = NormalizerTransform(snap.observationNormalizer)
        let returnTransform = NormalizerTransform(returnNormalizer.state(clip: c.returnClip))
        var completed = (count: 0, returnSum: Float(0), lengthSum: 0)

        for t in 0..<c.stepsPerRollout {
            let base = t * n
            policy.sample(observations: step.observations, count: n, generator: &generator,
                          actions: &actions, preTanh: &preTanh, logProbabilities: &logProbabilities)
            policy.copyLastNormalizedObservations(count: n, into: &rollout.observations, offset: base * O)
            critic.values(observations: rollout.observations, firstRow: base, count: n, into: &rollout.values, offset: base)
            for e in 0..<n {
                rollout.values[base + e] = returnTransform.invert(rollout.values[base + e])
                rollout.logProbabilities[base + e] = logProbabilities[e]
            }
            for i in 0..<(n * A) { rollout.preTanhActions[base * A + i] = preTanh[i] }
            observationNormalizer.update(batch: step.observations, rows: n)
            if let mirror = c.mirror {
                // The normaliser sees the augmented distribution, so mirrored samples are not out of range for it.
                step.observations.withUnsafeBufferPointer { src in
                    scratchObservations.withUnsafeMutableBufferPointer { dst in
                        if let s = src.baseAddress, let d = dst.baseAddress { mirror.observation.apply(s, d, rows: n) }
                    }
                }
                observationNormalizer.update(batch: scratchObservations, rows: n)
            }

            environment.step(actions: actions, into: step)
            environmentSteps += n

            var truncatedCount = 0
            for e in 0..<n {
                let i = base + e
                let reward = step.rewards[e]
                rollout.rewards[i] = reward
                let ended = step.terminated[e] || step.truncated[e]
                rollout.terminated[i] = step.terminated[e] || (!c.bootstrapOnTruncation && step.truncated[e])
                rollout.truncated[i] = c.bootstrapOnTruncation && step.truncated[e] && !step.terminated[e]
                if rollout.truncated[i] { scratchRows[truncatedCount] = e; truncatedCount += 1 }
                episodeReturn[e] += reward
                episodeLength[e] += 1
                if ended {
                    let cutOff = skipsFirstTruncationInStatistics && firstEpisodePending[e] && !step.terminated[e]
                    firstEpisodePending[e] = false
                    if !cutOff {
                        completed.count += 1
                        completed.returnSum += episodeReturn[e]
                        completed.lengthSum += episodeLength[e]
                    }
                    episodeReturn[e] = 0
                    episodeLength[e] = 0
                }
            }
            if truncatedCount > 0 {
                // Value of each truncated episode's final observation, normalised with the rollout's statistics.
                step.finalObservations.withUnsafeBufferPointer { final in
                    scratchObservations.withUnsafeMutableBufferPointer { out in
                        guard let src = final.baseAddress, let dst = out.baseAddress else { return }
                        for k in 0..<truncatedCount {
                            observationTransform.apply(src + scratchRows[k] * O, dst + k * O, rows: 1)
                        }
                    }
                }
                critic.values(observations: scratchObservations, count: truncatedCount, into: &scratchValues)
                for k in 0..<truncatedCount {
                    rollout.bootstrapValues[base + scratchRows[k]] = returnTransform.invert(scratchValues[k])
                }
            }
        }
        // Value of the observation after the last step.
        step.observations.withUnsafeBufferPointer { obs in
            scratchObservations.withUnsafeMutableBufferPointer { out in
                guard let src = obs.baseAddress, let dst = out.baseAddress else { return }
                observationTransform.apply(src, dst, rows: n)
            }
        }
        critic.values(observations: scratchObservations, count: n, into: &scratchValues)
        for e in 0..<n { rollout.lastValues[e] = returnTransform.invert(scratchValues[e]) }
        return completed
    }

    /// GAE, then the return normaliser, then normalised value targets and old values.
    private func prepareTargets() {
        GeneralizedAdvantage.compute(rollout, gamma: configuration.gamma, lambda: configuration.lambda)
        returnNormalizer.update(batch: rollout.returns, rows: rollout.sampleCount)
        let transform = NormalizerTransform(returnNormalizer.state(clip: configuration.returnClip))
        for i in 0..<rollout.sampleCount {
            normalizedReturns[i] = transform.apply(rollout.returns[i])
            normalizedOldValues[i] = transform.apply(rollout.values[i])
        }
    }

    /// Mirrored observation (un-normalise, mirror, re-normalise), mirrored pre-tanh action, and the collecting
    /// policy's log-probability of that pair, one time step (environmentCount rows) at a time.
    private func prepareMirroredSamples() {
        guard let mirror = configuration.mirror else { return }
        let n = rollout.environmentCount, O = rollout.observationCount, A = rollout.actionCount
        let transform = NormalizerTransform(policy.snapshot.observationNormalizer)
        var raw = [Float](repeating: 0, count: n * O)
        for t in 0..<rollout.stepCount {
            let base = t * n
            for r in 0..<n {
                for i in 0..<O { raw[r * O + i] = transform.invert(rollout.observations[(base + r) * O + i], index: i) }
            }
            raw.withUnsafeBufferPointer { src in
                scratchObservations.withUnsafeMutableBufferPointer { dst in
                    if let s = src.baseAddress, let d = dst.baseAddress { mirror.observation.apply(s, d, rows: n) }
                }
            }
            rollout.preTanhActions.withUnsafeBufferPointer { src in
                scratchPreTanh.withUnsafeMutableBufferPointer { dst in
                    if let s = src.baseAddress, let d = dst.baseAddress { mirror.action.apply(s + base * A, d, rows: n) }
                }
            }
            policy.logProbabilities(observations: scratchObservations, preTanh: scratchPreTanh, count: n, into: &scratchValues)
            policy.copyLastNormalizedObservations(count: n, into: &mirroredObservations, offset: base * O)
            for i in 0..<(n * A) { mirroredPreTanh[base * A + i] = scratchPreTanh[i] }
            for r in 0..<n { mirroredLogProbabilities[base + r] = scratchValues[r] }
        }
    }

    // MARK: Minibatches

    private func shuffleOrder() {
        var i = order.count - 1
        while i > 0 {
            let j = Int(generator.next() % UInt64(i + 1))
            order.swapAt(i, j)
            i -= 1
        }
    }

    private func fillMinibatch(_ index: Int) {
        let O = rollout.observationCount, A = rollout.actionCount
        let size = minibatchSize
        let obs = minibatch.observations, pre = minibatch.preTanhActions, logp = minibatch.oldLogProbabilities
        let adv = minibatch.advantages, ret = minibatch.returns, old = minibatch.oldValues
        for k in 0..<size {
            let s = order[index * size + k]
            for i in 0..<O { obs[k * O + i] = rollout.observations[s * O + i] }
            for i in 0..<A { pre[k * A + i] = rollout.preTanhActions[s * A + i] }
            logp[k] = rollout.logProbabilities[s]
            adv[k] = rollout.advantages[s]
            ret[k] = normalizedReturns[s]
            old[k] = normalizedOldValues[s]
        }
        if configuration.mirror != nil {
            for k in 0..<size {
                let s = order[index * size + k], m = size + k
                for i in 0..<O { obs[m * O + i] = mirroredObservations[s * O + i] }
                for i in 0..<A { pre[m * A + i] = mirroredPreTanh[s * A + i] }
                logp[m] = mirroredLogProbabilities[s]
                adv[m] = rollout.advantages[s]
                ret[m] = normalizedReturns[s]
                old[m] = normalizedOldValues[s]
            }
        }
        minibatch.rows = size * (configuration.mirror == nil ? 1 : 2)
        // The KL that sets the learning rate and stops an update early is measured on the collected rows only.
        minibatch.onPolicyRows = size
    }

    private func explainedVariance() -> Float {
        let n = Double(rollout.sampleCount)
        var meanR = 0.0, meanD = 0.0
        for i in 0..<rollout.sampleCount {
            meanR += Double(rollout.returns[i]); meanD += Double(rollout.returns[i] - rollout.values[i])
        }
        meanR /= n; meanD /= n
        var varR = 0.0, varD = 0.0
        for i in 0..<rollout.sampleCount {
            let r = Double(rollout.returns[i]) - meanR, d = Double(rollout.returns[i] - rollout.values[i]) - meanD
            varR += r * r; varD += d * d
        }
        return varR > 0 ? Float(1 - varD / varR) : .nan
    }
}
