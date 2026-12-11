import Foundation
import Testing
@testable import NeuralBipedKit

/// MPSGraph tests. Run only with `NBS_GPU_TESTS=1`, one at a time (`.serialized`), small networks only.
@Suite("Learning (GPU)", .serialized, .enabled(if: gpuTestsEnabled, "set NBS_GPU_TESTS=1 to run GPU tests"))
struct LearningGPUTests {

    static func randomMinibatch(_ graph: ActorCriticGraph, rows: Int, seed: UInt64) throws -> Minibatch {
        let c = graph.configuration
        let batch = try graph.makeMinibatch(capacity: rows)
        var g = SeededGenerator(seed: seed)
        for i in 0..<(rows * c.observationCount) { batch.observations[i] = g.nextGaussian() }
        for i in 0..<(rows * c.actionCount) { batch.preTanhActions[i] = g.nextGaussian() * 0.5 }
        for r in 0..<rows {
            batch.oldLogProbabilities[r] = g.nextGaussian() * 0.3 - Float(c.actionCount)
            batch.advantages[r] = g.nextGaussian()
            batch.returns[r] = g.nextGaussian()
            batch.oldValues[r] = g.nextGaussian() * 0.5
        }
        return batch
    }

    static func graph(observations: Int, actions: Int, hidden: [Int], activation: Activation = .elu, seed: UInt64 = 1,
                      configure: (inout ActorCriticConfiguration) -> Void = { _ in }) throws -> ActorCriticGraph {
        var config = ActorCriticConfiguration(observationCount: observations, actionCount: actions, actorHidden: hidden,
                                              criticHidden: hidden, hiddenActivation: activation)
        configure(&config)
        var g = SeededGenerator(seed: seed)
        var p = ActorCriticParameters.initial(config, generator: &g)
        for l in p.actor.layers.indices { p.actor.layers[l].biases = p.actor.layers[l].biases.map { _ in g.nextGaussian() * 0.1 } }
        p.actor.layers[p.actor.layers.count - 1].weights = p.actor.layers[p.actor.layers.count - 1].weights.map { $0 * 30 }
        return try ActorCriticGraph(configuration: config, parameters: p)
    }

    // MARK: Parity

    @Test(arguments: [Activation.elu, .tanh])
    func cpuInferenceOfReadOutWeightsMatchesTheGraph(activation: Activation) throws {
        let graph = try Self.graph(observations: 23, actions: 7, hidden: [64, 64], activation: activation)
        // Train a little so the weights are not the initial ones.
        let batch = try Self.randomMinibatch(graph, rows: 128, seed: 4)
        for _ in 0..<5 { _ = graph.update(batch, learningRate: 1e-3, clipRange: 0.2) }
        let p = graph.parameters()
        let rows = 33
        var g = SeededGenerator(seed: 9)
        let obs = (0..<(rows * 23)).map { _ in g.nextGaussian() * 2 }
        let snapshot = PolicySnapshot(actor: p.actor, observationNormalizer: .identity(count: 23, clip: 100), logStd: p.logStd)
        let policy = PolicyInference(snapshot: snapshot, capacity: rows)
        var cpu = [Float](repeating: 0, count: rows * 7)
        policy.means(observations: obs, count: rows, into: &cpu)
        let gpu = graph.actorMeans(normalizedObservations: obs, rows: rows)
        var worst: Float = 0
        for i in cpu.indices { worst = max(worst, abs(cpu[i] - gpu[i]) / max(1, abs(gpu[i]))) }
        #expect(worst <= 1e-5, "actor mean max error \(worst)")
        let critic = ValueInference(critic: p.critic, observationNormalizer: nil, capacity: rows)
        var cpuValues = [Float](repeating: 0, count: rows)
        critic.values(observations: obs, count: rows, into: &cpuValues)
        let gpuValues = graph.values(normalizedObservations: obs, rows: rows)
        var worstValue: Float = 0
        for i in 0..<rows { worstValue = max(worstValue, abs(cpuValues[i] - gpuValues[i]) / max(1, abs(gpuValues[i]))) }
        #expect(worstValue <= 1e-5, "value max error \(worstValue)")
        print("Parity (\(activation)): actor \(worst), critic \(worstValue)")
    }

    // MARK: Round trip

    @Test func weightAndOptimizerRoundTripGivesAnIdenticalNextUpdate() throws {
        let graph = try Self.graph(observations: 11, actions: 5, hidden: [32, 32])
        let batch = try Self.randomMinibatch(graph, rows: 64, seed: 2)
        for _ in 0..<3 { _ = graph.update(batch, learningRate: 3e-4, clipRange: 0.2) }
        let savedParameters = graph.parameters(), savedOptimizer = graph.optimizerState()
        try graph.load(savedParameters)
        #expect(graph.parameters() == savedParameters, "parameters read out exactly after a write")

        let first = graph.update(batch, learningRate: 3e-4, clipRange: 0.2)
        let after = graph.parameters(), afterOptimizer = graph.optimizerState()
        // Perturb: more updates with another rate.
        for _ in 0..<4 { _ = graph.update(batch, learningRate: 1e-2, clipRange: 0.3) }
        #expect(graph.parameters() != after)
        try graph.load(savedParameters)
        try graph.load(savedOptimizer)
        let again = graph.update(batch, learningRate: 3e-4, clipRange: 0.2)
        #expect(again == first)
        #expect(graph.parameters() == after)
        #expect(graph.optimizerState() == afterOptimizer)

        // Into a fresh graph of the same configuration.
        let fresh = try ActorCriticGraph(configuration: graph.configuration, parameters: savedParameters)
        try fresh.load(savedOptimizer)
        let freshBatch = try Self.randomMinibatch(fresh, rows: 64, seed: 2)
        #expect(fresh.update(freshBatch, learningRate: 3e-4, clipRange: 0.2) == first)
        #expect(fresh.parameters() == after)

        // A reset optimiser matches a never-used one.
        let unused = try ActorCriticGraph(configuration: graph.configuration, parameters: savedParameters).optimizerState()
        fresh.resetOptimizer()
        #expect(fresh.optimizerState() == unused)
    }

    @Test func entropyOverridePreservesBaselineAndDrivesLogStd() throws {
        let baseline = try Self.graph(observations: 3, actions: 2, hidden: [5])
        let batch = try Self.randomMinibatch(baseline, rows: 8, seed: 71)
        let parameters = baseline.parameters()
        var config = PPOConfiguration(network: baseline.configuration)
        config.entropyCoefficient = 0
        let zero = try ActorCriticGraph(configuration: config.lossNetwork, parameters: parameters)
        let reference = baseline.evaluate(batch, clipRange: 0.2)
        #expect(abs(zero.evaluate(batch, clipRange: 0.2).0.totalLoss - reference.0.totalLoss) <= 1e-7)
        config.entropyCoefficient = 0.02
        let changed = try ActorCriticGraph(configuration: config.lossNetwork, parameters: parameters)
        let initial = try #require(reference.1["logStd"])
        let adjusted = try #require(changed.evaluate(batch, clipRange: 0.2).1["logStd"])
        for (a, b) in zip(initial, adjusted) {
            #expect(abs((a - b) - (0.02 - baseline.configuration.entropyCoefficient)) < 1e-5)
        }
    }

    // MARK: Gradient check

    /// (hidden activation, policy clip range, value clip range): one case with nothing clipped, one with both the
    /// policy ratio and the value prediction clipped for part of the batch.
    @Test(arguments: [(Activation.tanh, Float(1000), Float?.none), (Activation.elu, Float(0.2), Float?.some(0.3))])
    func ppoLossGradientMatchesFiniteDifferences(activation: Activation, clip: Float, valueClip: Float?) throws {
        let graph = try Self.graph(observations: 3, actions: 2, hidden: [5], activation: activation) {
            $0.entropyCoefficient = 0.01
            $0.maxGradientNorm = 1e6
            $0.valueClipRange = valueClip
        }
        let rows = 8
        let batch = try Self.randomMinibatch(graph, rows: rows, seed: 7)
        let base = graph.parameters()
        // Old log-probabilities within ±0.4 of the current ones, so ratios lie in about [0.67, 1.5].
        let policy = PolicyInference(snapshot: PolicySnapshot(actor: base.actor, observationNormalizer: .identity(count: 3, clip: 100),
                                                              logStd: base.logStd), capacity: rows)
        var current = [Float](repeating: 0, count: rows)
        policy.logProbabilities(observations: Array(batch.observations.prefix(rows * 3)),
                                preTanh: Array(batch.preTanhActions.prefix(rows * 2)), count: rows, into: &current)
        let offsets: [Float] = [0.4, -0.35, 0.05, -0.02, 0.3, -0.4, 0.1, 0.25]
        for r in 0..<rows { batch.oldLogProbabilities[r] = current[r] - offsets[r] }
        let (_, gradients) = graph.evaluate(batch, clipRange: clip)

        func loss(_ p: ActorCriticParameters) throws -> Double {
            try graph.load(p)
            return Double(graph.evaluate(batch, clipRange: clip).0.totalLoss)
        }
        let h: Float = 2e-3
        var checked = 0, worst = 0.0
        func check(_ name: String, _ count: Int, _ perturb: (inout ActorCriticParameters, Int, Float) -> Void) throws {
            guard let g = gradients[name] else { Issue.record("no gradient for \(name)"); return }
            for i in 0..<count {
                var plus = base, minus = base
                perturb(&plus, i, h); perturb(&minus, i, -h)
                let fd = (try loss(plus) - loss(minus)) / Double(2 * h)
                let error = abs(fd - Double(g[i]))
                worst = max(worst, error / max(1e-2, abs(fd)))
                #expect(error <= 2e-3 + 2e-2 * abs(fd), "\(name)[\(i)]: finite difference \(fd), graph \(g[i])")
                checked += 1
            }
        }
        for l in base.actor.layers.indices {
            let layer = base.actor.layers[l]
            // The graph stores weights as [in, out]: graph index i * out + o is contract index o * in + i.
            try check("actor.\(l).weight", layer.weights.count) { p, k, d in
                let i = k / layer.outputCount, o = k % layer.outputCount
                p.actor.layers[l].weights[o * layer.inputCount + i] += d
            }
            try check("actor.\(l).bias", layer.biases.count) { p, k, d in p.actor.layers[l].biases[k] += d }
        }
        try check("logStd", base.logStd.count) { p, k, d in p.logStd[k] += d }
        for l in base.critic.layers.indices {
            let layer = base.critic.layers[l]
            try check("critic.\(l).weight", layer.weights.count) { p, k, d in
                let i = k / layer.outputCount, o = k % layer.outputCount
                p.critic.layers[l].weights[o * layer.inputCount + i] += d
            }
            try check("critic.\(l).bias", layer.biases.count) { p, k, d in p.critic.layers[l].biases[k] += d }
        }
        print("Gradient check: \(checked) parameters, worst relative error \(worst)")
        #expect(checked == 60)
    }

    /// The KL and clip fraction count only the on-policy rows. Mirrored rows are scored by the policy at the mirrored
    /// observation but were not drawn from it, so their ratios move far more than the policy does; in a 90-second
    /// humanoid run they made the measured KL 18 times the on-policy KL and drove the learning rate to its floor.
    @Test func klAndClipFractionCountOnlyTheOnPolicyRows() throws {
        let graph = try Self.graph(observations: 6, actions: 3, hidden: [16])
        let rows = 64, half = rows / 2
        let batch = try Self.randomMinibatch(graph, rows: rows, seed: 11)
        let p = graph.parameters()
        let policy = PolicyInference(snapshot: PolicySnapshot(actor: p.actor, observationNormalizer: .identity(count: 6, clip: 100),
                                                              logStd: p.logStd), capacity: rows)
        var current = [Float](repeating: 0, count: rows)
        policy.logProbabilities(observations: Array(batch.observations.prefix(rows * 6)),
                                preTanh: Array(batch.preTanhActions.prefix(rows * 3)), count: rows, into: &current)
        // The first half is the policy's own: ratio 1. The second half disagrees by a factor e: ratio e, KL e − 2.
        for r in 0..<rows { batch.oldLogProbabilities[r] = current[r] - (r < half ? 0 : 1) }

        let everyRow = graph.evaluate(batch, clipRange: 0.2).0
        #expect(abs(everyRow.approximateKL - (expf(1) - 2) / 2) < 1e-3, "all rows: KL \(everyRow.approximateKL)")
        #expect(abs(everyRow.clipFraction - 0.5) < 1e-6)

        batch.onPolicyRows = half
        let onPolicy = graph.evaluate(batch, clipRange: 0.2).0
        #expect(abs(onPolicy.approximateKL) < 1e-5, "on-policy rows: KL \(onPolicy.approximateKL)")
        #expect(onPolicy.clipFraction == 0)
        // The losses still use every row.
        #expect(onPolicy.policyLoss == everyRow.policyLoss && onPolicy.valueLoss == everyRow.valueLoss)

        // An update reads the same rows.
        let step = graph.update(batch, learningRate: 1e-3, clipRange: 0.2)
        #expect(abs(step.approximateKL) < 1e-5 && step.clipFraction == 0)
    }

    /// Dual clip: a sample with a negative advantage stops pulling once its ratio passes the bound, as it does once
    /// clipped below the range. Without it the sample's gradient grows with its ratio (10¹⁰ on mirrored rows in a
    /// humanoid run) and takes over the minibatch's norm-clipped step.
    @Test func aNegativeAdvantagePastTheDualClipBoundPassesNoGradient() throws {
        let graph = try Self.graph(observations: 6, actions: 3, hidden: [16]) { $0.entropyCoefficient = 0 }
        let rows = 32
        let batch = try Self.randomMinibatch(graph, rows: rows, seed: 13)
        let p = graph.parameters()
        let policy = PolicyInference(snapshot: PolicySnapshot(actor: p.actor, observationNormalizer: .identity(count: 6, clip: 100),
                                                              logStd: p.logStd), capacity: rows)
        var current = [Float](repeating: 0, count: rows)
        policy.logProbabilities(observations: Array(batch.observations.prefix(rows * 6)),
                                preTanh: Array(batch.preTanhActions.prefix(rows * 3)), count: rows, into: &current)
        for r in 0..<rows { batch.oldLogProbabilities[r] = current[r] }
        let k = try #require((0..<rows).min { batch.advantages[$0] < batch.advantages[$1] })
        #expect(batch.advantages[k] < 0)
        func actorGradients(ratio: Float) -> [Float] {
            batch.oldLogProbabilities[k] = current[k] - logf(ratio)
            let g = graph.evaluate(batch, clipRange: 0.2).1
            return g.keys.filter { $0.hasPrefix("actor") || $0 == "logStd" }.sorted().flatMap { g[$0]! }
        }
        let clippedBelow = actorGradients(ratio: 0.5), beyondBound = actorGradients(ratio: 1e6), between = actorGradients(ratio: 2)
        func distance(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs($0 - $1) }.max() ?? 0 }
        let scale = clippedBelow.map(abs).max() ?? 1
        #expect(distance(clippedBelow, beyondBound) <= 1e-5 * scale, "far past the bound: \(distance(clippedBelow, beyondBound)) of \(scale)")
        #expect(distance(clippedBelow, between) > 1e-3 * scale, "between 1 + clip and the bound the sample still pulls")
    }

    @Test func nonFiniteMinibatchIsSkippedWithoutTouchingState() throws {
        let graph = try Self.graph(observations: 6, actions: 3, hidden: [16])
        let batch = try Self.randomMinibatch(graph, rows: 32, seed: 3)
        _ = graph.update(batch, learningRate: 1e-3, clipRange: 0.2)
        let p = graph.parameters(), o = graph.optimizerState()
        batch.advantages[5] = .nan
        let d = graph.update(batch, learningRate: 1e-3, clipRange: 0.2)
        #expect(d.nonFinite)
        #expect(graph.parameters() == p && graph.optimizerState() == o)
        batch.advantages[5] = 0.1
        #expect(!graph.update(batch, learningRate: 1e-3, clipRange: 0.2).nonFinite)
    }

    // MARK: Learning proof

    static func toyConfiguration(observations: Int, actions: Int, seed: UInt64, mirror: MirrorSymmetry? = nil,
                                 bootstrap: Bool = true) -> PPOConfiguration {
        PPOConfiguration(network: ActorCriticConfiguration(observationCount: observations, actionCount: actions,
                                                           actorHidden: [64, 64], criticHidden: [64, 64], entropyCoefficient: 0),
                         stepsPerRollout: 32, epochs: 5, minibatchCount: 4, initialLearningRate: 1e-3,
                         mirror: mirror, bootstrapOnTruncation: bootstrap, seed: seed)
    }

    /// Trains until `evaluate` is below `goal` (checked every 5 updates) or `limit` updates. Returns the updates used
    /// (nil if never), the last evaluation and the reports.
    static func train(_ trainer: PPOTrainer, limit: Int, goal: Float,
                      evaluate: (PolicySnapshot) -> Float) -> (updates: Int?, score: Float, reports: [UpdateReport], seconds: Double) {
        let clock = ContinuousClock(), start = clock.now
        var reports: [UpdateReport] = []
        var score = evaluate(trainer.policySnapshot)
        for u in 1...limit {
            reports.append(trainer.update())
            if u % 5 == 0 {
                score = evaluate(trainer.policySnapshot)
                if score < goal {
                    let d = clock.now - start
                    return (u, score, reports, Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18)
                }
            }
        }
        let d = clock.now - start
        return (nil, score, reports, Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18)
    }

    @Test func ppoSolvesThePointMass() throws {
        let env = PointMassEnvironment(environmentCount: 64)
        let trainer = try PPOTrainer(environment: env, configuration: Self.toyConfiguration(observations: 2, actions: 1, seed: 1))
        let before = PointMassEnvironment.evaluate(trainer.policySnapshot)
        let run = Self.train(trainer, limit: 150, goal: 0.1, evaluate: { PointMassEnvironment.evaluate($0) })
        let last = try #require(run.reports.last)
        print("Point mass: error \(before) → \(run.score) in \(run.updates.map(String.init) ?? "> 150") updates, "
              + "\(String(format: "%.1f", run.seconds)) s, \(last.environmentSteps) steps, "
              + "\(String(format: "%.0f", last.samplesPerSecond)) samples/s, lr \(last.learningRate), "
              + "logStd \(last.meanLogStd), health \(TrainingHealth.assess(run.reports).status)")
        #expect(run.updates != nil, "mean distance to target stayed at \(run.score)")
        let allFinite = run.reports.allSatisfy { $0.isFinite }
        #expect(allFinite)
    }

    /// The rate is judged once per update: it moves by at most one factor, and never rises after an update that
    /// stopped early.
    @Test func learningRateMovesOnceAnUpdate() throws {
        let env = PointMassEnvironment(environmentCount: 64)
        let configuration = Self.toyConfiguration(observations: 2, actions: 1, seed: 3)
        let trainer = try PPOTrainer(environment: env, configuration: configuration)
        let factor = configuration.learningRateFactor
        var previous = configuration.initialLearningRate
        for _ in 0..<30 {
            let r = trainer.update()
            #expect(r.learningRateAtStart == previous)
            let ratio = r.learningRate / r.learningRateAtStart
            #expect(ratio <= factor * 1.0001 && ratio >= 1 / factor * 0.9999, "rate changed by \(ratio) in one update")
            if r.earlyStopped { #expect(r.learningRate <= r.learningRateAtStart) }
            previous = r.learningRate
        }
    }

    /// Changing the ceiling touches the rate and nothing else: steps, updates and the weights carry on.
    @Test func learningRateCeilingChangesInPlace() throws {
        let env = PointMassEnvironment(environmentCount: 64)
        let configuration = Self.toyConfiguration(observations: 2, actions: 1, seed: 5)
        let trainer = try PPOTrainer(environment: env, configuration: configuration)
        _ = trainer.update()
        let before = trainer.state()
        trainer.setLearningRateCeiling(configuration.minimumLearningRate * 2)
        var after = trainer.state()
        #expect(after.learningRate == configuration.minimumLearningRate * 2)
        #expect(after.configuration.maximumLearningRate == configuration.minimumLearningRate * 2)
        #expect(after.parameters == before.parameters && after.environmentSteps == before.environmentSteps
                && after.updateCount == before.updateCount)
        trainer.setLearningRateCeiling(0)
        after = trainer.state()
        #expect(after.configuration.maximumLearningRate == configuration.minimumLearningRate, "never below the minimum")
        let report = trainer.update()
        #expect(report.isFinite && report.learningRate == configuration.minimumLearningRate)
    }

    @Test func ppoSolvesThePointMassWithMirrorAugmentation() throws {
        let flip = SignedPermutation(indices: [0, 1], signs: [-1, -1])
        let mirror = MirrorSymmetry(observation: flip, action: SignedPermutation(indices: [0], signs: [-1]))
        let env = PointMassEnvironment(environmentCount: 64)
        let trainer = try PPOTrainer(environment: env,
                                     configuration: Self.toyConfiguration(observations: 2, actions: 1, seed: 1, mirror: mirror))
        let run = Self.train(trainer, limit: 150, goal: 0.1, evaluate: { PointMassEnvironment.evaluate($0) })
        print("Point mass with mirror: error \(run.score) in \(run.updates.map(String.init) ?? "> 150") updates, "
              + "\(String(format: "%.1f", run.seconds)) s")
        #expect(run.updates != nil)

        // Train on rightward episodes only, evaluate on both directions: the mirrored samples teach the unseen half.
        func trained(_ mirror: MirrorSymmetry?) throws -> Float {
            let t = try PPOTrainer(environment: PointMassEnvironment(environmentCount: 64, rightwardOnly: true),
                                   configuration: Self.toyConfiguration(observations: 2, actions: 1, seed: 5, mirror: mirror))
            for _ in 0..<25 { _ = t.update() }
            return PointMassEnvironment.evaluate(t.policySnapshot)
        }
        let with = try trained(mirror), without = try trained(nil)
        print("Mirror: trained rightward only for 25 updates, error on both directions — augmented \(with), plain \(without)")
        #expect(with < 0.5 * without)
    }

    @Test func ppoSolvesTargetMatchingAndTruncationBootstrapMatters() throws {
        let configuration = Self.toyConfiguration(observations: 3, actions: 4, seed: 3)
        let trainer = try PPOTrainer(environment: TargetMatchingEnvironment(environmentCount: 64), configuration: configuration)
        let before = TargetMatchingEnvironment.evaluate(trainer.policySnapshot)
        let run = Self.train(trainer, limit: 150, goal: 0.02, evaluate: { TargetMatchingEnvironment.evaluate($0) })
        print("Target matching: error \(before) → \(run.score) in \(run.updates.map(String.init) ?? "> 150") updates, "
              + "\(String(format: "%.1f", run.seconds)) s")
        #expect(run.updates != nil, "mean squared error stayed at \(run.score)")

        // Same seed and budget, truncation treated as termination.
        let budget = 40
        func ablation(_ bootstrap: Bool) throws -> (score: Float, meanReturn: Float, explained: Float, valueLoss: Float) {
            var c = configuration
            c.bootstrapOnTruncation = bootstrap
            let t = try PPOTrainer(environment: TargetMatchingEnvironment(environmentCount: 64), configuration: c)
            var reports: [UpdateReport] = []
            for _ in 0..<budget { reports.append(t.update()) }
            let tail = reports.suffix(10)
            return (TargetMatchingEnvironment.evaluate(t.policySnapshot), t.rollout.returns.reduce(0, +) / Float(t.rollout.sampleCount),
                    tail.map(\.explainedVariance).reduce(0, +) / 10, tail.map(\.valueLoss).reduce(0, +) / 10)
        }
        let correct = try ablation(true), wrong = try ablation(false)
        print("After \(budget) updates — bootstrap: error \(correct.score), mean return target \(correct.meanReturn), "
              + "explained variance \(correct.explained); truncation as termination: error \(wrong.score), "
              + "mean return target \(wrong.meanReturn), explained variance \(wrong.explained)")
        #expect(correct.meanReturn > 1.3 * wrong.meanReturn, "value targets should differ")
        #expect(correct.score < wrong.score, "bootstrapping on truncation should learn better")
    }

    // MARK: Determinism and checkpoints

    @Test func trainerIsDeterministicFromASeedAndItsStateRoundTrips() throws {
        let configuration = Self.toyConfiguration(observations: 3, actions: 4, seed: 11)
        func run() throws -> (PPOTrainer, [UpdateReport]) {
            let t = try PPOTrainer(environment: TargetMatchingEnvironment(environmentCount: 32), configuration: configuration)
            return (t, (0..<3).map { _ in t.update() })
        }
        let (a, ra) = try run(), (b, rb) = try run()
        func stripTiming(_ r: UpdateReport) -> UpdateReport {
            var r = r
            r.collectionSeconds = 0; r.updateSeconds = 0; r.collectionSamplesPerSecond = 0
            r.updateSamplesPerSecond = 0; r.samplesPerSecond = 0
            return r
        }
        #expect(ra.map(stripTiming) == rb.map(stripTiming), "two runs from one seed report the same")
        #expect(a.parameters == b.parameters, "and end with identical weights")

        let state = a.state()
        let decoded = try JSONDecoder().decode(PPOTrainerState.self, from: JSONEncoder().encode(state))
        #expect(decoded == state)
        let resumed = try PPOTrainer(environment: TargetMatchingEnvironment(environmentCount: 32), state: decoded)
        #expect(resumed.state() == state)
        #expect(resumed.update().update == 4)
    }

    // MARK: Throughput

    @Test func gpuUpdateTimeForTheHumanoidShape() throws {
        let graph = try Self.graph(observations: 300, actions: 97, hidden: [256, 256])
        let batch = try Self.randomMinibatch(graph, rows: 4096, seed: 1)
        for _ in 0..<5 { _ = graph.update(batch, learningRate: 1e-4, clipRange: 0.2) }
        let clock = ContinuousClock(), start = clock.now
        let iterations = 30
        for _ in 0..<iterations { _ = graph.update(batch, learningRate: 1e-4, clipRange: 0.2) }
        let d = clock.now - start
        let ms = (Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18) / Double(iterations) * 1e3
        print("GPU update, 4096 × (300→256→256→97) actor + critic: \(String(format: "%.2f", ms)) ms/minibatch")
        #expect(ms > 0)
    }
}
