import CoreML
import Foundation

/// Measures this Mac for one character: physics throughput by thread and environment count, policy inference on
/// each backend (including the cost of making new weights usable, since training changes them every update), the
/// whole collection loop per backend, and the GPU update time. Recommends rollout settings from the measured
/// whole-loop throughput, which is what decides: inference on another device can free CPU cores for physics.
///
/// Stages that use the GPU run only when `measureGPU` is set (default: `NBS_GPU_TESTS=1`); the Neural Engine stage
/// only when `measureNeuralEngine` is set (default: `NBS_ANE_TESTS=1`). A stage that does not run is reported as
/// "not measured" with the reason.
public struct ComputeBenchmark: Sendable {
    public struct Options: Sendable, Equatable {
        /// Fewer, shorter measurements (two environment counts, 0.2 s each).
        public var quick: Bool
        /// Environment counts to try; default 16, 32, 64, 128 (quick: 16, 64).
        public var environmentCounts: [Int]
        /// Timed seconds per measurement; default 0.6 (quick: 0.2).
        public var secondsPerMeasurement: Double
        public var measureGPU: Bool
        public var measureNeuralEngine: Bool
        /// Hidden layer widths of the benchmark network; default two layers of the character's suggested width.
        public var hiddenWidths: [Int]?
        /// Control steps per rollout: one rebuild is charged per rollout. Default 24, the PPO default.
        public var rolloutSteps: Int
        public var threadCounts: [Int]?
        public var minibatchRows: Int?

        public init(quick: Bool = false, environmentCounts: [Int]? = nil, secondsPerMeasurement: Double? = nil,
                    measureGPU: Bool = ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1",
                    measureNeuralEngine: Bool = ProcessInfo.processInfo.environment["NBS_ANE_TESTS"] == "1",
                    hiddenWidths: [Int]? = nil, rolloutSteps: Int = 24,
                    threadCounts: [Int]? = nil, minibatchRows: Int? = nil) {
            self.threadCounts = threadCounts
            self.minibatchRows = minibatchRows
            self.quick = quick
            self.environmentCounts = environmentCounts ?? (quick ? [16, 64] : [16, 32, 64, 128])
            self.secondsPerMeasurement = secondsPerMeasurement ?? (quick ? 0.2 : 0.6)
            self.measureGPU = measureGPU
            self.measureNeuralEngine = measureNeuralEngine
            self.hiddenWidths = hiddenWidths
            self.rolloutSteps = max(1, rolloutSteps)
        }
    }

    public let character: EvaluationCharacter
    public let options: Options

    public init(character: EvaluationCharacter, options: Options = Options()) {
        self.character = character
        self.options = options
    }

    public func run() async throws -> BenchmarkReport {
        let machine = MachineInfo.current()
        let counts = Array(Set(options.environmentCounts.filter { $0 > 0 })).sorted()
        guard !counts.isEmpty else { throw BipedError("The benchmark needs at least one environment count.") }
        let threadCounts = Array(Set(options.threadCounts ?? [1, machine.performanceCores, machine.totalCores])).sorted()
        guard !threadCounts.isEmpty, threadCounts.allSatisfy({ (1...256).contains($0) }),
              (1...65536).contains(options.minibatchRows ?? 384),
              counts.allSatisfy({ $0 <= 4096 }) else { throw BipedError("Unsupported benchmark dimensions.") }
        var configuration = character.environment
        configuration.assistStrength = 0

        // A probe environment gives the observation and action sizes.
        let probe = try BipedVectorEnvironment(model: character.makeModel(), roles: character.roles,
                                               configuration: configuration, environmentCount: 1, threadCount: 1)
        let widths = options.hiddenWidths ?? Array(repeating: character.description.summary.suggestedHiddenWidth, count: 2)
        let policy = Self.randomPolicy(observationCount: probe.observationCount, actionCount: probe.actionCount, hidden: widths)
        var notMeasured: [String] = []

        // (a) Physics.
        var physics: [PhysicsMeasurement] = []
        for threads in threadCounts {
            for count in counts {
                let env = try environment(configuration, count: count, threads: threads)
                let rate = try measureLoop(env, inference: nil)
                physics.append(PhysicsMeasurement(threads: threads, environments: count, controlStepsPerSecond: rate))
            }
        }

        // (b) Inference.
        var inference: [InferenceMeasurement] = []
        let cpu = PolicyInference(snapshot: policy, capacity: counts.max() ?? 1)
        let cpuRebuild = timeOnce { cpu.load(policy) }
        for count in counts {
            var observations = [Float](repeating: 0, count: count * policy.observationCount)
            var generator = SeededGenerator(seed: 7)
            for i in observations.indices { observations[i] = generator.nextGaussian() }
            var actions = [Float](repeating: 0, count: count * policy.actionCount)
            let perSecond = timed { cpu.deterministicActions(observations: observations, count: count, into: &actions); return 1 }
            inference.append(InferenceMeasurement(backend: .cpu, environments: count, status: .measured,
                                                  secondsPerBatch: 1 / perSecond, rebuildSeconds: cpuRebuild))
        }

        var runners: [InferenceBackend: (runner: CoreMLPolicyRunner, rebuild: Double)] = [:]
        for backend in [InferenceBackend.coreMLCPU, .coreMLGPU, .coreMLNeuralEngine] {
            let reason: String? = switch backend {
            case .coreMLGPU where !options.measureGPU: "GPU stages run only with NBS_GPU_TESTS=1."
            case .coreMLNeuralEngine where !options.measureNeuralEngine: "Neural Engine stages run only with NBS_ANE_TESTS=1."
            default: nil
            }
            if let reason {
                for count in counts {
                    inference.append(InferenceMeasurement(backend: backend, environments: count, status: .notMeasured, note: reason))
                }
                notMeasured.append("\(backend.label) inference: \(reason)")
                continue
            }
            do {
                let (runner, rebuild) = try await coreMLRunner(policy, backend: backend, counts: counts)
                let plan = try? await runner.devicePlan()
                var measured = [InferenceMeasurement]()
                for count in counts {
                    var observations = [Float](repeating: 0, count: count * policy.observationCount)
                    var generator = SeededGenerator(seed: 7)
                    for i in observations.indices { observations[i] = generator.nextGaussian() }
                    let perSecond = try timed { _ = try runner.actions(observations: observations, rows: count); return 1 }
                    let predicted = try runner.actions(observations: observations, rows: count)
                    var expected = [Float](repeating: 0, count: count * policy.actionCount)
                    cpu.deterministicActions(observations: observations, count: count, into: &expected)
                    guard predicted.count == expected.count, predicted.allSatisfy(\.isFinite),
                          expected.allSatisfy(\.isFinite) else { throw BipedError("Invalid predicted actions.") }
                    let error = zip(predicted, expected).reduce(0.0) { max($0, Double(abs($1.0 - $1.1))) }
                    guard error <= (backend == .coreMLNeuralEngine ? 0.02 : 0.0001) else {
                        throw BipedError("Action tolerance exceeded (\(error)) at batch \(count).")
                    }
                    measured.append(InferenceMeasurement(backend: backend, environments: count, status: .measured,
                                                         secondsPerBatch: 1 / perSecond, rebuildSeconds: rebuild,
                                                         plannedOperations: plan, maxActionError: error))
                }
                runners[backend] = (runner, rebuild)
                inference.append(contentsOf: measured)
            } catch {
                let reason = "Core ML failed: \(error)"
                for count in counts {
                    inference.append(InferenceMeasurement(backend: backend, environments: count, status: .notMeasured, note: reason))
                }
                notMeasured.append("\(backend.label) inference: \(reason)")
            }
        }

        // (c) The whole collection loop, per backend, at performance-core and all-core thread counts.
        var loops: [LoopMeasurement] = []
        let loopThreads = options.threadCounts == nil ? Array(Set([machine.performanceCores, machine.totalCores])).sorted() : threadCounts
        for backend in InferenceBackend.allCases {
            let rebuild: Double
            let source: LoopInference
            if backend == .cpu {
                rebuild = cpuRebuild
                source = .cpu(cpu)
            } else if let entry = runners[backend] {
                rebuild = entry.rebuild
                source = .coreML(entry.runner)
            } else {
                for count in counts {
                    for threads in loopThreads {
                        loops.append(LoopMeasurement(backend: backend, environments: count, threads: threads, status: .notMeasured,
                                                     note: "Inference on this backend was not measured."))
                    }
                }
                continue
            }
            for count in counts {
                for threads in loopThreads {
                    let env = try environment(configuration, count: count, threads: threads)
                    let rate = try measureLoop(env, inference: source)
                    let rollout = Double(count * options.rolloutSteps)
                    loops.append(LoopMeasurement(backend: backend, environments: count, threads: threads, status: .measured,
                                                 samplesPerSecond: rate,
                                                 samplesPerSecondWithRebuild: rollout / (rollout / rate + rebuild)))
                }
            }
        }

        // (d) The update.
        let rows = options.minibatchRows ?? (64 * options.rolloutSteps / 4)
        let update: UpdateMeasurement
        if options.measureGPU {
            update = measureUpdate(observationCount: policy.observationCount, actionCount: policy.actionCount, widths: widths, rows: rows)
        } else {
            update = UpdateMeasurement(status: .notMeasured, minibatchRows: rows, note: "GPU stages run only with NBS_GPU_TESTS=1.")
            notMeasured.append("GPU update (ActorCriticGraph): GPU stages run only with NBS_GPU_TESTS=1.")
        }

        return BenchmarkReport(
            machine: machine, character: character.name, observationCount: policy.observationCount,
            actionCount: policy.actionCount, hiddenWidths: widths, rolloutSteps: options.rolloutSteps, quick: options.quick,
            physics: physics, inference: inference, wholeLoop: loops, update: update,
            recommended: Self.recommend(loops: loops, physics: physics, rolloutSteps: options.rolloutSteps),
            notMeasured: notMeasured)
    }

    // MARK: Measurement

    enum LoopInference {
        case cpu(PolicyInference)
        case coreML(CoreMLPolicyRunner)
    }

    private func environment(_ configuration: BipedEnvironmentConfiguration, count: Int,
                             threads: Int) throws -> BipedVectorEnvironment {
        try BipedVectorEnvironment(model: character.makeModel(), roles: character.roles, configuration: configuration,
                                   environmentCount: count, threadCount: threads)
    }

    /// Control steps per second (environments × steps) of observe → infer → step, or of stepping alone with zero
    /// actions when `inference` is nil.
    private func measureLoop(_ env: BipedVectorEnvironment, inference: LoopInference?) throws -> Double {
        let count = env.environmentCount
        let buffers = StepBuffers(environmentCount: count, observationCount: env.observationCount)
        env.reset(seed: 1, into: buffers)
        var actions = [Float](repeating: 0, count: count * env.actionCount)
        return try timed {
            switch inference {
            case .cpu(let cpu)?: cpu.deterministicActions(observations: buffers.observations, count: count, into: &actions)
            case .coreML(let runner)?: actions = try runner.actions(observations: buffers.observations, rows: count)
            case nil: break
            }
            env.step(actions: actions, into: buffers)
            return count
        }
    }

    /// Units per second of `body` (which returns the units it did), after two warm-up calls, over at least
    /// `secondsPerMeasurement` and three calls.
    private func timed(_ body: () throws -> Int) rethrows -> Double {
        _ = try body()
        _ = try body()
        let clock = ContinuousClock(), start = clock.now
        var units = 0, calls = 0
        while calls < 3 || (clock.now - start) / .seconds(1) < options.secondsPerMeasurement {
            units += try body()
            calls += 1
        }
        return Double(units) / max((clock.now - start) / .seconds(1), 1e-9)
    }

    private func timeOnce(_ body: () throws -> Void) rethrows -> Double {
        let clock = ContinuousClock(), start = clock.now
        try body()
        return (clock.now - start) / .seconds(1)
    }

    /// Writes, compiles and loads the policy for `backend`, returning the runner and the seconds that took.
    private func coreMLRunner(_ policy: PolicySnapshot, backend: InferenceBackend,
                              counts: [Int]) async throws -> (CoreMLPolicyRunner, Double) {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("nbs-benchmark-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let package = folder.appendingPathComponent("policy.mlpackage")
        let units: MLComputeUnits = switch backend {
        case .coreMLGPU: .cpuAndGPU
        case .coreMLNeuralEngine: .cpuAndNeuralEngine
        default: .cpuOnly
        }
        let precision: CoreMLPolicyExporter.Precision = backend == .coreMLNeuralEngine ? .float16 : .float32
        let clock = ContinuousClock(), start = clock.now
        try CoreMLPolicyExporter.write(policy, to: package, options: .init(precision: precision, batch: .enumerated(counts)))
        let runner = try await CoreMLPolicyRunner.load(packageURL: package, computeUnits: units)
        return (runner, (clock.now - start) / .seconds(1))
    }

    private func measureUpdate(observationCount: Int, actionCount: Int, widths: [Int], rows: Int) -> UpdateMeasurement {
        do {
            let configuration = ActorCriticConfiguration(observationCount: observationCount, actionCount: actionCount,
                                                         actorHidden: widths, criticHidden: widths)
            var generator = SeededGenerator(seed: 11)
            let graph = try ActorCriticGraph(configuration: configuration,
                                             parameters: .initial(configuration, generator: &generator))
            let batch = try graph.makeMinibatch(capacity: rows)
            for i in batch.observations.indices { batch.observations[i] = generator.nextGaussian() }
            for i in batch.preTanhActions.indices { batch.preTanhActions[i] = 0.3 * generator.nextGaussian() }
            for r in 0..<rows {
                batch.oldLogProbabilities[r] = -Float(actionCount)
                batch.advantages[r] = generator.nextGaussian()
                batch.returns[r] = generator.nextGaussian()
                batch.oldValues[r] = generator.nextGaussian()
            }
            let perSecond = timed { _ = graph.update(batch, learningRate: 1e-5, clipRange: 0.2); return 1 }
            return UpdateMeasurement(status: .measured, minibatchRows: rows, secondsPerMinibatch: 1 / perSecond)
        } catch {
            return UpdateMeasurement(status: .notMeasured, minibatchRows: rows, note: "The GPU update could not run: \(error)")
        }
    }

    // MARK: Recommendation

    /// The measured whole-loop combination with the highest throughput once rebuild cost is charged.
    static func recommend(loops: [LoopMeasurement], physics: [PhysicsMeasurement], rolloutSteps: Int) -> RecommendedSettings {
        let measured = loops.filter { $0.status == .measured && ($0.samplesPerSecondWithRebuild ?? 0) > 0 }
        guard let best = measured.max(by: { ($0.samplesPerSecondWithRebuild ?? 0) < ($1.samplesPerSecondWithRebuild ?? 0) }) else {
            let fallback = physics.max { $0.controlStepsPerSecond < $1.controlStepsPerSecond }
            return RecommendedSettings(environmentCount: fallback?.environments ?? 64, threadCount: fallback?.threads ?? 1,
                                       inferenceBackend: .cpu, samplesPerSecond: 0,
                                       reasoning: "No whole-loop measurement ran, so the fastest physics setting is suggested with CPU inference.")
        }
        let f = { (x: Double) in String(Int(x.rounded())) }
        var reasons = ["\(best.backend.label) with \(best.environments) environments on \(best.threads) threads collected "
                       + "\(f(best.samplesPerSecondWithRebuild ?? 0)) samples per second including one weight rebuild per "
                       + "\(rolloutSteps)-step rollout, the most of any measured combination."]
        for backend in InferenceBackend.allCases where backend != best.backend {
            let options = loops.filter { $0.backend == backend }
            if let top = options.filter({ $0.status == .measured })
                .max(by: { ($0.samplesPerSecondWithRebuild ?? 0) < ($1.samplesPerSecondWithRebuild ?? 0) }) {
                reasons.append("Best with \(backend.label): \(f(top.samplesPerSecondWithRebuild ?? 0)) samples/s "
                               + "(\(top.environments) environments, \(top.threads) threads).")
            } else {
                reasons.append("\(backend.label): not measured.")
            }
        }
        return RecommendedSettings(environmentCount: best.environments, threadCount: best.threads,
                                   inferenceBackend: best.backend, samplesPerSecond: best.samplesPerSecondWithRebuild ?? 0,
                                   reasoning: reasons.joined(separator: " "))
    }

    /// A policy with seeded random weights of the given shape (the benchmark measures cost, not behaviour).
    static func randomPolicy(observationCount: Int, actionCount: Int, hidden: [Int]) -> PolicySnapshot {
        var generator = SeededGenerator(seed: 3)
        let sizes = [observationCount] + hidden + [actionCount]
        let layers = zip(sizes, sizes.dropFirst()).map { inputs, outputs in
            let scale = 1 / Float(inputs).squareRoot()
            return DenseLayer(inputCount: inputs, outputCount: outputs,
                              weights: (0..<(inputs * outputs)).map { _ in scale * generator.nextGaussian() },
                              biases: [Float](repeating: 0, count: outputs))
        }
        return PolicySnapshot(actor: MLPWeights(layers: layers, hiddenActivation: .elu, outputActivation: .identity),
                              observationNormalizer: .identity(count: observationCount),
                              logStd: [Float](repeating: -0.5, count: actionCount))
    }
}
