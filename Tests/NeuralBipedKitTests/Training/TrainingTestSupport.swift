import Darwin
import Foundation
import Synchronization
@testable import NeuralBipedKit

/// A contextual bandit stretched into short episodes: each step shows a cue `c = ±1` and rewards
/// `-(a - 0.5 c)²`; episodes truncate after 10 steps. Observation `[c, step / 10]`. It has every optional
/// capability a run uses, and an unstable mode that sometimes returns NaN observations and counts an instability.
final class CueEnvironment: VectorEnvironment, AssistControllable, FrameProviding, InstabilityReporting, RewardTermReporting {
    let environmentCount: Int
    let observationCount = 2
    let actionCount = 1
    let unstable: Bool
    var assistStrength = 0.0
    private(set) var instabilityCount = 0
    let rewardTermNames = ["tracking", "effort"]
    private var cue: [Float], step: [Int], lastTerms: [[Double]]
    private var generator = SeededGenerator(seed: 0)

    init(environmentCount: Int, unstable: Bool = false) {
        self.environmentCount = environmentCount
        self.unstable = unstable
        cue = .init(repeating: 1, count: environmentCount)
        step = .init(repeating: 0, count: environmentCount)
        lastTerms = .init(repeating: [0, 0], count: environmentCount)
    }

    private func observe(_ e: Int, into o: inout [Float]) {
        o[2 * e] = cue[e]
        o[2 * e + 1] = Float(step[e]) / 10
    }

    func reset(seed: UInt64, into buffers: StepBuffers) {
        generator = SeededGenerator(seed: seed)
        for e in 0..<environmentCount {
            cue[e] = generator.next() & 1 == 0 ? 1 : -1
            step[e] = 0
            observe(e, into: &buffers.observations)
        }
    }

    func step(actions: [Float], into buffers: StepBuffers) {
        for e in 0..<environmentCount {
            let a = actions[e].isFinite ? min(max(actions[e], -1), 1) : 0
            let error = a - 0.5 * cue[e]
            lastTerms[e] = [Double(-error * error), Double(-0.01 * a * a)]
            buffers.rewards[e] = -error * error - 0.01 * a * a
            buffers.terminated[e] = false
            step[e] += 1
            buffers.truncated[e] = step[e] >= 10
            if buffers.truncated[e] {
                observe(e, into: &buffers.finalObservations)
                step[e] = 0
            }
            cue[e] = generator.next() & 1 == 0 ? 1 : -1
            observe(e, into: &buffers.observations)
            if unstable, generator.next() % 50 == 0 {
                buffers.observations[2 * e] = .nan
                instabilityCount += 1
            }
        }
    }

    func rewardTerms(environment: Int) -> [Double] { lastTerms[environment] }

    func viewerFrame(environment: Int) -> ViewerFrame {
        ViewerFrame(bodyPositions: [.zero, SIMD3(cue[environment], 0, 1)], bodyOrientations: [SIMD4(0, 0, 0, 1), SIMD4(0, 0, 0, 1)],
                    contactPoints: [], centerOfMass: SIMD3(cue[environment], 0, 1), command: .zero, time: Double(step[environment]) / 60)
    }
}

/// A task over `CueEnvironment`, mirrored by `c → -c`, `a → -a`.
struct CueTask: TrainingTask {
    var unstable = false
    var observationCount: Int { 2 }
    var actionCount: Int { 1 }
    var mirror: MirrorSymmetry? {
        MirrorSymmetry(observation: SignedPermutation(indices: [0, 1], signs: [-1, 1]),
                       action: SignedPermutation(indices: [0], signs: [-1]))
    }
    var frameHeader: FrameHeader? {
        FrameHeader(bodyNames: ["world", "mass"], rewardTermNames: ["tracking", "effort"], commandCount: 3,
                    shapes: [FrameHeader.Shape(bodyIndex: 1, kind: .sphere, size: SIMD3(0.1, 0, 0))])
    }

    func makeEnvironment(configuration: BipedEnvironmentConfiguration, count: Int, threads: Int) throws -> any VectorEnvironment {
        let environment = CueEnvironment(environmentCount: count, unstable: unstable)
        environment.assistStrength = configuration.assistStrength
        return environment
    }
}

/// Passes a scenario per cue when the deterministic action has the right sign and at least `margin` magnitude.
struct CueEvaluator: PolicyEvaluating {
    var margin: Float = 0.2
    var suiteName: String { "cue" }
    func evaluate(_ policy: PolicySnapshot, stage: String?) throws -> EvaluationReport {
        let inference = PolicyInference(snapshot: policy, capacity: 2)
        var actions = [Float](repeating: 0, count: 2)
        inference.deterministicActions(observations: [1, 0.5, -1, 0.5], count: 2, into: &actions)
        return EvaluationReport(suite: suiteName, scenarios: [
            .init(name: "cue+", passed: actions[0] > margin, metrics: ["action": Double(actions[0])]),
            .init(name: "cue-", passed: actions[1] < -margin, metrics: ["action": Double(actions[1])]),
        ])
    }
}

/// An evaluator whose results are scripted, for curriculum logic.
func report(passed: Int, of total: Int) -> EvaluationReport {
    EvaluationReport(suite: "fake", scenarios: (0..<total).map { .init(name: "s\($0)", passed: $0 < passed, metrics: [:]) })
}

enum TrainingFixtures {
    /// A fresh folder in the temporary directory.
    static func folder(_ name: String) -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nbs-training-\(name)-\(UUID().uuidString.prefix(8))")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// A small configuration for `CueTask`: 16 environments × 16 steps per update, a 32-wide network.
    static func cueConfiguration(updates: Int, checkpointEvery: Int = 2, curriculum: [CurriculumStage] = []) -> RunConfiguration {
        let network = ActorCriticConfiguration(observationCount: 2, actionCount: 1, actorHidden: [32, 32], criticHidden: [32, 32])
        let ppo = PPOConfiguration(network: network, stepsPerRollout: 16, epochs: 4, minibatchCount: 4, initialLearningRate: 1e-3)
        var c = RunConfiguration(character: .builtIn(name: "cue", options: [:]), ppo: ppo, environmentCount: 16, threadCount: 1,
                                 seed: 11, budget: RunBudget(maximumSamples: updates * 16 * 16, maximumMinutes: 5),
                                 curriculum: curriculum, checkpoints: CheckpointPolicy(everyUpdates: checkpointEvery, everySeconds: 600),
                                 evaluation: EvaluationCadence(everyUpdates: 2))
        c.environment = BipedEnvironmentConfiguration()
        return c
    }

    /// A synthetic update report.
    static func update(_ index: Int, kl: Float = 0.005, valueLoss: Float = 1, gradientNorm: Float = 1, logStd: Float = -0.5,
                       meanReturn: Float? = 1, skipped: Int = 0, samplesPerSecond: Double = 1000) -> UpdateReport {
        UpdateReport(update: index, environmentSteps: index * 100, policyLoss: skipped == 4 ? .nan : 0.01,
                     valueLoss: skipped == 4 ? .nan : valueLoss, entropy: 1, approximateKL: skipped == 4 ? .nan : kl,
                     maximumKL: kl, clipFraction: 0.1, gradientNorm: skipped == 4 ? .nan : gradientNorm,
                     maximumGradientNorm: gradientNorm, minibatches: 4, nonFiniteMinibatches: skipped, epochsCompleted: 1,
                     earlyStopped: false, learningRateAtStart: 3e-4, learningRate: 3e-4, clipRange: 0.2, targetKL: 0.01,
                     meanLogStd: logStd, minimumLogStd: logStd, maximumLogStd: logStd, meanEpisodeReturn: meanReturn,
                     meanEpisodeLength: 10, completedEpisodes: 4, meanReward: 0.1, explainedVariance: 0.5,
                     collectionSeconds: 0.1, updateSeconds: 0.1, collectionSamplesPerSecond: samplesPerSecond,
                     updateSamplesPerSecond: samplesPerSecond, samplesPerSecond: samplesPerSecond)
    }

    static func interventions(_ run: URL) throws -> [InterventionRecord] {
        try MetricsLog<InterventionRecord>.read(RunLayout.url(RunLayout.interventions, in: run))
    }

    static func metrics(_ run: URL) throws -> [MetricsRecord] {
        try MetricsLog<MetricsRecord>.read(RunLayout.url(RunLayout.metrics, in: run))
    }
}

/// A blocking client for the run's sockets.
final class SocketClient {
    let fd: Int32

    init(_ url: URL) throws {
        fd = try UnixSocket.connect(to: url)
        var timeout = timeval(tv_sec: 5, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
    }

    deinit { close(fd) }

    func send(_ line: String) {
        let bytes = Array((line + "\n").utf8)
        _ = bytes.withUnsafeBytes { write(fd, $0.baseAddress, $0.count) }
    }

    func readLine() -> String? {
        var line: [UInt8] = []
        var byte: UInt8 = 0
        while read(fd, &byte, 1) == 1 {
            if byte == 0x0A { return String(decoding: line, as: UTF8.self) }
            line.append(byte)
        }
        return nil
    }

    func command(_ command: RunControlCommand) throws -> RunControlReply {
        send(String(decoding: try FormatsJSON.compactEncoder().encode(command), as: UTF8.self))
        guard let line = readLine() else { throw BipedError("no reply") }
        return try FormatsJSON.decoder().decode(RunControlReply.self, from: Data(line.utf8))
    }

    /// Reads framed packets until `count` arrive or nothing arrives for `quiet` seconds.
    func packets(upTo count: Int, quiet: Double) -> [[UInt8]] {
        var timeout = timeval(tv_sec: Int(quiet), tv_usec: Int32((quiet - Double(Int(quiet))) * 1e6))
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        var reader = FrameStreamReader()
        var packets: [[UInt8]] = []
        var buffer = [UInt8](repeating: 0, count: 1 << 16)
        while packets.count < count {
            let n = buffer.withUnsafeMutableBytes { read(fd, $0.baseAddress, $0.count) }
            guard n > 0 else { break }
            reader.append(buffer.prefix(n))
            while let packet = try? reader.next() { packets.append(packet) }
        }
        return packets
    }
}
