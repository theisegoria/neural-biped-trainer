import Foundation
@testable import NeuralBipedKit

/// GPU tests run only with `NBS_GPU_TESTS=1`.
let gpuTestsEnabled = ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1"

/// A 1-D point mass that must reach and hold a target. Observation `[target − x, v]`, action a force in [−1, 1],
/// dense reward `−(target − x)² − 0.01·a²`. Leaving |x| > 3 terminates (reward −10); 100 steps truncate.
/// With `rightwardOnly`, every episode starts left of its target, so only half of the symmetric task is seen.
final class PointMassEnvironment: VectorEnvironment {
    let environmentCount: Int
    let observationCount = 2
    let actionCount = 1
    let rightwardOnly: Bool
    static let timeLimit = 100
    private var x: [Float], v: [Float], target: [Float], steps: [Int]
    private var generator = SeededGenerator(seed: 0)

    init(environmentCount: Int, rightwardOnly: Bool = false) {
        self.environmentCount = environmentCount
        self.rightwardOnly = rightwardOnly
        x = .init(repeating: 0, count: environmentCount)
        v = x; target = x
        steps = .init(repeating: 0, count: environmentCount)
    }

    private func start(_ e: Int) {
        x[e] = Float.random(in: rightwardOnly ? -1...0 : -1...1, using: &generator)
        target[e] = Float.random(in: rightwardOnly ? 0.2...1 : -1...1, using: &generator)
        v[e] = 0
        steps[e] = 0
    }

    private func observe(_ e: Int, into o: inout [Float]) {
        o[e * 2] = target[e] - x[e]
        o[e * 2 + 1] = v[e]
    }

    func reset(seed: UInt64, into buffers: StepBuffers) {
        generator = SeededGenerator(seed: seed)
        for e in 0..<environmentCount { start(e); observe(e, into: &buffers.observations) }
    }

    func step(actions: [Float], into buffers: StepBuffers) {
        let dt: Float = 0.05
        for e in 0..<environmentCount {
            let a = max(-1, min(1, actions[e]))
            v[e] = 0.98 * v[e] + 2 * a * dt
            x[e] += v[e] * dt
            steps[e] += 1
            let d = target[e] - x[e]
            let out = abs(x[e]) > 3
            buffers.rewards[e] = out ? -10 : -d * d - 0.01 * a * a
            buffers.terminated[e] = out
            buffers.truncated[e] = !out && steps[e] >= Self.timeLimit
            if out || buffers.truncated[e] {
                observe(e, into: &buffers.finalObservations)
                start(e)
            }
            observe(e, into: &buffers.observations)
        }
    }

    /// Mean |target − x| over the last half of a deterministic episode from fresh starts.
    static func evaluate(_ snapshot: PolicySnapshot, environmentCount: Int = 64, seed: UInt64 = 999) -> Float {
        let env = PointMassEnvironment(environmentCount: environmentCount)
        let buffers = StepBuffers(environmentCount: environmentCount, observationCount: 2)
        env.reset(seed: seed, into: buffers)
        let policy = PolicyInference(snapshot: snapshot, capacity: environmentCount)
        var actions = [Float](repeating: 0, count: environmentCount)
        var error: Float = 0
        for t in 0..<(timeLimit - 1) {
            policy.deterministicActions(observations: buffers.observations, count: environmentCount, into: &actions)
            env.step(actions: actions, into: buffers)
            if t >= timeLimit / 2 { for e in 0..<environmentCount { error += abs(buffers.observations[e * 2]) } }
        }
        return error / Float(environmentCount * (timeLimit - 1 - timeLimit / 2))
    }
}

/// A 4-D action must match a target that depends on the state: observation `[sin φ, cos φ, c]` with φ advancing
/// each step and `c` drawn per episode; target `tⱼ = 0.8·sin(φ + jπ/2 + c)`; reward `1 − mean (aⱼ − tⱼ)²`
/// (positive, so the value of a state is large and truncation matters). Episodes never terminate; 40 steps
/// truncate.
final class TargetMatchingEnvironment: VectorEnvironment {
    let environmentCount: Int
    let observationCount = 3
    let actionCount = 4
    static let timeLimit = 40
    private var phase: [Float], offset: [Float], steps: [Int]
    private var generator = SeededGenerator(seed: 0)

    init(environmentCount: Int) {
        self.environmentCount = environmentCount
        phase = .init(repeating: 0, count: environmentCount)
        offset = phase
        steps = .init(repeating: 0, count: environmentCount)
    }

    static func target(phase: Float, offset: Float, _ j: Int) -> Float { 0.8 * sinf(phase + Float(j) * .pi / 2 + offset) }

    private func start(_ e: Int) {
        phase[e] = Float.random(in: 0..<(2 * .pi), using: &generator)
        offset[e] = Float.random(in: -1...1, using: &generator)
        steps[e] = 0
    }

    private func observe(_ e: Int, into o: inout [Float]) {
        o[e * 3] = sinf(phase[e]); o[e * 3 + 1] = cosf(phase[e]); o[e * 3 + 2] = offset[e]
    }

    func reset(seed: UInt64, into buffers: StepBuffers) {
        generator = SeededGenerator(seed: seed)
        for e in 0..<environmentCount { start(e); observe(e, into: &buffers.observations) }
    }

    func step(actions: [Float], into buffers: StepBuffers) {
        for e in 0..<environmentCount {
            var error: Float = 0
            for j in 0..<4 {
                let d = actions[e * 4 + j] - Self.target(phase: phase[e], offset: offset[e], j)
                error += d * d
            }
            buffers.rewards[e] = 1 - error / 4
            phase[e] += 0.3
            steps[e] += 1
            buffers.terminated[e] = false
            buffers.truncated[e] = steps[e] >= Self.timeLimit
            if buffers.truncated[e] {
                observe(e, into: &buffers.finalObservations)
                start(e)
            }
            observe(e, into: &buffers.observations)
        }
    }

    /// Mean squared error per action dimension of the deterministic policy over one episode length.
    static func evaluate(_ snapshot: PolicySnapshot, environmentCount: Int = 64, seed: UInt64 = 999) -> Float {
        let env = TargetMatchingEnvironment(environmentCount: environmentCount)
        let buffers = StepBuffers(environmentCount: environmentCount, observationCount: 3)
        env.reset(seed: seed, into: buffers)
        let policy = PolicyInference(snapshot: snapshot, capacity: environmentCount)
        var actions = [Float](repeating: 0, count: environmentCount * 4)
        var meanReward: Float = 0
        for _ in 0..<timeLimit {
            policy.deterministicActions(observations: buffers.observations, count: environmentCount, into: &actions)
            env.step(actions: actions, into: buffers)
            meanReward += buffers.rewards.reduce(0, +) / Float(environmentCount)
        }
        return 1 - meanReward / Float(timeLimit)
    }
}
