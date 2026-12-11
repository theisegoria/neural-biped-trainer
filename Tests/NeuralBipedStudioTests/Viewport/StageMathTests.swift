import Foundation
import NeuralBipedKit
import Testing
import simd
@testable import NeuralBipedStudio

@Suite struct StageAxesTests {
    @Test func positionsMapZUpToYUp() {
        // MuJoCo forward (x) stays x, up (z) becomes y, left (y) becomes -z.
        #expect(StageAxes.stage([1, 0, 0]) == [1, 0, 0])
        #expect(StageAxes.stage([0, 0, 1]) == [0, 1, 0])
        #expect(StageAxes.stage([0, 1, 0]) == [0, 0, -1])
        #expect(StageAxes.stage([2, 3, 4]) == [2, 4, -3])
        #expect(StageAxes.mujoco(StageAxes.stage([2, 3, 4])) == [2, 3, 4])
    }

    @Test func yawAboutZBecomesYawAboutY() {
        // 90° about MuJoCo z turns forward (x) to left (y); on the stage, forward x turns to -z.
        let h = Float(0.5).squareRoot()
        let q = StageAxes.stage(wxyz: SIMD4(h, 0, 0, h))
        #expect(StageTest.close(q.act([1, 0, 0]), [0, 0, -1]))
        #expect(StageTest.sameRotation(q, simd_quatf(angle: .pi / 2, axis: [0, 1, 0])))
    }

    @Test func quaternionMappingCommutesWithRotation() {
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<50 {
            let axis = simd_normalize(SIMD3<Float>(.random(in: -1...1, using: &rng), .random(in: -1...1, using: &rng), .random(in: -1...1, using: &rng)) + 1e-3)
            let mq = simd_quatf(angle: .random(in: -3...3, using: &rng), axis: axis)
            let v = SIMD3<Float>(.random(in: -1...1, using: &rng), .random(in: -1...1, using: &rng), .random(in: -1...1, using: &rng))
            let wxyz = SIMD4(mq.real, mq.imag.x, mq.imag.y, mq.imag.z)
            #expect(StageTest.close(StageAxes.stage(mq.act(v)), StageAxes.stage(wxyz: wxyz).act(StageAxes.stage(v)), 1e-4))
        }
    }

    @Test func degenerateQuaternionsBecomeIdentityAndOthersAreNormalised() {
        #expect(StageAxes.stage(wxyz: .zero) == simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
        #expect(StageAxes.stage(wxyz: SIMD4(.nan, 0, 0, 0)) == simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
        #expect(StageTest.close(simd_length(StageAxes.stage(wxyz: SIMD4(2, 0, 0, 0)).vector), 1))
    }
}

@Suite struct StageBlendTests {
    @Test func lerpAndSlerpHitEndpointsAndMidpoint() {
        #expect(StageBlend.lerp([0, 0, 0], [2, 4, 6], 0.5) == [1, 2, 3])
        let a = simd_quatf(angle: 0, axis: [0, 1, 0]), b = simd_quatf(angle: 1.2, axis: [0, 1, 0])
        #expect(StageTest.sameRotation(StageBlend.slerp(a, b, 0), a))
        #expect(StageTest.sameRotation(StageBlend.slerp(a, b, 1), b))
        #expect(StageTest.sameRotation(StageBlend.slerp(a, b, 0.5), simd_quatf(angle: 0.6, axis: [0, 1, 0])))
        #expect(StageTest.sameRotation(StageBlend.slerp(a, b, 0.25), simd_quatf(angle: 0.3, axis: [0, 1, 0])))
    }

    @Test func slerpTakesTheShortArc() {
        let a = simd_quatf(angle: 0.2, axis: [0, 0, 1])
        let b = simd_quatf(angle: 0.6, axis: [0, 0, 1])
        let negB = simd_quatf(vector: -b.vector)   // same rotation, opposite hemisphere
        let mid = StageBlend.slerp(a, negB, 0.5)
        #expect(StageTest.sameRotation(mid, simd_quatf(angle: 0.4, axis: [0, 0, 1])))
        // A blend of a rotation with itself stays put even when signs differ.
        #expect(StageTest.sameRotation(StageBlend.slerp(b, negB, 0.5), b))
    }
}

@Suite struct StageInterpolatorTests {
    @Test func firstFrameIsShownAndRepeatsAreDropped() {
        var s = StageInterpolator()
        #expect(s.push(StageTest.frame(time: 0, step: 0, position: [1, 2, 3]), arrival: 0) == .discontinuity)
        #expect(s.push(StageTest.frame(time: 0, step: 0, position: [1, 2, 3]), arrival: 0.01) == .duplicate)
        var pose = StagePose(bodyCount: 0)
        #expect(s.sample(into: &pose))
        #expect(pose.bodyCount == 2)
        #expect(pose.positions[0] == StageAxes.stage([1, 2, 3]))
    }

    @Test func malformedFramesAreRejected() {
        var s = StageInterpolator()
        var f = StageTest.frame(time: 0, step: 0, position: .zero)
        f.bodyOrientations.removeLast()
        #expect(s.push(f, arrival: 0) == .invalid)
        var pose = StagePose(bodyCount: 0)
        #expect(!s.sample(into: &pose))
    }

    @Test func discontinuitiesAreDetected() {
        var s = StageInterpolator()
        s.push(StageTest.frame(time: 1, step: 10, position: .zero), arrival: 0)
        #expect(s.push(StageTest.frame(time: 1.033, step: 11, position: [0.03, 0, 0]), arrival: 0.033) == .appended)
        // Time going backwards: an episode reset.
        #expect(s.push(StageTest.frame(time: 0, step: 0, position: [0.03, 0, 0]), arrival: 0.066) == .discontinuity)
        #expect(s.count == 1)
        // A teleport at normal frame spacing.
        #expect(s.push(StageTest.frame(time: 0.033, step: 1, position: [5, 0, 0]), arrival: 0.1) == .discontinuity)
        // A long gap in simulation time.
        #expect(s.push(StageTest.frame(time: 2, step: 60, position: [5, 0, 0]), arrival: 0.13) == .discontinuity)
        // A new body count.
        #expect(s.push(StageTest.frame(time: 2.033, step: 61, bodies: 3, position: [5, 0, 0]), arrival: 0.16) == .discontinuity)
        #expect(s.bodyCount == 3)
    }

    @Test func interpolatesBetweenTheFramesAroundThePlayhead() {
        var s = StageInterpolator()
        s.push(StageTest.frame(time: 0, step: 0, position: [0, 0, 0]), arrival: 0)
        s.push(StageTest.frame(time: 0.1, step: 1, position: [0.1, 0, 0]), arrival: 0.1)
        // Playhead starts at the first frame; advancing moves it toward the second.
        s.advance(dt: 0.05, paused: false)
        var pose = StagePose(bodyCount: 2)
        s.sample(into: &pose)
        #expect(pose.positions[0].x > 0 && pose.positions[0].x < 0.1)
        #expect(StageTest.close(pose.positions[0].x, Float(s.playhead) * 1, 1e-5))
    }

    @Test func pausedHoldsThePose() {
        var s = StageInterpolator()
        s.push(StageTest.frame(time: 0, step: 0, position: [0, 0, 0]), arrival: 0)
        s.push(StageTest.frame(time: 0.1, step: 1, position: [0.1, 0, 0]), arrival: 0.1)
        let before = s.playhead
        s.advance(dt: 0.05, paused: true)
        #expect(s.playhead == before)
    }

    @Test func smoothingOffShowsTheNewestFrame() {
        var s = StageInterpolator()
        s.smoothing = false
        s.push(StageTest.frame(time: 0, step: 0, position: [0, 0, 0]), arrival: 0)
        s.push(StageTest.frame(time: 0.033, step: 1, position: [0.05, 0, 0]), arrival: 0.033)
        var pose = StagePose(bodyCount: 2)
        s.sample(into: &pose)
        #expect(pose.positions[0].x == 0.05)
    }

    /// Feeds a body moving at 1 m/s at `rate` Hz with arrival jitter, advances at 60 Hz, and returns the shown
    /// per-tick speeds after the stream settles, plus the interpolator.
    private func run(rate: Double, jitter: Double, seconds: Double = 4) -> (speeds: [Float], s: StageInterpolator) {
        var s = StageInterpolator()
        var rng = SeededGenerator(seed: 7)
        let tick = 1.0 / 60
        var nextFrame = 0, wall = 0.0
        var pose = StagePose(bodyCount: 2)
        var speeds: [Float] = []
        var lastX: Float?
        var arrivals: [Double] = (0..<Int(seconds * rate)).map { Double($0) / rate + Double.random(in: 0...jitter, using: &rng) }
        arrivals.sort()
        while wall < seconds {
            while nextFrame < arrivals.count, arrivals[nextFrame] <= wall {
                let t = Double(nextFrame) / rate
                s.push(StageTest.frame(time: t, step: UInt64(nextFrame), position: [Float(t), 0, 0]), arrival: arrivals[nextFrame])
                nextFrame += 1
            }
            s.advance(dt: tick, paused: false)
            s.sample(into: &pose)
            let x = pose.positions[0].x
            if wall > 1, let lastX { speeds.append((x - lastX) / Float(tick)) }
            lastX = x
            wall += tick
        }
        return (speeds, s)
    }

    @Test(arguments: [30.0, 60.0])
    func jitteryStreamsPlaySmoothly(rate: Double) {
        let (speeds, s) = run(rate: rate, jitter: 0.4 / rate)
        let mean = speeds.reduce(0, +) / Float(speeds.count)
        let worst = speeds.map { abs($0 - mean) }.max() ?? 0
        #expect(abs(mean - 1) < 0.05)
        // No stalls or jumps: every displayed step moves at the stream's speed within 35 %.
        #expect(worst < 0.35, "worst deviation \(worst) m/s")
        #expect(s.delay >= s.settings.minimumDelay && s.delay <= s.settings.maximumDelay)
    }

    @Test func delayAdaptsToJitter() {
        let steady = run(rate: 30, jitter: 0).s
        let jittery = run(rate: 30, jitter: 0.02).s
        #expect(steady.arrivalJitter < 0.002)
        #expect(jittery.arrivalJitter > steady.arrivalJitter)
        #expect(jittery.delay > steady.delay)
        #expect(StageTest.close(Float(steady.arrivalInterval), 1.0 / 30, 2e-3))
        #expect(StageTest.close(Float(steady.simulationRate), 1, 0.02))
    }

    @Test func steadyStatePathDoesNotAllocate() {
        var s = StageInterpolator()
        var pose = StagePose(bodyCount: 15)
        let source = StageSyntheticSource()
        var frames = (0..<64).map { source.frame(time: Double($0) / 30, step: UInt64($0)) }
        for (i, f) in frames.prefix(32).enumerated() { s.push(f, arrival: Double(i) / 30) }
        frames.removeFirst(32)
        let allocations = AllocationCounter.count {
            for (i, f) in frames.enumerated() {
                s.push(f, arrival: Double(i + 32) / 30)
                s.advance(dt: 1.0 / 60, paused: false)
                s.sample(into: &pose)
                s.advance(dt: 1.0 / 60, paused: false)
                s.sample(into: &pose)
            }
        }
        // Unoptimised builds run generic SIMD arithmetic unspecialised, which allocates; the guarantee is for
        // optimised builds (`swift test -c release -Xswiftc -enable-testing`).
        #if !DEBUG
        if let allocations { #expect(allocations == 0) }
        #else
        _ = allocations
        #endif
    }
}

/// A deterministic generator for tests.
private struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
