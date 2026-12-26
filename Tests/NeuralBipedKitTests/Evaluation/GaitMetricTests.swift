import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct GaitMetricTests {
    /// Every metric of the hand-built walk against its known value.
    @Test func everyMetricOnAHandBuiltWalk() throws {
        var gait = SyntheticGait()
        gait.slipSpeed = 0.01
        let m = gait.analyze(episodes: 2)
        func value(_ metric: GaitMetric) throws -> Double { try #require(m[metric], "\(metric) not measured") }
        func near(_ metric: GaitMetric, _ expected: Double, _ tolerance: Double = 1e-9) throws {
            let measured = try value(metric)
            #expect(abs(measured - expected) <= tolerance, "\(metric): \(measured), expected \(expected)")
        }
        try near(.strides, 32) // 8 per foot per episode, analysed from the second stride
        try near(.flightFraction, 0)
        try near(.froude, gait.speed * gait.speed)
        try near(.costOfTransport, gait.costOfTransport)
        try near(.strideFrequency, 1 / gait.strideTime)
        try near(.strideLength, gait.speed * gait.strideTime)
        try near(.dutyFactor, 0.6)
        try near(.doubleSupportFraction, 0.2)
        try near(.stepLengthAsymmetry, 0)
        try near(.stepTimeAsymmetry, 0)
        try near(.stepWidth, gait.stepWidth)
        // The middle third of a 24-frame swing spans s = 1/3 to 2/3 of the sole's sine arc.
        try near(.swingClearance, gait.clearance * sin(Double.pi / 3))
        // 36 stance frames at the slip speed.
        try near(.stanceSlip, gait.slipSpeed * 36 / Double(gait.framesPerStride) * gait.strideTime)
        // The sole's downward speed one frame before touchdown (s = 23/24), per sqrt(g L).
        let swingTime = 0.4 * gait.strideTime
        try near(.touchdownSpeed, -gait.clearance * .pi * cos(.pi * 23 / 24) / swingTime)
        try near(.comExcursion, 2 * gait.comAmplitude)
        // Vertical head acceleration amplitude A (2ω)², RMS amplitude / √2; finite differences shave a little.
        let omega = 2 * Double.pi / gait.strideTime
        try near(.headAcceleration, gait.comAmplitude * 4 * omega * omega / 2.squareRoot(), 0.005)
        try near(.trunkPitchRange, 2 * gait.trunkPitch, 1e-6)
        try near(.trunkRollRange, 2 * gait.trunkRoll, 1e-6)
        try near(.armSwing, 2 * gait.shoulderAmplitude, 1e-6)
        try near(.armLegCoordination, 1, 1e-9)
        // Second channel at 15 cycles per stride with amplitude a: high fraction a² / (1 + a²).
        let a = gait.jitterAmplitude
        try near(.actionJitter, a * a / (1 + a * a), 1e-6)
        try near(.torqueJitter, a * a / (1 + a * a), 1e-6)
        try near(.strideTimeVariability, 0, 1e-9)
    }

    @Test func gaitSpeedAndTransportCostFollowTravelAcrossTurnsWithinEachEpisode() throws {
        // Natural time is 0.5 s, so the first two quarter-second intervals
        // are warmup. Neither their jumps nor their work count.
        let scales = GaitScales(legLength: 1, mass: 2, gravity: 4)
        let analyzer = GaitAnalyzer(scales: scales, options: GaitAnalysisOptions(warmup: 1))
        func trace(_ path: [SIMD2<Double>], watts: Double) -> GaitTrace {
            let points = [SIMD2<Double>(-20, 0), SIMD2<Double>(-10, 0)] + path
            let foot = GaitFootSample(normalForce: 4, position: .zero, soleHeight: 0)
            let frames = points.enumerated().map { i, point in
                GaitFrame(time: Double(i) * 0.25, feet: [foot, foot],
                          centerOfMass: SIMD3(point.x, point.y, i.isMultiple(of: 2) ? 1 : 1.05),
                          positivePower: i <= 2 ? 100 : watts)
            }
            return GaitTrace(timestep: 0.25, frames: frames)
        }

        // Two 0.5 m diagonals in 0.5 s, 2 J of work, 8 N of weight.
        let backtrack = trace([.zero, SIMD2(0.3, 0.4), .zero], watts: 4)
        let single = analyzer.analyze([backtrack])
        let froude = try #require(single[.froude])
        let cost = try #require(single[.costOfTransport])
        #expect(abs(froude - 1) < 1e-12)
        #expect(abs(cost - 0.25) < 1e-12)

        // The second episode starts 100 m away and adds 1 m in 1 s.
        // Pool distance and time before squaring the mean speed.
        let straight = trace((0...4).map { SIMD2(100, Double($0) * 0.25) }, watts: 2)
        let pooled = analyzer.analyze([backtrack, straight])
        let pooledFroude = try #require(pooled[.froude])
        let pooledCost = try #require(pooled[.costOfTransport])
        #expect(abs(pooledFroude - 4.0 / 9.0) < 1e-12)
        #expect(abs(pooledCost - 0.25) < 1e-12)
    }

    @Test func swingWindowIncludesOnlySamplesBetweenOneAndTwoThirds() throws {
        let off = 17
        #expect(GaitEventDetector.middleThird(from: off, to: off + 2) == nil)
        for length in 3...120 {
            let middle = try #require(GaitEventDetector.middleThird(from: off, to: off + length))
            let expected = (0..<length).filter { 3 * $0 >= length && 3 * $0 <= 2 * length }
            #expect(middle.map { $0 - off } == expected)
        }
    }

    @Test func swingAndTouchdownUseOnlyTheAnalysedSamples() throws {
        let dt = 1.0 / 60
        let scales = GaitScales(legLength: 1, mass: 1, gravity: 9.81)
        let options = GaitAnalysisOptions(warmup: 6 * dt / scales.time)
        let analyzer = GaitAnalyzer(scales: scales, options: options)
        var trace = GaitTrace(timestep: dt)
        // The left foot swings from 8 to 13. Only frames 10 and 11 are in
        // the middle third. Its ankle rises above a sloping support line.
        let heights = [0.0, 0.01, 0.08, 0.06, 0.02]
        for i in 0..<15 {
            let airborne = (8..<13).contains(i)
            let lift = airborne ? heights[i - 8] : 0
            let left = GaitFootSample(normalForce: airborne ? 0 : scales.weight,
                                      position: SIMD3(0, 0, 0.01 * Double(i) + lift),
                                      velocity: SIMD3(0, 0, i == 12 ? -2 : 0),
                                      soleHeight: i < 6 ? 1 : 0.05 + lift)
            // Right lands exactly when analysis begins. Its last airborne
            // speed and the elevated stance heights are warmup data.
            let right = GaitFootSample(normalForce: i < 6 ? 0 : scales.weight, position: .zero,
                                       velocity: SIMD3(0, 0, i == 5 ? -42 : 0), soleHeight: 0)
            var frame = GaitFrame(time: Double(i) * dt, feet: [left, right], centerOfMass: .zero)
            frame.pelvis = .zero
            trace.frames.append(frame)
        }
        let metrics = analyzer.analyze([trace])
        let clearance = try #require(metrics[.swingClearance])
        let touchdown = try #require(metrics[.touchdownSpeed])
        #expect(abs(clearance - 0.06) < 1e-12)
        #expect(abs(touchdown - 2 / scales.speed) < 1e-12)
        let firstLanding = GaitTrace(timestep: dt, frames: Array(trace.frames.prefix(8)))
        #expect(analyzer.analyze([firstLanding])[.touchdownSpeed] == nil)

        var comparable = ComparableGait(length: scales.legLength)
        comparable.append(trace, scales: scales)
        let lift = try #require(comparable.metrics["gait.measured.ankleLift"])
        #expect(abs(lift - 0.06) < 1e-12)
    }

    /// The same gait on a character 1.5 times longer (and 3.375 times heavier) measures the same.
    @Test func normalisedMetricsAreScaleFree() {
        let base = SyntheticGait()
        let small = base.analyze(), large = base.scaled(by: 1.5).analyze()
        #expect(Set(small.keys) == Set(GaitMetric.allCases))
        #expect(Set(large.keys) == Set(small.keys))
        for (metric, value) in small {
            let other = large[metric] ?? .nan
            #expect(abs(other - value) <= 1e-9 * max(1, abs(value)), "\(metric): \(value) vs \(other)")
        }
    }

    @Test func legLengthIsTheHipHeightAndScalesWithTheCharacter() throws {
        // The box's legs hang from 0.08 below a torso standing at 0.27: hips at 0.19.
        let small = try StableBox.character().gaitScales()
        let large = try StableBox.character(scale: 1.5).gaitScales()
        #expect(abs(small.legLength - 0.19) < 1e-9)
        #expect(abs(large.legLength / small.legLength - 1.5) < 1e-9)
        #expect(abs(large.mass / small.mass - 3.375) < 1e-9)
        let humanoid = try EvaluationCharacters.resolve("reference-humanoid")
        let scales = try humanoid.gaitScales()
        #expect(scales.legLength > 0.5 * humanoid.nominalHeight && scales.legLength < humanoid.nominalHeight)
    }

    @Test func armsSwingingWithTheSameLegCorrelateNegatively() {
        var gait = SyntheticGait()
        gait.armsWithOppositeLeg = false
        #expect(abs((gait.analyze()[.armLegCoordination] ?? 0) + 1) < 1e-9)
        gait.hasArms = false
        let m = gait.analyze()
        #expect(m[.armLegCoordination] == nil && m[.armSwing] == nil)
    }

    @Test func spectrumSplitsPowerAtTheCutoff() {
        let n = 600, dt = 1.0 / 60
        let spectrum = GaitSpectrum(count: n, timestep: dt)
        let slow = (0..<n).map { sin(2 * Double.pi * 1 * Double($0) * dt) }
        let mixed = (0..<n).map { slow[$0] + 0.5 * sin(2 * Double.pi * 15 * Double($0) * dt) }
        #expect(spectrum.power(slow, cutoff: 6).highFraction < 1e-12)
        #expect(abs(spectrum.power(mixed, cutoff: 6).highFraction - 0.2) < 1e-9)
        #expect(spectrum.power([Double](repeating: 3, count: n), cutoff: 6).highFraction == 0)
    }

    /// The original per-channel transform. Keep its unnormalised powers as the
    /// reference because pooling across episodes weights by total power.
    private struct DirectSpectrum {
        let cosines, sines, window: [Double]

        init(count: Int) {
            let angles = (0..<count).map { 2 * Double.pi * Double($0) / Double(count) }
            cosines = angles.map { cos($0) }
            sines = angles.map { sin($0) }
            window = cosines.map { 0.5 - 0.5 * $0 }
        }

        func power(_ signal: [Double], timestep: Double, cutoff: Double) -> GaitSpectrum.Power {
            let count = signal.count
            let mean = signal.reduce(0, +) / Double(count)
            let x = signal.indices.map { (signal[$0] - mean) * window[$0] }
            let resolution = 1 / (Double(count) * timestep)
            var result = GaitSpectrum.Power()
            for k in 1...(count / 2) {
                var re = 0.0, im = 0.0, index = 0
                for n in 0..<count {
                    re += x[n] * cosines[index]
                    im -= x[n] * sines[index]
                    index += k
                    if index >= count { index -= count }
                }
                let p = re * re + im * im
                result.total += p
                if Double(k) * resolution > cutoff { result.high += p }
            }
            return result
        }
    }

    private func controlSignal(count: Int, channel: Int) -> [Double] {
        (0..<count).map { i in
            let t = Double(i) / Double(count)
            let angle = 2 * Double.pi * t
            let fundamental = sin(3 * angle + Double(channel) * 0.1)
            let sweep = cos((1.75 + 9 * t) * angle) * 0.35
            return 1.25 + fundamental + sweep + (i.isMultiple(of: 2) ? 0.02 : -0.02)
        }
    }

    @Test("Jitter power matches the direct DFT at exact cutoffs, prime lengths and Nyquist")
    func jitterMatchesDirectTransform() {
        let dt = 1.0 / 60
        var pooled = GaitSpectrum.Power(), reference = GaitSpectrum.Power()
        for n in [8, 16, 31, 64, 97, 240, 419, 512, 600] {
            let fast = GaitSpectrum(count: n, timestep: dt)
            let direct = DirectSpectrum(count: n)
            let signal = controlSignal(count: n, channel: n)
            let bin = 3 * (1 / (Double(n) * dt))
            for cutoff in [bin.nextDown, bin, bin.nextUp, 30.0] {
                let actual = fast.power(signal, cutoff: cutoff)
                let expected = direct.power(signal, timestep: dt, cutoff: cutoff)
                #expect(abs(actual.total - expected.total) < 1e-11 * max(1, expected.total))
                #expect(abs(actual.high - expected.high) < 1e-11 * max(1, expected.high))
                pooled.add(actual)
                reference.add(expected)
            }
        }
        #expect(abs(pooled.highFraction - reference.highFraction) < 1e-12)
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_GAIT_TIMING"] == "1"))
    func jitterTransformTiming() {
        let dt = 1.0 / 60
        for n in [419, 512, 600] {
            let channels = (0..<64).map { controlSignal(count: n, channel: $0) }
            // Include plan creation once per batch, as in GaitAnalyzer.
            func batch(fast: Bool) -> (ms: Double, power: GaitSpectrum.Power) {
                var sum = GaitSpectrum.Power()
                let start = ContinuousClock.now
                if fast {
                    let spectrum = GaitSpectrum(count: n, timestep: dt)
                    for signal in channels { sum.add(spectrum.power(signal, cutoff: 6)) }
                } else {
                    let spectrum = DirectSpectrum(count: n)
                    for signal in channels { sum.add(spectrum.power(signal, timestep: dt, cutoff: 6)) }
                }
                let duration = (ContinuousClock.now - start).components
                return (Double(duration.seconds) * 1e3 + Double(duration.attoseconds) * 1e-15, sum)
            }
            var baseline = [Double](), accelerated = [Double]()
            for iteration in 0...7 {
                let first = batch(fast: iteration.isMultiple(of: 2))
                let second = batch(fast: !iteration.isMultiple(of: 2))
                let (fast, direct) = iteration.isMultiple(of: 2) ? (first, second) : (second, first)
                #expect(abs(fast.power.highFraction - direct.power.highFraction) < 1e-12)
                if iteration > 0 { accelerated.append(fast.ms); baseline.append(direct.ms) }
            }
            let old = baseline.sorted()[3], new = accelerated.sorted()[3]
            print("Gait jitter, \(n) frames × 64 channels, median of seven: direct \(old) ms, Accelerate \(new) ms, \(old / new)×")
        }
    }

    @Test func helpersHandleDegenerateInput() {
        #expect(GaitAnalyzer.median([3, 1, 2]) == 2 && GaitAnalyzer.median([4, 1, 2, 3]) == 2.5)
        #expect(GaitAnalyzer.median([]) == nil)
        #expect(GaitAnalyzer.asymmetry([[1, 1], []]) == nil)
        #expect(GaitAnalyzer.correlation([1, 1, 1], [1, 2, 3]) == nil)
        let analyzer = GaitAnalyzer(scales: GaitScales(legLength: 1, mass: 1, gravity: 9.81))
        #expect(analyzer.analyze([]) == [.strides: 0])
        #expect(analyzer.analyze([GaitTrace(timestep: 0.01)]) == [.strides: 0])
    }
}
