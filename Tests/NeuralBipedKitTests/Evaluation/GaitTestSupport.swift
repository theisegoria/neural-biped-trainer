import Foundation
@testable import NeuralBipedKit

/// A hand-built biped gait with known answers. Every input is dimensionless (lengths in leg lengths, times in
/// `sqrt(L/g)`, speeds in `sqrt(g L)`), so the same parameters on a larger character give the same gait, scaled.
/// Timing is in whole frames, so event times land exactly on samples.
struct SyntheticGait {
    var legLength = 0.9
    var mass = 70.0
    var gravity = 9.81
    var framesPerStride = 60
    /// Stride time in natural times; 3.3015 is 1 s for a 0.9 m leg.
    var strideTime = 3.3015
    var strides = 10
    var dutyFactor = 0.6
    /// Where the right foot's heel strike falls in the left foot's stride (0.5 is symmetric).
    var rightOffset = 0.5
    var speed = 0.4
    var stepWidth = 0.13
    /// Peak swing height of the sole.
    var clearance = 0.03
    /// Amplitude of the centre of mass's vertical motion (twice per stride).
    var comAmplitude = 0.02
    /// Horizontal speed of the planted foot's contact geoms.
    var slipSpeed = 0.0
    var costOfTransport = 0.1
    /// Amplitudes, degrees.
    var trunkPitch = 2.0
    var trunkRoll = 3.0
    var shoulderAmplitude = 15.0
    var hipAmplitude = 20.0
    /// True for the human counter-swing (each arm with the opposite leg); false swings it with the same-side leg.
    var armsWithOppositeLeg = true
    var hasArms = true
    /// Amplitude of a second action channel at a quarter of the frame rate per stride (15 cycles per 60-frame stride).
    var jitterAmplitude = 0.1
    /// Adds one- and two-frame contact flicker.
    var flicker = false
    /// Both feet stay down.
    var standing = false

    var scales: GaitScales { GaitScales(legLength: legLength, mass: mass, gravity: gravity) }
    var strideSeconds: Double { strideTime * scales.time }
    var timestep: Double { strideSeconds / Double(framesPerStride) }
    var stanceFrames: Int { Int((dutyFactor * Double(framesPerStride)).rounded()) }
    var offsetFrames: Int { Int((rightOffset * Double(framesPerStride)).rounded()) }

    /// The same gait on a character `factor` times longer (mass grows with its cube).
    func scaled(by factor: Double) -> SyntheticGait {
        var g = self
        g.legLength *= factor
        g.mass *= factor * factor * factor
        return g
    }

    func trace() -> GaitTrace {
        let L = legLength, n = framesPerStride, ns = stanceFrames, dt = timestep, T = strideSeconds
        let v = speed * scales.speed, strideLength = v * T
        let weight = scales.weight
        var frames: [GaitFrame] = []
        func floorDiv(_ a: Int, _ b: Int) -> Int { a >= 0 ? a / b : -((-a + b - 1) / b) }
        for i in 0..<(strides * n) {
            let t = Double(i) * dt
            var feet: [GaitFootSample] = []
            var down = [false, false]
            var states: [(stance: Bool, q: Int, x: Double, z: Double, vx: Double, vz: Double)] = []
            for foot in 0..<2 {
                let offset = foot == 0 ? 0 : offsetFrames
                let q = ((i - offset) % n + n) % n, k = floorDiv(i - offset, n)
                let x0 = foot == 0 ? 0 : rightOffset * strideLength
                if standing || q < ns {
                    states.append((true, q, x0 + Double(k) * strideLength, 0, 0, 0))
                    down[foot] = true
                } else {
                    let s = Double(q - ns) / Double(n - ns), swingSeconds = Double(n - ns) * dt
                    let h = clearance * L
                    states.append((false, q, x0 + Double(k) * strideLength + s * strideLength, h * sin(.pi * s),
                                   strideLength / swingSeconds, h * .pi * cos(.pi * s) / swingSeconds))
                }
            }
            let loaded = max(1, down.filter { $0 }.count)
            for foot in 0..<2 {
                let st = states[foot]
                var force = st.stance ? weight / Double(loaded) : 0
                if flicker, !standing {
                    // One- and two-frame dropouts in stance, and spikes in swing, at fixed phases.
                    if st.stance, st.q == 10 { force = 0 }
                    if st.stance, st.q == 20 || st.q == 21 { force = 0.01 * weight }
                    if !st.stance, st.q == ns + 5 { force = 0.5 * weight }
                    if !st.stance, st.q == ns + 12 || st.q == ns + 13 { force = 0.3 * weight }
                }
                let y = (foot == 0 ? 0.5 : -0.5) * stepWidth * L
                feet.append(GaitFootSample(normalForce: force, position: SIMD3(st.x, y, st.z + 0.05 * L),
                                           velocity: SIMD3(st.vx, 0, st.vz), soleHeight: st.z,
                                           contactSlipSpeed: st.stance ? slipSpeed * scales.speed : 0))
            }
            let omega = 2 * Double.pi / T
            let A = comAmplitude * L
            let com = SIMD3(v * t, 0, 0.9 * L + A * cos(2 * omega * t))
            let head = SIMD3(v, 0, -A * 2 * omega * sin(2 * omega * t))
            let degrees = Double.pi / 180
            let phase = 2 * Double.pi * rightOffset
            let limbs = hasArms ? GaitLimbAngles(
                leftShoulder: shoulderAmplitude * degrees * cos(omega * t - (armsWithOppositeLeg ? phase : 0)),
                rightShoulder: shoulderAmplitude * degrees * cos(omega * t - (armsWithOppositeLeg ? 0 : phase)),
                leftHip: hipAmplitude * degrees * cos(omega * t), rightHip: hipAmplitude * degrees * cos(omega * t - phase)) : nil
            let action = Float(sin(omega * t)), fast = Float(jitterAmplitude * sin(15 * omega * t))
            frames.append(GaitFrame(
                time: t, feet: feet, centerOfMass: com, heading: SIMD2(1, 0), headVelocity: head,
                trunkPitch: trunkPitch * degrees * cos(2 * omega * t), trunkRoll: trunkRoll * degrees * sin(omega * t),
                positivePower: costOfTransport * weight * v, actions: [action, fast],
                torques: [Double(action), Double(fast)], limbs: limbs))
        }
        return GaitTrace(timestep: dt, frames: frames)
    }

    /// The analysis options the tests use: the default ones with the warmup one stride long.
    var options: GaitAnalysisOptions { GaitAnalysisOptions(warmup: strideTime) }

    func analyze(episodes: Int = 1) -> [GaitMetric: Double] {
        GaitAnalyzer(scales: scales, options: options).analyze(Array(repeating: trace(), count: episodes))
    }

    func events() -> GaitEvents {
        options.detector.detect(trace(), scales: scales, startFrame: framesPerStride)
    }
}
