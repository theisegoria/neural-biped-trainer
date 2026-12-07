import Foundation
import NeuralBipedKit
import SwiftUI
import simd

/// A fake 15-body humanoid walking along MuJoCo +x, for previews, tests and offscreen renders. Frames are produced
/// by simple forward kinematics in MuJoCo coordinates (z up, metres), exactly as a run's viewer socket would send
/// them, with ground contacts under the feet, the centre of mass, and a forward command.
struct StageSyntheticSource: Sendable {
    /// Walking speed in m/s and stride frequency in Hz.
    var speed: Float = 1.0
    var strideFrequency: Float = 0.9
    /// Seconds per episode; the walker teleports back to the start when one ends.
    var episodeLength: Double = 12

    static let bodyNames = ["pelvis", "torso", "head",
                            "l_upper_arm", "l_lower_arm", "l_hand", "r_upper_arm", "r_lower_arm", "r_hand",
                            "l_thigh", "l_shin", "l_foot", "r_thigh", "r_shin", "r_foot"]

    var header: FrameHeader {
        typealias S = FrameHeader.Shape
        let shapes: [S] = [
            S(bodyIndex: 0, kind: .box, size: [0.09, 0.13, 0.06]),
            S(bodyIndex: 1, kind: .capsule, size: [0.11, 0.12, 0], position: [0, 0, 0.17]),
            S(bodyIndex: 2, kind: .sphere, size: [0.1, 0, 0], position: [0, 0, 0.1]),
            S(bodyIndex: 3, kind: .capsule, size: [0.045, 0.1, 0], position: [0, 0, -0.13]),
            S(bodyIndex: 4, kind: .capsule, size: [0.038, 0.1, 0], position: [0, 0, -0.12]),
            S(bodyIndex: 5, kind: .box, size: [0.035, 0.02, 0.05], position: [0, 0, -0.05]),
            S(bodyIndex: 6, kind: .capsule, size: [0.045, 0.1, 0], position: [0, 0, -0.13]),
            S(bodyIndex: 7, kind: .capsule, size: [0.038, 0.1, 0], position: [0, 0, -0.12]),
            S(bodyIndex: 8, kind: .box, size: [0.035, 0.02, 0.05], position: [0, 0, -0.05]),
            S(bodyIndex: 9, kind: .capsule, size: [0.065, 0.16, 0], position: [0, 0, -0.2]),
            S(bodyIndex: 10, kind: .capsule, size: [0.05, 0.16, 0], position: [0, 0, -0.2]),
            S(bodyIndex: 11, kind: .box, size: [0.1, 0.045, 0.03], position: [0.05, 0, -0.03]),
            S(bodyIndex: 12, kind: .capsule, size: [0.065, 0.16, 0], position: [0, 0, -0.2]),
            S(bodyIndex: 13, kind: .capsule, size: [0.05, 0.16, 0], position: [0, 0, -0.2]),
            S(bodyIndex: 14, kind: .box, size: [0.1, 0.045, 0.03], position: [0.05, 0, -0.03]),
        ]
        return FrameHeader(bodyNames: Self.bodyNames, rewardTermNames: ["alive"], commandCount: 3, shapes: shapes)
    }

    /// The frame at simulation time `time` (episode time wraps at `episodeLength`), as step `step`.
    func frame(time: Double, step: UInt64) -> FramePacket {
        let t = Float(time.truncatingRemainder(dividingBy: episodeLength))
        let phase = 2 * Float.pi * strideFrequency * t
        var positions = [SIMD3<Float>](repeating: .zero, count: 15)
        var pitches = [Float](repeating: 0, count: 15)

        let pelvis = SIMD3<Float>(speed * t, 0, 0)
        positions[0] = pelvis
        positions[1] = pelvis + [0, 0, 0.08]
        positions[2] = pelvis + [0, 0, 0.5]
        pitches[1] = 0.04

        func rotated(_ v: SIMD3<Float>, _ pitch: Float) -> SIMD3<Float> {
            SIMD3(v.x * cos(pitch) + v.z * sin(pitch), v.y, -v.x * sin(pitch) + v.z * cos(pitch))
        }
        for (side, base) in [(Float(1), 3), (-1, 6)] {         // left (+y), right (-y)
            let swing = 0.35 * sin(phase + (side > 0 ? 0 : .pi))   // opposite to the same-side leg
            let shoulder = pelvis + [0, 0.2 * side, 0.42]
            positions[base] = shoulder
            pitches[base] = swing
            let elbow = shoulder + rotated([0, 0, -0.26], swing)
            positions[base + 1] = elbow
            pitches[base + 1] = swing - 0.35
            positions[base + 2] = elbow + rotated([0, 0, -0.24], swing - 0.35)
            pitches[base + 2] = swing - 0.35
        }
        for (side, base) in [(Float(1), 9), (-1, 12)] {
            let p = phase + (side > 0 ? .pi : 0)
            let hip = -0.42 * sin(p)
            let knee = 0.75 * max(0, sin(p - 0.6))
            let hipPoint = pelvis + [0, 0.09 * side, -0.05]
            positions[base] = hipPoint
            pitches[base] = hip
            let kneePoint = hipPoint + rotated([0, 0, -0.4], hip)
            positions[base + 1] = kneePoint
            pitches[base + 1] = hip + knee
            positions[base + 2] = kneePoint + rotated([0, 0, -0.4], hip + knee)
            pitches[base + 2] = 0.25 * sin(p)
        }
        // Stand the lower foot on the ground.
        let sole = min(positions[11].z, positions[14].z) - 0.06
        for i in positions.indices { positions[i].z -= sole }

        var frame = FramePacket(step: step, time: time)
        frame.bodyPositions = positions.flatMap { [$0.x, $0.y, $0.z] }
        frame.bodyOrientations = pitches.flatMap { [cos($0 / 2), 0, sin($0 / 2), 0] }
        frame.centerOfMass = positions[0] + [0, 0, 0.12]
        var contacts: [Float] = []
        for foot in [11, 14] where positions[foot].z < 0.075 {
            let load = 1 - (positions[foot].z - 0.06) / 0.015
            contacts += [positions[foot].x + 0.05, positions[foot].y, 0, 300 + 450 * min(max(load, 0), 1)]
        }
        frame.contacts = contacts
        frame.command = [speed, 0, 0]
        frame.rewardTerms = [1]
        return frame
    }
}

#Preview("Stage — walking") {
    StagePreviewHost()
        .frame(width: 900, height: 560)
}

#Preview("Stage — empty") {
    StageView(stage: StageModel())
        .frame(width: 600, height: 380)
}

/// Feeds the synthetic walker to a stage at 30 Hz.
private struct StagePreviewHost: View {
    @State private var stage = StageModel()

    var body: some View {
        StageView(stage: stage)
            .task {
                let source = StageSyntheticSource()
                stage.header = source.header
                stage.showsCenterOfMass = true
                var step: UInt64 = 0
                while !Task.isCancelled {
                    stage.frame = source.frame(time: Double(step) / 30, step: step)
                    step += 1
                    try? await Task.sleep(for: .milliseconds(33))
                }
            }
    }
}
