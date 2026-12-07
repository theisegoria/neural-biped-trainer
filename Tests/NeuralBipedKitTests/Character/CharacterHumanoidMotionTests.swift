import Foundation
import Testing
@testable import NeuralBipedKit

/// Every hinge moves the way its name says for a positive angle, on both sides, measured with MuJoCo forward
/// kinematics from the default pose (+x forward, +y left, +z up).
@Suite struct CharacterHumanoidMotionTests {
    /// A positive `angle` on `joint` moves `point` (in `body`'s frame) along `direction`. Names, points and
    /// directions are written for the left side; the right side uses the `right_` names with y negated.
    struct Motion: CustomTestStringConvertible, Sendable {
        var joint: String
        var angle: Double
        var body: String
        var point: SIMD3<Double> = .zero
        var direction: SIMD3<Double>
        var base: [String: Double] = [:]
        var sided = true

        var testDescription: String { joint }
    }

    static let x = SIMD3<Double>(1, 0, 0), y = SIMD3<Double>(0, 1, 0), z = SIMD3<Double>(0, 0, 1)

    static let limbMotions: [Motion] = [
        Motion(joint: "hip_flexion", angle: 0.3, body: "shank", direction: x),
        Motion(joint: "hip_abduction", angle: 0.3, body: "shank", direction: y),
        Motion(joint: "hip_internal_rotation", angle: 0.3, body: "toes", direction: -y),
        Motion(joint: "knee_flexion", angle: 0.4, body: "foot", direction: SIMD3(-1, 0, 0.2)),
        Motion(joint: "ankle_dorsiflexion", angle: 0.2, body: "toes", direction: z),
        Motion(joint: "ankle_inversion", angle: 0.2, body: "foot", point: SIMD3(0, 0, -0.07), direction: -y),
        Motion(joint: "toe_flexion", angle: 0.3, body: "toes", point: SIMD3(0.06, 0, 0), direction: -z),
        Motion(joint: "shoulder_flexion", angle: 0.5, body: "hand", direction: SIMD3(1, 0, 0.25)),
        Motion(joint: "shoulder_abduction", angle: 0.5, body: "hand", direction: SIMD3(0, 1, 0.25)),
        Motion(joint: "shoulder_internal_rotation", angle: 0.4, body: "hand", direction: -y,
               base: ["elbow_flexion": .pi / 2]),
        Motion(joint: "elbow_flexion", angle: 0.5, body: "hand", direction: SIMD3(1, 0, 0.25)),
        Motion(joint: "forearm_pronation", angle: 0.4, body: "hand", point: SIMD3(0, -0.05, -0.05), direction: -x),
        Motion(joint: "wrist_flexion", angle: 0.3, body: "hand", point: SIMD3(0, 0, -0.18), direction: -y),
        Motion(joint: "wrist_radial_deviation", angle: 0.3, body: "hand", point: SIMD3(0, 0, -0.18), direction: x),
    ]

    static let fingerMotions: [Motion] = [
        Motion(joint: "index_mcp_flexion", angle: 0.5, body: "index_distal", direction: -y),
        Motion(joint: "index_pip_flexion", angle: 0.5, body: "index_distal", point: SIMD3(0, 0, -0.02), direction: -y),
        Motion(joint: "middle_dip_flexion", angle: 0.5, body: "middle_distal", point: SIMD3(0, 0, -0.02), direction: -y),
        Motion(joint: "index_mcp_abduction", angle: 0.3, body: "index_distal", direction: x),
        Motion(joint: "little_mcp_abduction", angle: 0.3, body: "little_distal", direction: -x),
        Motion(joint: "thumb_cmc_flexion", angle: 0.4, body: "thumb_distal", direction: -x),
        Motion(joint: "thumb_cmc_abduction", angle: 0.4, body: "thumb_distal", direction: -y),
    ]

    static let headTop = SIMD3<Double>(0, 0, 0.2), face = SIMD3<Double>(0.1, 0, 0.1)
    static let lumbarThoracicMotions: [Motion] = ["lumbar", "thoracic"].flatMap { spine in [
        Motion(joint: "\(spine)_flexion", angle: 0.2, body: "head", direction: x, sided: false),
        Motion(joint: "\(spine)_lateral_bend", angle: 0.2, body: "head", direction: y, sided: false),
        Motion(joint: "\(spine)_rotation", angle: 0.2, body: "head", point: face, direction: y, sided: false),
    ] } + [
        Motion(joint: "neck_flexion", angle: 0.3, body: "head", point: headTop, direction: x, sided: false),
        Motion(joint: "neck_lateral_bend", angle: 0.3, body: "head", point: headTop, direction: y, sided: false),
        Motion(joint: "neck_rotation", angle: 0.3, body: "head", point: face, direction: y, sided: false),
    ]

    static let singleSpineMotions: [Motion] = [
        Motion(joint: "spine_flexion", angle: 0.2, body: "head", direction: x, sided: false),
        Motion(joint: "spine_lateral_bend", angle: 0.2, body: "head", direction: y, sided: false),
        Motion(joint: "spine_rotation", angle: 0.2, body: "head", point: face, direction: y, sided: false),
    ]

    /// Checks one motion on each side: the point moves at least 5 mm, and within about 25° of `direction`.
    private func check(_ motion: Motion, on character: CharacterDescription) throws {
        let sim = try CharacterSimulation(character)
        let sides: [(String, Double)] = motion.sided ? [("left_", 1), ("right_", -1)] : [("", 1)]
        for (prefix, sign) in sides {
            let flip = SIMD3(1, sign, 1)
            let base = Dictionary(uniqueKeysWithValues: motion.base.map { (prefix + $0.key, $0.value) })
            try sim.pose(base)
            let body = (motion.sided ? prefix : "") + motion.body
            let before = try sim.point(motion.point * flip, on: body)
            var moved = base
            moved[prefix + motion.joint, default: 0] += motion.angle
            try sim.pose(moved)
            let displacement = try sim.point(motion.point * flip, on: body) - before
            let length = (displacement * displacement).sum().squareRoot()
            let expected = CharacterGeometry.normalized(motion.direction * flip)
            let alignment = (displacement * expected).sum() / max(length, 1e-12)
            #expect(length > 0.005, "\(prefix)\(motion.joint) moved \(body) only \(length) m")
            #expect(alignment > 0.9, "\(prefix)\(motion.joint) moved \(body) by \(displacement), expected along \(expected)")
        }
    }

    @Test(arguments: limbMotions + lumbarThoracicMotions)
    func standardHumanoidMovesAsNamed(motion: Motion) throws {
        try check(motion, on: try CharacterDescription.humanoid())
    }

    @Test(arguments: fingerMotions)
    func fingersMoveAsNamed(motion: Motion) throws {
        try check(motion, on: try CharacterDescription.humanoid(.fingered))
    }

    @Test(arguments: singleSpineMotions)
    func singleSpineMovesAsNamed(motion: Motion) throws {
        try check(motion, on: try CharacterDescription.humanoid(.minimal))
    }

    /// Knee flexion moves the foot backward and up; elbow flexion brings the hand toward the shoulder.
    @Test func kneeAndElbowFoldTheLimb() throws {
        let sim = try CharacterSimulation(try CharacterDescription.humanoid())
        for side in ["left_", "right_"] {
            try sim.pose()
            let foot = try sim.position(side + "foot"), hip = try sim.position(side + "thigh")
            let hand = try sim.position(side + "hand"), shoulder = try sim.position(side + "upper_arm")
            try sim.pose([side + "knee_flexion": 0.6, side + "elbow_flexion": 0.6])
            let foot2 = try sim.position(side + "foot"), hand2 = try sim.position(side + "hand")
            #expect(foot2.x < foot.x - 0.1 && foot2.z > foot.z + 0.05)
            #expect(abs(foot2.y - foot.y) < 1e-9)
            func distance(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double { ((a - b) * (a - b)).sum().squareRoot() }
            #expect(distance(foot2, hip) < distance(foot, hip))
            #expect(distance(hand2, shoulder) < distance(hand, shoulder) - 0.02)
            #expect(hand2.x > hand.x + 0.1)
        }
    }
}
