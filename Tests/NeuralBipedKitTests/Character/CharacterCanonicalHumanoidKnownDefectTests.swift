import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// Known defects of the reference build (`canonicalHumanoid()`), each stated as a measured fact. The reference is
/// kept exactly as the Python model builds it, so these tests pin the defects; `humanoid(_:)` is the corrected model.
@Suite struct CharacterCanonicalHumanoidKnownDefectTests {
    let character: CharacterDescription
    let sim: CharacterSimulation
    let file: [String: Any]

    init() throws {
        character = try CharacterDescription.canonicalHumanoid()
        sim = try CharacterSimulation(character, options: .reference)
        let url = try #require(NeuralBipedKitResources.canonicalBipedURL)
        file = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    }

    private var controls: [[String: Any]] { file["full_policy_control_map"] as? [[String: Any]] ?? [] }

    /// Declared 78 kg; the model weighs 121.9 kg. Each segment's mass is reused by every capsule whose child joint
    /// maps to it (the thigh's 4.836 kg twice per leg, for example), so the capsules alone weigh 107.1 kg, and the
    /// contact shapes add the pelvis's 11 kg again, 1.70 kg of foot boxes and the palms.
    @Test func knownDefectMassIsDoubleCounted() throws {
        let declared = try #require(file["mass_kg"] as? Double)
        #expect(declared == 78)
        let segments = try #require(file["segments"] as? [[String: Any]])
        #expect(abs(segments.compactMap { $0["mass_kg"] as? Double }.reduce(0, +) - 78) < 1e-9)

        let m = sim.model.pointer.pointee
        let total = (0..<sim.model.bodyCount).reduce(0.0) { $0 + m.body_mass[$1] }
        #expect(abs(total - 121.9042) < 1e-3)

        func sum(_ filter: (CharacterDescription.Geom) -> Bool) -> Double {
            character.geoms.filter(filter).reduce(0) { $0 + $1.mass }
        }
        let capsules = sum { if case .capsule = $0.shape { true } else { false } }
        let contacts = sum { $0.collisionType != 0 }
        let feet = sum { ["heel", "midfoot", "forefoot"].contains(where: $0.name.contains) }
        #expect(abs(capsules - 107.111) < 1e-3)
        #expect(capsules > declared)
        #expect(abs(contacts - 13.233) < 1e-3)
        #expect(abs(feet - 1.697) < 1e-3)
        let thigh = character.geoms.filter { $0.name.hasPrefix("pelvis_to_left_upper_leg") || $0.name.hasPrefix("left_upper_leg_to_left_upper_leg_twist") }
        #expect(thigh.count == 2 && thigh.allSatisfy { $0.mass == 4.836 })
    }

    /// The y-up to z-up conversion swaps y and z, a reflection: the character faces -y with its left side at -x, a
    /// left-handed body frame (a mirror image of a person).
    @Test func knownDefectAxisConversionIsAReflection() throws {
        try sim.pose()
        let forward = try sim.position("left_toe") - sim.position("left_foot")
        let left = try sim.position("left_foot") - sim.position("right_foot")
        #expect(forward.y < -0.2 && abs(forward.x) < 1e-9)
        #expect(left.x < -0.15 && abs(left.y) < 1e-9)
        let f = CharacterGeometry.normalized(SIMD3(forward.x, forward.y, 0)), l = CharacterGeometry.normalized(left)
        #expect(abs((CharacterGeometry.cross(f, l) * SIMD3(0, 0, 1)).sum() + 1) < 1e-9)
    }

    /// The knee's world axis at the default pose is along the forward axis (±y), so flexing the left knee by 0.5 rad
    /// swings the foot 0.197 m sideways (toward -x) and 0 m forward or back.
    @Test func knownDefectKneeBendsSideways() throws {
        let knee = try #require(character.joint(named: "l_lower_leg_flexion"))
        #expect(knee.axis == SIMD3(0, 1, 0))
        try sim.pose()
        let before = try sim.position("left_foot")
        try sim.pose(["l_lower_leg_flexion": 0.5])
        let moved = try sim.position("left_foot") - before
        #expect(abs(moved.x + 0.1969) < 1e-3)
        #expect(abs(moved.y) < 1e-9)
        #expect(abs(moved.z - 0.0477) < 1e-3)
    }

    /// The heel box sits 0.095 m toward the toes from the ankle and the forefoot box 0.075 m behind it.
    @Test func knownDefectHeelAndForefootAreSwapped() throws {
        try sim.pose()
        let ankle = try sim.position("left_foot")
        let toe = try sim.position("left_toe") - ankle
        let forward = CharacterGeometry.normalized(SIMD3(toe.x, toe.y, 0))
        func ahead(_ geom: String) throws -> Double {
            let id = try sim.model.requireID(of: .geom, named: geom)
            let p = sim.data.pointer.pointee.geom_xpos!
            return (SIMD3(p[3 * id], p[3 * id + 1], p[3 * id + 2]) - ankle).x * forward.x
                + (SIMD3(p[3 * id], p[3 * id + 1], p[3 * id + 2]) - ankle).y * forward.y
        }
        #expect(abs(try ahead("left_heel_contact") - 0.095) < 1e-6)
        #expect(abs(try ahead("left_forefoot_contact") + 0.075) < 1e-6)
    }

    /// The free joint is on a 1 g root body and the pelvis hinges act between it and the pelvis. With gravity off, a
    /// 10 N·m torque on `pelvis_flexion` spins the root at about 398 rad/s² and the hinge at +398 rad/s², so the
    /// pelvis itself (and the 122 kg it carries) turns at 0.04 rad/s², a hundredth of a percent: the hinge moves the
    /// 1 g root, not the body.
    @Test func knownDefectPelvisHingesActOnAMasslessRoot() throws {
        let root = try #require(character.bodies.first { $0.parent == nil })
        #expect(root.name == "root" && root.inertial?.mass == 0.001)
        #expect(character.joints.filter { $0.body == "pelvis" }.map(\.name) == ["pelvis_flexion", "pelvis_abduction"])

        let free = try CharacterSimulation(character, options: SimulationOptions(gravity: .zero, ground: nil))
        try free.pose()
        let m = free.model.pointer.pointee
        let dof = Int(m.jnt_dofadr[try free.model.requireID(of: .joint, named: "pelvis_flexion")])
        free.data.pointer.pointee.qfrc_applied[dof] = 10
        free.data.forward()
        let qacc = free.data.pointer.pointee.qacc!
        let rootAboutY = qacc[4], hinge = qacc[dof]
        #expect(abs(hinge - 398.4) < 1)
        #expect(abs(rootAboutY + 398.4) < 1)
        #expect(abs(rootAboutY + hinge) < 0.1)
    }

    /// The reference raises every gain to a per-joint floor (63 of 97 actuators are raised). The 33 actuators the
    /// file gives kp = 8 are lifted almost sevenfold: the jaw and the 30 finger and thumb hinges to 55, the toes to 70.
    @Test func knownDefectGainFloorLiftsFingerAndJawGains() throws {
        let fileGains = Dictionary(controls.compactMap { c -> (String, Double)? in
            guard let joint = c["mujoco_joint"] as? String, let kp = c["kp"] as? Double else { return nil }
            return (joint, kp)
        }, uniquingKeysWith: { first, _ in first })
        let lifted = character.actuators.filter { $0.kp > (fileGains[$0.joint] ?? .infinity) + 1e-9 }
        let fromEight = Dictionary(grouping: lifted.filter { fileGains[$0.joint] == 8 }, by: \.kp)
            .mapValues { $0.map(\.joint) }
        #expect(fromEight.values.reduce(0) { $0 + $1.count } == 33)
        #expect(fromEight[55]?.count == 31 && fromEight[55]?.contains("jaw_flexion") == true)
        #expect(fromEight[70] == ["l_toe_flexion", "r_toe_flexion"])
        #expect(lifted.count == 63)
    }

    /// Left and right hands are not mirror images: mirrored across the sagittal plane, the right index finger's
    /// bones sit 2 cm further out than the left's and the right little finger's 2 cm further in.
    @Test func knownDefectHandBonesAreAsymmetric() throws {
        try sim.pose()
        var worst = 0.0
        for pair in character.roles.mirror.bodyPairs {
            let l = try sim.position(pair.left), r = try sim.position(pair.right)
            let mirrored = SIMD3(-l.x, l.y, l.z)
            worst = max(worst, ((mirrored - r) * (mirrored - r)).sum().squareRoot())
        }
        #expect(abs(worst - 0.02) < 1e-6)
        let l = try sim.position("left_index_proximal"), r = try sim.position("right_index_proximal")
        #expect(abs((r.x + l.x) - 0.02) < 1e-6)
        let ll = try sim.position("left_little_proximal"), rl = try sim.position("right_little_proximal")
        #expect(abs((rl.x + ll.x) + 0.02) < 1e-6)
    }

    /// Writing limits as degrees with three decimals loses precision, but negligibly: the largest difference
    /// between a file limit and the model's is 5.2e-7 rad (3e-5 degrees).
    @Test func knownDefectLimitRoundingIsNegligible() throws {
        var worst = 0.0
        for control in controls {
            guard let name = control["mujoco_joint"] as? String, let limits = control["limit_rad"] as? [Double],
                  let joint = character.joint(named: name), let range = joint.range else { continue }
            worst = max(worst, abs(range.lower - limits[0]), abs(range.upper - limits[limits.count - 1]))
        }
        #expect(worst > 1e-7 && worst < 6e-7)
    }
}
