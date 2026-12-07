import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// The humanoid stands on its own with its servos holding the default pose, in the default world (120 Hz,
/// semi-implicit Euler, flat ground), and rides out a push without a controller.
@Suite struct CharacterHumanoidStandingTests {
    static let variants: [HumanoidOptions] = [.standard, .minimal, .fingered, .heavyLongArmed]

    /// Feet flat on the ground under the hips, nothing below z = 0, nothing penetrating.
    @Test(arguments: variants)
    func defaultPoseRestsOnTheGround(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let sim = try CharacterSimulation(character)
        try sim.pose()
        #expect(abs(sim.lowestGeomPoint()) < 1e-9)
        #expect(sim.deepestPenetration < 1e-9)
        #expect(abs(try sim.position("pelvis").z - character.roles.standingRootHeight) < 1e-12)
        for side in ["left_", "right_"] {
            let foot = try sim.position(side + "foot"), hip = try sim.position(side + "thigh")
            #expect(abs(foot.x - hip.x) < 1e-12 && abs(foot.y - hip.y) < 1e-12)
            #expect(try sim.tiltDegrees(side + "foot") < 1e-9)
        }
        // Exactly the declared foot contact geoms are the ones resting on the ground: lowered by 0.1 mm, only they touch.
        #expect(sim.data.contacts.isEmpty)
        sim.data.qpos[2] -= 1e-4
        sim.data.forward()
        let contacts = Set(sim.data.contacts.map { sim.model.name(of: .geom, id: Int($0.geom.1)) ?? "" })
        #expect(contacts == Set(character.roles.feet.flatMap(\.contactGeoms)), "\(contacts)")
    }

    /// Ten simulated seconds with targets at the default pose: the pelvis stays within 5 cm of its start height
    /// and tilts less than 5°. (Measured: under 1 mm and 0.35° for every variant.)
    @Test(arguments: variants)
    func standsForTenSeconds(options: HumanoidOptions) throws {
        let sim = try CharacterSimulation(try CharacterDescription.humanoid(options))
        try sim.pose()
        sim.holdDefaultPose()
        let start = try sim.position("pelvis").z
        var drift = 0.0, tilt = 0.0
        for _ in 0..<1200 {
            sim.data.step()
            drift = max(drift, abs(try sim.position("pelvis").z - start))
            tilt = max(tilt, try sim.tiltDegrees("pelvis"))
        }
        #expect(sim.data.time > 9.99)
        #expect(sim.data.hasFiniteState && !sim.data.hasInstabilityWarning)
        #expect(drift < 0.05)
        #expect(tilt < 5)
        #expect(drift < 0.002 && tilt < 1, "regressed from the measured sub-millimetre, sub-degree stand")
    }

    /// A 50 N forward push for 0.2 s at the chest, after a second of standing. Measured on the standard humanoid:
    /// the centre of mass sways 4.2 cm forward and 2.8 cm back, the pelvis tilts at most 4°, and the sway decays;
    /// the feet do not move.
    @Test(arguments: variants)
    func ridesOutAChestPush(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let sim = try CharacterSimulation(character)
        try sim.pose()
        sim.holdDefaultPose()
        for _ in 0..<120 { sim.data.step() }
        let chest = try sim.bodyID(character.bodies.contains { $0.name == "thorax" } ? "thorax" : "torso")
        let start = try sim.position("pelvis").z
        let feet = try ["left_foot", "right_foot"].map { try sim.position($0) }
        var tilt = 0.0, lowest = start, forward = -Double.infinity, back = Double.infinity
        for step in 0..<(Int(0.2 * 120) + 3 * 120) {
            sim.data.xfrcApplied[6 * chest] = step < 24 ? 50 : 0
            sim.data.step()
            tilt = max(tilt, try sim.tiltDegrees("pelvis"))
            lowest = min(lowest, try sim.position("pelvis").z)
            forward = max(forward, sim.data.subtreeCentersOfMass[0])
            back = min(back, sim.data.subtreeCentersOfMass[0])
        }
        #expect(sim.data.hasFiniteState && !sim.data.hasInstabilityWarning)
        #expect(tilt < 6, "pelvis tilted \(tilt)°")
        #expect(start - lowest < 0.01)
        #expect(forward < 0.06 && back > -0.04, "centre of mass swayed from \(back) to \(forward) m")
        #expect(try sim.tiltDegrees("pelvis") < 2)
        for (index, name) in ["left_foot", "right_foot"].enumerated() {
            let moved = try sim.position(name) - feet[index]
            #expect((moved * moved).sum().squareRoot() < 0.005, "\(name) moved \(moved)")
        }
    }
}
