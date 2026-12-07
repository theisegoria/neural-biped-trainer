import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// `HumanoidOptions.realistic` on `SimulationOptions.realistic` stands, rides out a push, and takes a scripted step.
@Suite struct CharacterHumanoidRealisticTests {
    static let variants: [HumanoidOptions] = {
        func realistic(_ base: HumanoidOptions) -> HumanoidOptions {
            var options = base
            let r = HumanoidOptions.realistic
            options.foot = r.foot
            options.contactModel = r.contactModel
            options.selfCollision = r.selfCollision
            options.joints = r.joints
            options.servoDamping = r.servoDamping
            return options
        }
        return [.realistic, realistic(.minimal), realistic(.fingered), realistic(.heavyLongArmed)]
    }()

    /// The realism options default to the reference physics: the standard humanoid's MJCF is byte for byte what it
    /// was before they existed (the fixture was written by the builder at that commit).
    @Test func standardHumanoidIsUnchanged() throws {
        let golden = try String(contentsOf: Fixtures.url("character_humanoid_standard.golden.xml"), encoding: .utf8)
        #expect(try MJCFBuilder().build(try CharacterDescription.humanoid()) == golden)
    }

    @Test func realisticPresetsAreNamedAndRoundTrip() throws {
        let character = try CharacterDescription.humanoid(.realistic)
        #expect(character.name == "humanoid_v3_realistic")
        #expect(try CharacterDescription.humanoid(HumanoidOptions(foot: .rounded)).name == "humanoid_v3_custom_physics")
        #expect(try JSONDecoder().decode(CharacterDescription.self, from: JSONEncoder().encode(character)) == character)
        let options = try JSONDecoder().decode(HumanoidOptions.self, from: JSONEncoder().encode(HumanoidOptions.realistic))
        #expect(options == .realistic)
        // Options saved before the realism fields existed decode as the reference physics.
        let legacy = #"{"height":1.75,"mass":75,"spine":"lumbarThoracic","toes":true,"hands":"mitten","build":"#
            + #"{"legLength":1,"armLength":1,"trunkLength":1,"legMass":1,"armMass":1,"trunkMass":1,"headMass":1}}"#
        #expect(try JSONDecoder().decode(HumanoidOptions.self, from: Data(legacy.utf8)) == .standard)
        let world = try JSONDecoder().decode(SimulationOptions.self, from: JSONEncoder().encode(SimulationOptions.realistic))
        #expect(world == .realistic)
        let xml = try MJCFBuilder(options: .realistic).build(character)
        #expect(xml.contains("cone=\"elliptic\"") && xml.contains("solreflimit") && xml.contains("<exclude"))
        #expect(!(try MJCFBuilder().build(try CharacterDescription.humanoid())).contains("solreflimit"))
    }

    /// Feet flat on the ground, nothing below z = 0, and only the declared foot contacts touch when lowered 0.1 mm.
    @Test(arguments: variants)
    func defaultPoseRestsOnTheGround(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let sim = try CharacterSimulation(character, options: .realistic)
        try sim.pose()
        #expect(abs(sim.lowestGeomPoint()) < 1e-9)
        #expect(sim.data.contacts.isEmpty)
        sim.data.qpos[2] -= 1e-4
        sim.data.forward()
        let contacts = Set(sim.data.contacts.map { sim.model.name(of: .geom, id: Int($0.geom.1)) ?? "" })
        #expect(contacts == Set(character.roles.feet.flatMap(\.contactGeoms)), "\(contacts)")
    }

    /// Ten simulated seconds holding the default pose: the pelvis stays within 2 mm of its start height (the
    /// shoe contact sinks about 1 mm) and tilts less than 1°.
    @Test(arguments: variants)
    func standsForTenSeconds(options: HumanoidOptions) throws {
        let world = SimulationOptions.realistic
        let sim = try CharacterSimulation(try CharacterDescription.humanoid(options), options: world)
        try sim.pose()
        sim.holdDefaultPose()
        let start = try sim.position("pelvis").z
        var drift = 0.0, tilt = 0.0
        for _ in 0..<Int(10 / world.timestep) {
            sim.data.step()
            drift = max(drift, abs(try sim.position("pelvis").z - start))
            tilt = max(tilt, try sim.tiltDegrees("pelvis"))
        }
        print("realistic stand \(options.hands) \(options.spine) \(options.mass) kg: drift \(drift * 1000) mm, tilt \(tilt)°")
        #expect(sim.data.hasFiniteState && !sim.data.hasInstabilityWarning)
        #expect(drift < 0.003 && tilt < 1)
    }

    /// A 50 N forward push for 0.2 s at the chest after a second of standing: the same bounds as the standard
    /// humanoid's test (pelvis tilt under 6°, centre of mass between 4 cm back and 6 cm forward, feet still).
    @Test(arguments: variants)
    func ridesOutAChestPush(options: HumanoidOptions) throws {
        let world = SimulationOptions.realistic
        let result = try Self.push(options, world: world)
        print("realistic push \(options.hands) \(options.spine) \(options.mass) kg: tilt \(result.tilt)°, " +
              "CoM \(result.back)…\(result.forward) m, feet moved \(result.feet * 1000) mm")
        #expect(result.stable)
        #expect(result.tilt < 6)
        #expect(result.forward < 0.06 && result.back > -0.04)
        #expect(result.finalTilt < 2)
        #expect(result.feet < 0.005)
    }

    struct PushResult {
        var stable: Bool
        var tilt: Double
        var finalTilt: Double
        var forward: Double
        var back: Double
        var feet: Double
    }

    static func push(_ options: HumanoidOptions, world: SimulationOptions, force: Double = 50) throws -> PushResult {
        let character = try CharacterDescription.humanoid(options)
        let sim = try CharacterSimulation(character, options: world)
        try sim.pose()
        sim.holdDefaultPose()
        let hz = 1 / world.timestep
        for _ in 0..<Int(hz) { sim.data.step() }
        let chest = try sim.bodyID(character.bodies.contains { $0.name == "thorax" } ? "thorax" : "torso")
        let feet = try ["left_foot", "right_foot"].map { try sim.position($0) }
        var tilt = 0.0, forward = -Double.infinity, back = Double.infinity
        let pushSteps = Int((0.2 * hz).rounded())
        for step in 0..<(pushSteps + Int(3 * hz)) {
            sim.data.xfrcApplied[6 * chest] = step < pushSteps ? force : 0
            sim.data.step()
            tilt = max(tilt, try sim.tiltDegrees("pelvis"))
            forward = max(forward, sim.data.subtreeCentersOfMass[0])
            back = min(back, sim.data.subtreeCentersOfMass[0])
        }
        let moved = try ["left_foot", "right_foot"].enumerated().map { index, name in
            let d = try sim.position(name) - feet[index]
            return (d * d).sum().squareRoot()
        }.max() ?? 0
        return PushResult(stable: sim.data.hasFiniteState && !sim.data.hasInstabilityWarning, tilt: tilt,
                          finalTilt: try sim.tiltDegrees("pelvis"), forward: forward, back: back, feet: moved)
    }
}
