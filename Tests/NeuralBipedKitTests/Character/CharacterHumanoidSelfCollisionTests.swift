import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// Self-collision (`HumanoidOptions.selfCollision`, on in `.realistic`): limbs meet the trunk and each other,
/// but nothing touches in the default pose.
@Suite struct CharacterHumanoidSelfCollisionTests {
    static let variants: [HumanoidOptions] = {
        var minimal = HumanoidOptions.minimal, fingered = HumanoidOptions.fingered
        var heavy = HumanoidOptions.heavyLongArmed
        minimal.selfCollision = true
        fingered.selfCollision = true
        heavy.selfCollision = true
        return [.realistic, minimal, fingered, heavy]
    }()

    /// MuJoCo finds no contact between two of the character's geoms at the default pose, and none appears while
    /// the character stands for two seconds.
    @Test(arguments: variants)
    func defaultPoseHasNoSelfContacts(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let exclusions = character.contactExclusions ?? []
        print("self-collision \(character.name): \(exclusions.count) excluded pairs: "
              + exclusions.map { "\($0.first)–\($0.second)" }.joined(separator: ", "))
        let sim = try CharacterSimulation(character, options: .realistic)
        try sim.pose()
        #expect(HumanoidRealism.selfContacts(sim).isEmpty, "\(HumanoidRealism.selfContacts(sim))")
        sim.holdDefaultPose()
        var seen: Set<String> = []
        for _ in 0..<240 {
            sim.data.step()
            for (a, b) in HumanoidRealism.selfContacts(sim) { seen.insert("\(a)–\(b)") }
        }
        #expect(seen.isEmpty, "\(seen)")
        // Exclusions are only for pairs that are close at rest: on the standard build the forearm hangs clear of
        // the abdomen, so the two collide.
        if options == .realistic {
            #expect(!exclusions.contains(CharacterDescription.BodyPair("abdomen", "left_forearm")))
        }
    }

    /// Weightless, with the elbow bent and the shoulder rotating inward, the forearm swings into the abdomen. With
    /// self-collision it stops at the body's surface; without, it passes through. (Measured at 240 Hz: 29° against 67°.)
    @Test func armSwingIntoTheTorsoIsBlocked() throws {
        func swing(selfCollision: Bool) throws -> (rotation: Double, penetration: Double) {
            var options = HumanoidOptions.realistic
            options.selfCollision = selfCollision
            let character = try CharacterDescription.humanoid(options)
            var world = SimulationOptions.realistic
            world.gravity = .zero
            world.ground = nil
            let sim = try CharacterSimulation(character, options: world)
            try sim.pose()
            sim.holdDefaultPose()
            let elbow = try #require(character.actuators.firstIndex { $0.joint == "left_elbow_flexion" })
            let shoulder = try #require(character.actuators.firstIndex { $0.joint == "left_shoulder_internal_rotation" })
            sim.data.ctrl[elbow] = .pi / 2
            for _ in 0..<60 { sim.data.step() }
            sim.data.ctrl[shoulder] = try #require(character.joint(named: "left_shoulder_internal_rotation")?.range).upper
            var penetration = 0.0
            for _ in 0..<180 {
                sim.data.step()
                for contact in sim.data.contacts { penetration = max(penetration, -contact.dist) }
            }
            #expect(sim.data.hasFiniteState && !sim.data.hasInstabilityWarning)
            return (sim.data.qpos[try sim.qposAddress("left_shoulder_internal_rotation")], penetration)
        }
        let blocked = try swing(selfCollision: true), free = try swing(selfCollision: false)
        print("arm swing: with self-collision the shoulder stops at \(blocked.rotation * 180 / .pi)° (deepest " +
              "contact \(blocked.penetration * 1000) mm); without, it reaches \(free.rotation * 180 / .pi)°")
        #expect(free.rotation > 45 * .pi / 180)
        #expect(blocked.rotation < free.rotation - 15 * .pi / 180)
        #expect(blocked.penetration < 0.01)
    }

    /// The cost of self-collision per step, standing (reported; a loose bound guards against a pathological
    /// broad phase).
    @Test func selfCollisionCostIsModest() throws {
        func microseconds(selfCollision: Bool) throws -> Double {
            var options = HumanoidOptions.realistic
            options.selfCollision = selfCollision
            let sim = try CharacterSimulation(try CharacterDescription.humanoid(options), options: .realistic)
            try sim.pose()
            sim.holdDefaultPose()
            for _ in 0..<120 { sim.data.step() }
            var best = Double.infinity
            for _ in 0..<5 {
                let start = ContinuousClock.now
                for _ in 0..<240 { sim.data.step() }
                let elapsed = ContinuousClock.now - start
                best = min(best, Double(elapsed.components.attoseconds) / 1e12 / 240
                    + Double(elapsed.components.seconds) * 1e6 / 240)
            }
            return best
        }
        let with = try microseconds(selfCollision: true), without = try microseconds(selfCollision: false)
        print("self-collision cost: \(with) µs per step with, \(without) µs without (\((with / without - 1) * 100)%)")
        #expect(with < 3 * without)
    }
}
