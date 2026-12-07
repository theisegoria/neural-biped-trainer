import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// The rounded foot and shoe contact of `HumanoidOptions.realistic`: heel-to-toe roll, yaw grip, no chatter.
@Suite struct CharacterHumanoidFootContactTests {
    /// The heel capsule is behind the ankle, the ball capsule across the metatarsal heads (first ahead of fifth), the
    /// toe pad near the tip; every contact geom's lowest point is on the sole.
    @Test func roundedFootIsAnatomical() throws {
        let character = try CharacterDescription.humanoid(.realistic)
        #expect(character.roles.feet[0].contactGeoms == ["left_heel", "left_ball", "left_toes"])
        #expect(character.roles.feet[1].contactGeoms == ["right_heel", "right_ball", "right_toes"])
        func capsule(_ name: String) throws -> (Double, SIMD3<Double>, SIMD3<Double>) {
            let geom = try #require(character.geoms.first { $0.name == name })
            guard case let .capsule(radius, from, to) = geom.shape else { throw BipedError("\(name) is not a capsule") }
            #expect(geom.condim == 6)
            return (radius, from, to)
        }
        let heel = try capsule("left_heel"), ball = try capsule("left_ball")
        #expect(heel.1.x < -0.03 && ball.1.x > 0.1)
        // Medial (−y on the left foot) metatarsal head ahead of the lateral one.
        #expect(ball.1.y < 0 && ball.1.x > ball.2.x)
        let right = try capsule("right_ball")
        #expect(right.1 == SIMD3(ball.1.x, -ball.1.y, ball.1.z))
        let sim = try CharacterSimulation(character, options: .realistic)
        try sim.pose()
        #expect(abs(sim.lowestGeomPoint()) < 1e-9)
        #expect(try #require(character.joint(named: "left_toe_flexion")).stiffness > 0)
    }

    /// Body weight on one planted foot while the shank pitches from −20° to +20° about the ankle: the centre of
    /// pressure moves forward without going back, across at least 60% of the foot, with no jump larger than 3% of
    /// foot length between samples 0.05° apart.
    @Test(arguments: [(HumanoidOptions.realistic, SimulationOptions.realistic)])
    func centreOfPressureRollsHeelToToe(options: HumanoidOptions, simulation: SimulationOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let roll = try HumanoidRealism.roll(character, options: simulation)
        #expect(roll.stable)
        let pressure = roll.samples.map(\.pressure)
        let travel = (pressure.max() ?? 0) - (pressure.min() ?? 0)
        var backward = 0.0, jump = 0.0
        for (a, b) in zip(pressure, pressure.dropFirst()) {
            backward = max(backward, a - b)
            jump = max(jump, abs(b - a))
        }
        let length = roll.foot.length
        print("roll: travel \(travel / length) of foot, from \(pressure.first ?? 0) to \(pressure.last ?? 0), " +
              "largest jump \(jump / length), largest step back \(backward * 1000) mm, slip \(roll.slip * 1000) mm")
        for degrees in stride(from: -20.0, through: 20.0, by: 2.5) {
            if let sample = roll.samples.min(by: { abs($0.pitch * 180 / .pi - degrees) < abs($1.pitch * 180 / .pi - degrees) }) {
                print(String(format: "  pitch %6.1f°  CoP %7.1f mm from the ankle (%5.1f%% from the heel)", degrees,
                             sample.pressure * 1000, (sample.pressure - roll.foot.heelX) / length * 100))
            }
        }
        #expect(travel > 0.6 * length)
        #expect(backward < 0.002)
        #expect(jump < 0.03 * length)
        #expect(roll.slip < 0.002)
    }

    /// A planted foot under body weight resists a yaw torque: it turns less than 1° below 40 N·m. (Measured: 49 N·m,
    /// against 45 N·m for the standard box foot and 45.5 N·m for the rounded foot without torsional friction.)
    @Test func plantedFootResistsYaw() throws {
        let realistic = try HumanoidRealism.yawResistance(try CharacterDescription.humanoid(.realistic),
                                                          options: .realistic)
        // The same foot with sliding friction only (condim 3).
        let character = try CharacterDescription.humanoid(.realistic)
        let geoms = character.geoms.map { geom -> CharacterDescription.Geom in
            var geom = geom
            geom.condim = nil
            return geom
        }
        let slideOnly = try HumanoidRealism.yawResistance(
            try CharacterDescription(name: character.name, bodies: character.bodies, joints: character.joints,
                                     geoms: geoms, sites: character.sites, actuators: character.actuators,
                                     contact: character.contact, roles: character.roles,
                                     contactExclusions: character.contactExclusions), options: .realistic)
        let standard = try HumanoidRealism.yawResistance(try CharacterDescription.humanoid(), options: SimulationOptions())
        print("yaw: realistic foot turns 1° at \(realistic) N·m, rounded without torsional friction at \(slideOnly) N·m, " +
              "standard at \(standard) N·m")
        #expect(realistic > 40)

    }

    /// Standing still for five seconds after a one-second settle: the feet's root-mean-square speed stays below
    /// 0.1 mm/s, no chatter. (Measured: 0.020 mm/s, against 0.013 mm/s for the standard humanoid.)
    @Test func standingFeetDoNotChatter() throws {
        let sim = try CharacterSimulation(try CharacterDescription.humanoid(.realistic), options: .realistic)
        try sim.pose()
        sim.holdDefaultPose()
        let rms = try HumanoidRealism.footSpeedRMS(sim, seconds: 5)
        let standard = try CharacterSimulation(try CharacterDescription.humanoid())
        try standard.pose()
        standard.holdDefaultPose()
        let standardRMS = try HumanoidRealism.footSpeedRMS(standard, seconds: 5)
        print("chatter: realistic foot speed RMS \(rms * 1000) mm/s, standard \(standardRMS * 1000) mm/s")
        #expect(sim.data.hasFiniteState && !sim.data.hasInstabilityWarning)
        #expect(rms < 0.0001)
    }
}
