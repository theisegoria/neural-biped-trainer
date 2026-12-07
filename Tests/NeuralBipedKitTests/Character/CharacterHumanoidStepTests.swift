import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// A passive-walker sanity check: no controller, only a hand-scripted open-loop hip and knee swing while the body
/// leans forward over the stance foot. The realistic humanoid must transfer its weight onto the swing foot and land
/// on it, without the stance foot slipping.
@Suite struct CharacterHumanoidStepTests {
    struct StepResult {
        var landed: Bool
        var landingTime: Double
        var swingLoad: Double
        var stanceSlip: Double
        var pelvisDrop: Double
        var stepLength: Double
        var stable: Bool
    }

    /// The script, in seconds after a one-second stand, as servo targets (radians) that change at each key time.
    /// Inversion and abduction tilt both legs to the right, putting the weight over the right (stance) foot with the
    /// pelvis level; then the left leg lifts and swings while the stance ankle leans the body forward, and the
    /// left leg reaches out and lands.
    static let script: [(time: Double, targets: [String: Double])] = [
        (0.0, ["right_ankle_inversion": 0.03, "left_ankle_inversion": -0.03,
               "right_hip_abduction": -0.03, "left_hip_abduction": 0.03]),
        (0.15, ["right_ankle_inversion": 0.05, "left_ankle_inversion": -0.05,
                "right_hip_abduction": -0.05, "left_hip_abduction": 0.05]),
        // Lift and swing the left leg out to its side; lean forward over the stance foot.
        (0.4, ["left_hip_flexion": 0.6, "left_knee_flexion": 1.1, "left_ankle_inversion": 0,
               "left_hip_abduction": 0.25, "right_ankle_dorsiflexion": 0.2]),
        // Reach: the knee extends.
        (0.75, ["left_knee_flexion": 0.1]),
        // Land and take the weight: the trailing hip extends and the stance ankle returns.
        (0.95, ["left_hip_flexion": 0.3, "right_hip_flexion": -0.15, "right_ankle_dorsiflexion": 0,
                "right_ankle_inversion": 0, "right_hip_abduction": 0, "left_hip_abduction": 0.1]),
    ]

    static func step(_ options: HumanoidOptions, world: SimulationOptions) throws -> StepResult {
        let character = try CharacterDescription.humanoid(options)
        let sim = try CharacterSimulation(character, options: world)
        try sim.pose()
        sim.holdDefaultPose()
        let hz = 1 / world.timestep
        for _ in 0..<Int(hz) { sim.data.step() }
        let actuator = Dictionary(uniqueKeysWithValues: character.actuators.enumerated().map { ($1.joint, $0) })
        let m = sim.model.pointer.pointee
        func subtree(_ name: String) throws -> Set<Int> {
            let root = try sim.bodyID(name)
            return Set((0..<sim.model.bodyCount).filter { id in
                var b = id
                while b > 0 { if b == root { return true }; b = Int(m.body_parentid[b]) }
                return false
            })
        }
        let left = try subtree("left_foot"), right = try subtree("right_foot")
        let weight = character.totalMass * 9.81
        let pelvisStart = try sim.position("pelvis").z
        // The stance foot may roll onto its ball, so its slip is measured at the ball, on the sole under the
        // metatarsal heads.
        let ballLocal = SIMD3(HumanoidAnthropometry.metatarsalFromHeel - HumanoidAnthropometry.heelBehindAnkle, 0, 0)
            * HumanoidAnthropometry.footLength * options.height - SIMD3(0, 0, try sim.position("right_foot").z)
        let ballStart = try sim.point(ballLocal, on: "right_foot"), swingStart = try sim.position("left_foot")
        var airborne = 0.0, lifted = false, landed = false, landingTime = 0.0, swingLoad = 0.0, slip = 0.0, drop = 0.0
        var next = 0
        for index in 0..<Int(2.0 * hz) {
            let t = Double(index) / hz
            while next < script.count, script[next].time <= t {
                for (joint, target) in script[next].targets { if let a = actuator[joint] { sim.data.ctrl[a] = target } }
                next += 1
            }
            sim.data.step()
            let leftLoad = HumanoidRealism.groundForce(sim, bodies: left)
            if leftLoad == 0, try sim.position("left_foot").z > swingStart.z + 0.01 { airborne += 1 / hz }
            if airborne > 0.1 { lifted = true }
            if lifted, !landed, leftLoad > 0.2 * weight {
                landed = true
                landingTime = t
            }
            if landed, t < landingTime + 0.5 { swingLoad = max(swingLoad, leftLoad / weight) }
            if !landed || t < landingTime + 0.3, HumanoidRealism.groundForce(sim, bodies: right) > 0.1 * weight {
                let ball = try sim.point(ballLocal, on: "right_foot") - ballStart
                slip = max(slip, (SIMD2(ball.x, ball.y) * SIMD2(ball.x, ball.y)).sum().squareRoot())
            }
            if !landed || t < landingTime + 0.3 { drop = max(drop, pelvisStart - (try sim.position("pelvis").z)) }
        }
        let swingEnd = try sim.position("left_foot")
        return StepResult(landed: landed, landingTime: landingTime, swingLoad: swingLoad, stanceSlip: slip,
                          pelvisDrop: drop, stepLength: swingEnd.x - swingStart.x,
                          stable: sim.data.hasFiniteState && !sim.data.hasInstabilityWarning)
    }

    /// The swing foot lands within 1.2 s of the script's start, at least 10 cm ahead, and carries at least 40% of body
    /// weight within half a second of landing; the stance foot slips less than 2 cm and the pelvis drops less than
    /// 15 cm. (Measured at 240 Hz: lands after 1.08 s, 30 cm ahead, 76% of body weight, 5 mm slip, 2.2 cm drop.)
    /// With no controller the body keeps falling toward the swing side afterwards; the test stops at the transfer.
    @Test func scriptedStepTransfersWeightWithoutSlipping() throws {
        let result = try Self.step(.realistic, world: .realistic)
        print("step: landed \(result.landed) at \(result.landingTime) s, step \(result.stepLength * 100) cm, swing foot " +
              "load \(result.swingLoad * 100)% BW, stance slip \(result.stanceSlip * 1000) mm, pelvis drop " +
              "\(result.pelvisDrop * 100) cm")
        #expect(result.stable)
        #expect(result.landed && result.landingTime < 1.2)
        #expect(result.stepLength > 0.1)
        #expect(result.swingLoad > 0.4)
        #expect(result.stanceSlip < 0.02)
        #expect(result.pelvisDrop < 0.15)
    }
}
