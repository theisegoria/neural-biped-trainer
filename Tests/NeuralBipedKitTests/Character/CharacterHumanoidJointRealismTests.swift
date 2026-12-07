import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// Physiological joints (`HumanoidOptions.JointModel.physiological`): soft, progressive limits, straight knees,
/// a passive toe spring, and servo damping that does not cap swing speed.
@Suite struct CharacterHumanoidJointRealismTests {
    /// Every hinge has a soft limit whose margin stays clear of the default pose; knees stop at straight.
    @Test func everyHingeHasASoftLimitClearOfTheDefaultPose() throws {
        let character = try CharacterDescription.humanoid(.realistic)
        for joint in character.hingeJoints {
            let soft = try #require(joint.limitSoftness, "\(joint.name) has no soft limit")
            let range = try #require(joint.range)
            #expect(soft.margin <= 10 * .pi / 180 + 1e-12)
            #expect(joint.defaultAngle - range.lower >= soft.margin && range.upper - joint.defaultAngle >= soft.margin,
                    "\(joint.name)'s limit engages at the default pose")
        }
        #expect(try #require(character.joint(named: "left_knee_flexion")?.range).lower == 0)
        #expect(try #require(character.joint(named: "left_hip_flexion")?.limitSoftness).margin > 0.17)
        // Standard humanoids keep MuJoCo's stiff limits.
        #expect(try CharacterDescription.humanoid().hingeJoints.allSatisfy { $0.limitSoftness == nil })
    }

    /// Static torque on the hip pushing it into its flexion limit, on a single-hinge rig with the hip's own limit,
    /// armature and inertia: the joint gives little on entering the margin and stiffens steeply toward the limit,
    /// and the hip's full strength pushes it less than 3° past the anatomical limit.
    @Test func limitStiffnessRisesTowardTheLimit() throws {
        let character = try CharacterDescription.humanoid(.realistic)
        var hip = try #require(character.joint(named: "left_hip_flexion"))
        let range = try #require(hip.range), soft = try #require(hip.limitSoftness)
        hip.damping = 50
        hip.stiffness = 0
        let strength = try #require(character.actuators.first { $0.joint == hip.name }?.forceLimit)
        let xml = """
        <mujoco model="hip_limit">
        <compiler angle="radian"/>
        <option timestep="\(1.0 / 120)" integrator="implicitfast" gravity="0 0 0"/>
        <worldbody><body name="leg" pos="0 0 1">
        \(MJCFBuilder.element("joint", MJCFBuilder.jointAttributes(hip)))
        <inertial pos="0 0 -0.35" mass="13" diaginertia="0.6 0.6 0.05"/>
        </body></worldbody>
        </mujoco>
        """
        let model = try MuJoCoModel(xml: xml)
        let data = try MuJoCoData(model: model)
        // The axis is -y, so positive flexion; start inside the range at the margin.
        func settle(torque: Double) -> Double {
            data.pointer.pointee.qfrc_applied[0] = torque
            for _ in 0..<600 { data.step() }
            return data.qpos[0]
        }
        data.qpos[0] = range.upper - soft.margin
        data.forward()
        let torques = [1.0, 2, 5, 10, 20, 50, 100, strength]
        let angles = torques.map { settle(torque: $0) }
        let engage = range.upper - soft.margin
        for (torque, angle) in zip(torques, angles) {
            print(String(format: "hip limit: %6.1f N·m holds %6.2f° past the margin (limit at %.2f°)", torque,
                         (angle - engage) * 180 / .pi, soft.margin * 180 / .pi))
        }
        // Stiffness on entry (first two points) against stiffness near the limit (last two).
        let entry = (torques[1] - torques[0]) / (angles[1] - angles[0])
        let end = (torques[7] - torques[6]) / (angles[7] - angles[6])
        print("hip limit: stiffness \(entry) N·m/rad on entry, \(end) N·m/rad at the end")
        #expect(end > 20 * entry)
        #expect((angles.last ?? 0) < range.upper + 3 * .pi / 180)
        #expect(angles[0] > engage + 0.1 * soft.margin, "entry is not soft")
    }

    /// Standing on the realistic world, an extension torque of 100 N·m on each knee (more than the body weight
    /// lever of a locked knee) leaves the knees less than 1° past straight. (Measured: 0.66°; the standard humanoid's
    /// knee goes 3.7° past.)
    @Test func kneesDoNotHyperextend() throws {
        func hyperextension(_ options: HumanoidOptions, _ world: SimulationOptions) throws -> Double {
            let sim = try CharacterSimulation(try CharacterDescription.humanoid(options), options: world)
            try sim.pose()
            sim.holdDefaultPose()
            let m = sim.model.pointer.pointee
            let dofs = try ["left_knee_flexion", "right_knee_flexion"].map {
                Int(m.jnt_dofadr[try sim.model.requireID(of: .joint, named: $0)])
            }
            let addresses = try ["left_knee_flexion", "right_knee_flexion"].map { try sim.qposAddress($0) }
            var lowest = 0.0
            for step in 0..<Int(1.5 / world.timestep) {
                // Ramp the torque in over half a second after a settle, so the measure is the stop, not a blow.
                let torque = -100 * min(1, max(0, (Double(step) * world.timestep - 0.3) / 0.5))
                for dof in dofs { sim.data.pointer.pointee.qfrc_applied[dof] = torque }
                sim.data.step()
                lowest = min(lowest, addresses.map { sim.data.qpos[$0] }.min() ?? 0)
            }
            return -lowest * 180 / .pi
        }
        let realistic = try hyperextension(.realistic, .realistic)
        let standard = try hyperextension(.standard, SimulationOptions())
        print("knee: hyperextension under 100 N·m, realistic \(realistic)°, standard \(standard)°")
        #expect(realistic < 1)
    }

    /// Weightless, the hip servo is commanded from straight to 70° flexion. With the damping in the servo and the
    /// realistic world, the swing is not capped at force limit / damping (5.6 rad/s with damping on the joint).
    @Test func hipSwingIsNotDampingLimited() throws {
        func peakSpeed(_ options: HumanoidOptions, _ world: SimulationOptions) throws -> Double {
            var weightless = world
            weightless.gravity = .zero
            weightless.ground = nil
            let character = try CharacterDescription.humanoid(options)
            let sim = try CharacterSimulation(character, options: weightless)
            try sim.pose()
            sim.holdDefaultPose()
            let index = try #require(character.actuators.firstIndex { $0.joint == "left_hip_flexion" })
            sim.data.ctrl[index] = 70 * .pi / 180
            let m = sim.model.pointer.pointee
            let dof = Int(m.jnt_dofadr[try sim.model.requireID(of: .joint, named: "left_hip_flexion")])
            var peak = 0.0
            for _ in 0..<Int(0.6 / world.timestep) {
                sim.data.step()
                peak = max(peak, sim.data.qvel[dof])
            }
            return peak
        }
        let standard = try peakSpeed(.standard, SimulationOptions())
        let realistic = try peakSpeed(.realistic, .realistic)
        let hip = try #require(try CharacterDescription.humanoid().joint(named: "left_hip_flexion"))
        let limit = 2.5 * 75 / hip.damping
        print("hip swing: standard peaks at \(standard) rad/s (cap \(limit)), realistic at \(realistic) rad/s")
        #expect(standard < limit + 0.1)
        #expect(realistic > 1.3 * standard)
    }
}
