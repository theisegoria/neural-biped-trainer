import CMuJoCo
import Foundation
@testable import NeuralBipedKit

/// A character compiled into MuJoCo with helpers for forward kinematics and holding the default pose.
final class CharacterSimulation {
    let character: CharacterDescription
    let model: MuJoCoModel
    let data: MuJoCoData

    init(_ character: CharacterDescription, options: SimulationOptions = SimulationOptions()) throws {
        self.character = character
        model = try MuJoCoModel(xml: try MJCFBuilder(options: options).build(character))
        data = try MuJoCoData(model: model)
        data.forward()
    }

    private var m: mjModel { model.pointer.pointee }

    func bodyID(_ name: String) throws -> Int { try model.requireID(of: .body, named: name) }

    /// World position of a body frame after the last forward pass.
    func position(_ name: String) throws -> SIMD3<Double> {
        let id = try bodyID(name), p = data.bodyPositions
        return SIMD3(p[3 * id], p[3 * id + 1], p[3 * id + 2])
    }

    /// World position of a point given in a body's frame.
    func point(_ local: SIMD3<Double>, on name: String) throws -> SIMD3<Double> {
        let id = try bodyID(name), r = data.bodyRotations
        let row = { (i: Int) in SIMD3(r[9 * id + 3 * i], r[9 * id + 3 * i + 1], r[9 * id + 3 * i + 2]) }
        return try position(name) + SIMD3((row(0) * local).sum(), (row(1) * local).sum(), (row(2) * local).sum())
    }

    /// The body's local z axis in world coordinates.
    func upAxis(_ name: String) throws -> SIMD3<Double> {
        let id = try bodyID(name), r = data.bodyRotations
        return SIMD3(r[9 * id + 2], r[9 * id + 5], r[9 * id + 8])
    }

    /// Angle in degrees between the body's local z axis and world +z.
    func tiltDegrees(_ name: String) throws -> Double {
        let up = try upAxis(name)
        return acos(min(1, max(-1, up.z))) * 180 / .pi
    }

    func qposAddress(_ joint: String) throws -> Int {
        Int(m.jnt_qposadr[try model.requireID(of: .joint, named: joint)])
    }

    /// Resets to the default pose with the given hinge angles added, and runs forward kinematics.
    func pose(_ angles: [String: Double] = [:]) throws {
        data.reset()
        for joint in character.hingeJoints { data.qpos[try qposAddress(joint.name)] = joint.defaultAngle }
        for (joint, angle) in angles { data.qpos[try qposAddress(joint)] += angle }
        data.forward()
    }

    /// Sets every actuator's target to its joint's default angle.
    func holdDefaultPose() {
        for (index, actuator) in character.actuators.enumerated() {
            data.ctrl[index] = character.joint(named: actuator.joint)?.defaultAngle ?? 0
        }
    }

    /// The deepest penetration among current contacts, in metres (0 when nothing penetrates).
    var deepestPenetration: Double {
        data.contacts.reduce(0) { max($0, -$1.dist) }
    }

    /// The lowest point of any geom above the ground plane at the current pose, for spheres, capsules and boxes.
    func lowestGeomPoint() -> Double {
        var lowest = Double.infinity
        let sizes = m.geom_size!, xpos = data.pointer.pointee.geom_xpos!, xmat = data.pointer.pointee.geom_xmat!
        for g in 0..<model.geomCount {
            let type = Int(m.geom_type[g])
            guard m.geom_bodyid[g] != 0 else { continue }
            let center = SIMD3(xpos[3 * g], xpos[3 * g + 1], xpos[3 * g + 2])
            let size = SIMD3(sizes[3 * g], sizes[3 * g + 1], sizes[3 * g + 2])
            let mat = (0..<9).map { xmat[9 * g + $0] }
            let bottom: Double
            switch type {
            case Int(mjGEOM_SPHERE.rawValue):
                bottom = center.z - size.x
            case Int(mjGEOM_CAPSULE.rawValue):
                bottom = center.z - abs(mat[8]) * size.y - size.x
            case Int(mjGEOM_BOX.rawValue):
                bottom = center.z - abs(mat[6]) * size.x - abs(mat[7]) * size.y - abs(mat[8]) * size.z
            default:
                continue
            }
            lowest = min(lowest, bottom)
        }
        return lowest
    }
}
