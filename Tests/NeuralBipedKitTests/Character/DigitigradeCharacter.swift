import Foundation
@testable import NeuralBipedKit

/// The pieces of a description, editable before validation, so tests can break one thing at a time.
struct CharacterParts {
    typealias D = CharacterDescription

    var name: String
    var bodies: [D.Body]
    var joints: [D.Joint]
    var geoms: [D.Geom]
    var sites: [D.Site]
    var actuators: [D.Actuator]
    var contact: D.ContactDefaults
    var roles: D.Roles

    func build() throws -> D {
        try D(name: name, bodies: bodies, joints: joints, geoms: geoms, sites: sites, actuators: actuators,
              contact: contact, roles: roles)
    }
}

/// A non-humanoid test character: a digitigrade biped (thigh, shin, metatarsus, foot per leg) with a three-segment
/// tail and a head, 20 hinges in all. It faces +x with +y to its left, unlike the canonical humanoid, so nothing
/// may assume the humanoid's frame or joint count.
enum DigitigradeCharacter {
    typealias D = CharacterDescription

    static func description() throws -> D { try parts().build() }

    static func parts() -> CharacterParts {
        var bodies: [D.Body] = [D.Body(name: "torso", parent: nil, position: SIMD3(0, 0, 0.705))]
        var joints: [D.Joint] = [.free(name: "root", body: "torso")]
        var geoms: [D.Geom] = []
        let massOnly = (0, 0), contact = (2, 1)

        func body(_ name: String, _ parent: String, _ position: SIMD3<Double>) {
            bodies.append(D.Body(name: name, parent: parent, position: position))
        }
        func hinge(_ name: String, _ body: String, _ axis: SIMD3<Double>, _ lower: Double, _ upper: Double,
                   defaultAngle: Double = 0) {
            joints.append(D.Joint(name: name, body: body, axis: axis, range: D.Limits(lower, upper), damping: 1.5,
                                  armature: 0.01, defaultAngle: defaultAngle))
        }
        func capsule(_ name: String, _ body: String, to end: SIMD3<Double>, radius: Double, _ mass: D.MassSource,
                     _ collision: (Int, Int)) {
            geoms.append(D.Geom(name: name, body: body, shape: .capsule(radius: radius, from: .zero, to: end),
                                massSource: mass, collisionType: collision.0, collisionAffinity: collision.1))
        }

        let x = SIMD3<Double>(1, 0, 0), y = SIMD3<Double>(0, 1, 0), z = SIMD3<Double>(0, 0, 1)
        capsule("torso_core", "torso", to: SIMD3(0.32, 0, 0.04), radius: 0.09, .density(kilogramsPerCubicMetre: 900), contact)

        body("head", "torso", SIMD3(0.36, 0, 0.08))
        hinge("neck_pitch", "head", y, -0.6, 0.6)
        hinge("neck_yaw", "head", z, -0.8, 0.8)
        geoms.append(D.Geom(name: "head_skull", body: "head", shape: .sphere(radius: 0.07, center: SIMD3(0.06, 0, 0.03)),
                            massSource: .mass(kilograms: 1.6), collisionType: contact.0, collisionAffinity: contact.1))

        var parent = "torso", offset = SIMD3<Double>(-0.02, 0, 0)
        for index in 1...3 {
            let name = "tail_\(index)"
            body(name, parent, offset)
            hinge("\(name)_pitch", name, y, -0.5, 0.5, defaultAngle: index == 1 ? 0.1 : 0)
            hinge("\(name)_yaw", name, z, -0.7, 0.7)
            capsule("\(name)_bone", name, to: SIMD3(-0.16, 0, 0), radius: 0.045 - 0.01 * Double(index),
                    .density(kilogramsPerCubicMetre: 700), massOnly)
            parent = name
            offset = SIMD3(-0.16, 0, 0)
        }

        for (side, lateral) in [("left", 0.11), ("right", -0.11)] {
            body("\(side)_thigh", "torso", SIMD3(0.04, lateral, -0.05))
            hinge("\(side)_hip_pitch", "\(side)_thigh", y, -1.2, 1.2)
            hinge("\(side)_hip_roll", "\(side)_thigh", x, -0.5, 0.5)
            hinge("\(side)_hip_yaw", "\(side)_thigh", z, -0.5, 0.5)
            capsule("\(side)_femur", "\(side)_thigh", to: SIMD3(0.12, 0, -0.2), radius: 0.055, .mass(kilograms: 2.4), massOnly)

            body("\(side)_shin", "\(side)_thigh", SIMD3(0.12, 0, -0.2))
            hinge("\(side)_knee", "\(side)_shin", y, -1.6, 0.6)
            capsule("\(side)_tibia", "\(side)_shin", to: SIMD3(-0.15, 0, -0.2), radius: 0.04, .mass(kilograms: 1.2), massOnly)

            body("\(side)_metatarsus", "\(side)_shin", SIMD3(-0.15, 0, -0.2))
            hinge("\(side)_ankle", "\(side)_metatarsus", y, -1.0, 1.4)
            capsule("\(side)_cannon", "\(side)_metatarsus", to: SIMD3(0.04, 0, -0.21), radius: 0.03, .mass(kilograms: 0.5), massOnly)

            body("\(side)_foot", "\(side)_metatarsus", SIMD3(0.04, 0, -0.21))
            hinge("\(side)_toe", "\(side)_foot", y, -0.8, 0.8)
            geoms.append(D.Geom(name: "\(side)_pad", body: "\(side)_foot",
                                shape: .box(halfExtents: SIMD3(0.07, 0.04, 0.02), center: SIMD3(0.04, 0, -0.02),
                                            orientation: D.identityRotation),
                                massSource: .mass(kilograms: 0.3), friction: SIMD3(1.1, 0.01, 0.001),
                                collisionType: contact.0, collisionAffinity: contact.1))
            geoms.append(D.Geom(name: "\(side)_claw", body: "\(side)_foot",
                                shape: .sphere(radius: 0.02, center: SIMD3(0.12, 0, -0.02)),
                                massSource: .mass(kilograms: 0.05), collisionType: contact.0, collisionAffinity: contact.1))
        }

        let hinges = joints.filter { $0.kind == .hinge }
        let actuators = hinges.map { joint in
            let strong = joint.name.contains("hip") || joint.name.contains("knee") || joint.name.contains("ankle")
            return D.Actuator(name: "\(joint.name)_servo", joint: joint.name, kp: strong ? 160 : 40, kd: strong ? 4 : 1,
                              forceLimit: strong ? 120 : 30)
        }
        let lateralAxis = SIMD3<Double>(0, 1, 0)
        let bodyPairs = ["thigh", "shin", "metatarsus", "foot"].map { D.MirrorPair(left: "left_\($0)", right: "right_\($0)") }
        let jointPairs = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle", "toe"]
            .map { D.MirrorPair(left: "left_\($0)", right: "right_\($0)") }
        let mirror = D.MirrorSymmetry(
            lateralAxis: lateralAxis, bodyPairs: bodyPairs, jointPairs: jointPairs,
            signFlippedJoints: D.MirrorSymmetry.signFlippedJoints(bodies: bodies, joints: joints, jointPairs: jointPairs,
                                                                  lateralAxis: lateralAxis))
        let roles = D.Roles(
            rootBody: "torso",
            feet: ["left", "right"].map { D.Foot(body: "\($0)_foot", contactGeoms: ["\($0)_pad", "\($0)_claw"]) },
            up: D.UpReference(body: "torso"), standingRootHeight: 0.705, mirror: mirror,
            groups: [D.JointGroup(name: "tail", joints: hinges.map(\.name).filter { $0.hasPrefix("tail") }),
                     D.JointGroup(name: "head", joints: ["neck_pitch", "neck_yaw"])])
        return CharacterParts(name: "digitigrade_tailed_biped", bodies: bodies, joints: joints, geoms: geoms,
                              sites: [D.Site(name: "tail_tip", body: "tail_3", position: SIMD3(-0.16, 0, 0), radius: 0.01)],
                              actuators: actuators, contact: D.ContactDefaults(condim: 3), roles: roles)
    }
}
