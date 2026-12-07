import CMuJoCo
import Foundation
@testable import NeuralBipedKit

/// Standalone models and measurements for the humanoid realism tests.
enum HumanoidRealism {
    typealias D = CharacterDescription

    /// The foot and toe parts of a humanoid, for building small rigs around one foot.
    struct FootParts {
        var foot: D.Body
        var toes: D.Body?
        var ankle: D.Joint
        var toeJoint: D.Joint?
        var geoms: [D.Geom]
        var contact: D.ContactDefaults
        /// Foot length, heel to tip, in metres.
        var length: Double
        /// The heel's back edge in the foot frame (x) and the sole's height (z).
        var heelX: Double
        var soleZ: Double

        init(_ character: D, side: String = "left_") throws {
            func body(_ name: String) -> D.Body? { character.bodies.first { $0.name == name } }
            guard let foot = body(side + "foot"), let ankle = character.joint(named: side + "ankle_dorsiflexion") else {
                throw BipedError("The character has no \(side)foot.")
            }
            self.foot = foot
            toes = body(side + "toes")
            self.ankle = ankle
            toeJoint = character.joint(named: side + "toe_flexion")
            let names = Set([foot.name] + (toes.map { [$0.name] } ?? []))
            geoms = character.geoms.filter { names.contains($0.body) }
            contact = character.contact
            let height = character.roles.standingRootHeight / (HumanoidAnthropometry.thighLength
                + HumanoidAnthropometry.shankLength + HumanoidAnthropometry.ankleHeight)
                * HumanoidAnthropometry.verticalStack
            length = HumanoidAnthropometry.footLength * height
            heelX = -HumanoidAnthropometry.heelBehindAnkle * length
            soleZ = -HumanoidAnthropometry.ankleHeight * height / HumanoidAnthropometry.verticalStack
        }

        /// The foot body's XML (and its toes) with the given ankle joint, placed `at` in its parent.
        func xml(ankle: D.Joint?, at position: SIMD3<Double>, extraMass: Double = 0) -> String {
            var lines: [String] = []
            lines.append("<body name=\"\(foot.name)\" pos=\"\(MJCFBuilder.format(position))\">")
            if let ankle { lines.append(MJCFBuilder.element("joint", MJCFBuilder.jointAttributes(ankle))) }
            if let inertial = foot.inertial {
                if extraMass > 0 {
                    // A load centred over the ankle at ankle height, with the foot's own mass.
                    let total = inertial.mass + extraMass
                    let com = inertial.centerOfMass * (inertial.mass / total)
                    lines.append(MJCFBuilder.element("inertial", [("pos", MJCFBuilder.format(com)),
                                                                  ("mass", MJCFBuilder.format(total)),
                                                                  ("diaginertia", "2 2 2")]))
                } else {
                    lines.append(inertialXML(inertial))
                }
            }
            for geom in geoms where geom.body == foot.name {
                lines.append(MJCFBuilder.element("geom", MJCFBuilder.geomAttributes(geom)))
            }
            if let toes, let inertial = toes.inertial {
                lines.append("<body name=\"\(toes.name)\" pos=\"\(MJCFBuilder.format(toes.position))\">")
                if let toeJoint { lines.append(MJCFBuilder.element("joint", MJCFBuilder.jointAttributes(toeJoint))) }
                lines.append(inertialXML(inertial))
                for geom in geoms where geom.body == toes.name {
                    lines.append(MJCFBuilder.element("geom", MJCFBuilder.geomAttributes(geom)))
                }
                lines.append("</body>")
            }
            lines.append("</body>")
            return lines.joined(separator: "\n")
        }

        private func inertialXML(_ inertial: D.Inertial) -> String {
            MJCFBuilder.element("inertial", [("pos", MJCFBuilder.format(inertial.centerOfMass)),
                                             ("mass", MJCFBuilder.format(inertial.mass)),
                                             ("diaginertia", MJCFBuilder.format(inertial.diagonalInertia))])
        }
    }

    /// The `<mujoco>` header: options, the character's contact defaults and a ground plane.
    static func header(_ name: String, options: SimulationOptions, contact: D.ContactDefaults) -> String {
        var option = [("timestep", MJCFBuilder.format(options.timestep)), ("integrator", options.integrator.rawValue)]
        if let cone = options.cone { option.append(("cone", cone.rawValue)) }
        if let impratio = options.impratio { option.append(("impratio", MJCFBuilder.format(impratio))) }
        return """
        <mujoco model="\(name)">
        <compiler angle="radian"/>
        \(MJCFBuilder.element("option", option))
        <default>\(MJCFBuilder.element("geom", [("condim", String(contact.condim)),
                                                ("friction", MJCFBuilder.format(contact.friction)),
                                                ("solref", MJCFBuilder.format([contact.solref.x, contact.solref.y])),
                                                ("solimp", MJCFBuilder.format(contact.solimp))]))</default>
        <worldbody>
        <geom name="ground" type="plane" size="5 5 0.1" contype="1" conaffinity="2"/>
        """
    }

    // MARK: Centre of pressure

    /// The centre of pressure of `bodies`' contacts with the world, in world coordinates, and the total normal force.
    static func centerOfPressure(model: MuJoCoModel, data: MuJoCoData, bodies: Set<Int>) -> (SIMD3<Double>, Double)? {
        var moment = SIMD3<Double>.zero, total = 0.0
        var force = [Double](repeating: 0, count: 6)
        let m = model.pointer.pointee
        for (index, contact) in data.contacts.enumerated() {
            let b1 = Int(m.geom_bodyid[Int(contact.geom.0)]), b2 = Int(m.geom_bodyid[Int(contact.geom.1)])
            guard (bodies.contains(b1) && b2 == 0) || (bodies.contains(b2) && b1 == 0) else { continue }
            mj_contactForce(model.pointer, data.pointer, Int32(index), &force)
            let normal = force[0]
            moment += normal * SIMD3(contact.pos.0, contact.pos.1, contact.pos.2)
            total += normal
        }
        return total > 0 ? (moment / total, total) : nil
    }

    /// `world` expressed in the frame of body `id`.
    static func local(_ world: SIMD3<Double>, body id: Int, data: MuJoCoData) -> SIMD3<Double> {
        let p = data.bodyPositions, r = data.bodyRotations
        let d = world - SIMD3(p[3 * id], p[3 * id + 1], p[3 * id + 2])
        // xmat is row-major world-from-body; its transpose maps world to body.
        return SIMD3(r[9 * id] * d.x + r[9 * id + 3] * d.y + r[9 * id + 6] * d.z,
                     r[9 * id + 1] * d.x + r[9 * id + 4] * d.y + r[9 * id + 7] * d.z,
                     r[9 * id + 2] * d.x + r[9 * id + 5] * d.y + r[9 * id + 8] * d.z)
    }

    // MARK: Foot roll rig

    /// One sample of the roll: the shank's forward pitch in radians and the centre of pressure along the foot (foot
    /// frame x, metres; the ankle is 0).
    struct RollSample {
        var pitch: Double
        var pressure: Double
    }

    /// Body weight on one planted foot while the shank pitches from `from` to `to` (radians, positive leaning
    /// forward over the foot) about the ankle.
    ///
    /// The rig: a carriage carrying the whole body mass slides freely in x and z (so the load on the leg stays
    /// vertical) and holds the shank's absolute pitch with a stiff servo; the shank (the leg below the hip, knee
    /// locked, `legLength` long) carries the foot on an ankle with the walking quasi-stiffness of the human ankle
    /// (`ankleStiffness`, N·m/rad) and the character's own ankle limits, toes, toe joint and contacts. The foot is
    /// free to stay flat, roll onto its heel or rise onto its ball and toes, as the load demands.
    static func roll(_ character: D, options: SimulationOptions, from: Double = -20 * .pi / 180,
                     to: Double = 20 * .pi / 180, seconds: Double = 8) throws -> (samples: [RollSample], foot: FootParts,
                                                                                 slip: Double, stable: Bool) {
        let parts = try FootParts(character)
        let mass = character.totalMass
        let legLength = character.roles.standingRootHeight + parts.soleZ
        var ankle = parts.ankle
        ankle.stiffness = ankleStiffnessPerKilogram * mass
        ankle.damping = 0.1 * ankle.stiffness
        let xml = header("foot_roll", options: options, contact: parts.contact) + """
        <body name="carriage" pos="0 0 \(MJCFBuilder.format(legLength - parts.soleZ))">
        <joint name="cx" type="slide" axis="1 0 0"/>
        <joint name="cz" type="slide" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="\(MJCFBuilder.format(mass))" diaginertia="1 1 1"/>
        <body name="shank" pos="0 0 0">
        <joint name="pitch" type="hinge" axis="0 1 0" armature="200" damping="0"/>
        <inertial pos="0 0 \(MJCFBuilder.format(-legLength / 2))" mass="1" diaginertia="0.05 0.05 0.001"/>
        \(parts.xml(ankle: ankle, at: SIMD3(0, 0, -legLength)))
        </body>
        </body>
        </worldbody>
        <actuator><position name="pitch" joint="pitch" kp="200000" kv="12000"/></actuator>
        </mujoco>
        """
        let model = try MuJoCoModel(xml: xml)
        let data = try MuJoCoData(model: model)
        let m = model.pointer.pointee
        let address = { (name: String) throws -> Int in Int(m.jnt_qposadr[try model.requireID(of: .joint, named: name)]) }
        let pitch = try address("pitch"), ankleAddress = try address(ankle.name), cx = try address("cx")
        let cz = try address("cz")
        // Start with the foot flat: the shank leans `from`, the ankle compensates.
        data.qpos[pitch] = from
        data.qpos[ankleAddress] = from
        data.qpos[cx] = legLength * sin(from)
        data.qpos[cz] = -legLength * (1 - cos(from))
        data.ctrl[0] = from
        data.forward()
        let footID = try model.requireID(of: .body, named: parts.foot.name)
        var bodies: Set<Int> = [footID]
        if let toes = parts.toes { bodies.insert(try model.requireID(of: .body, named: toes.name)) }
        let dt = options.timestep
        for _ in 0..<Int(1.0 / dt) { data.step() }
        var samples: [RollSample] = []
        var flatStart: SIMD2<Double>?
        var slip = 0.0
        let steps = Int(seconds / dt)
        for step in 0...steps {
            data.ctrl[0] = from + (to - from) * Double(step) / Double(steps)
            data.step()
            if let (cop, _) = centerOfPressure(model: model, data: data, bodies: bodies) {
                samples.append(RollSample(pitch: data.qpos[pitch], pressure: local(cop, body: footID, data: data).x))
            }
            // Slip: how far the foot moves while it lies flat (within 0.5°). Rolling on the heel or the ball moves
            // the ankle by design, so those phases do not count.
            if abs(data.bodyRotations[9 * footID + 6]) < sin(0.5 * .pi / 180) {
                let now = SIMD2(data.bodyPositions[3 * footID], data.bodyPositions[3 * footID + 1])
                let origin = flatStart ?? now
                flatStart = origin
                slip = max(slip, ((now - origin) * (now - origin)).sum().squareRoot())
            }
        }
        return (samples, parts, slip, data.hasFiniteState && !data.hasInstabilityWarning)
    }

    /// The human ankle's quasi-stiffness in the controlled-dorsiflexion phase of walking, N·m/rad per kilogram:
    /// about 5 (0.09 N·m/deg/kg), after Shamaei, Sawicki & Dollar (2013, PLoS ONE 8(3): e59935). From memory,
    /// unverified.
    static let ankleStiffnessPerKilogram = 5.0

    // MARK: Yaw rig

    /// Body weight on one planted foot and a yaw torque ramped up at `rate` N·m/s: the torque at which the foot has
    /// turned 1°.
    static func yawResistance(_ character: D, options: SimulationOptions, rate: Double = 40,
                              limit: Double = 400) throws -> Double {
        let parts = try FootParts(character)
        let mass = character.totalMass
        let xml = header("foot_yaw", options: options, contact: parts.contact) + """
        <body name="load" pos="0 0 \(MJCFBuilder.format(-parts.soleZ))">
        <freejoint name="root"/>
        <inertial pos="0 0 0" mass="0.001" diaginertia="0.001 0.001 0.001"/>
        \(parts.xml(ankle: nil, at: .zero, extraMass: mass - (parts.foot.inertial?.mass ?? 0)))
        </body>
        </worldbody>
        </mujoco>
        """
        let model = try MuJoCoModel(xml: xml)
        let data = try MuJoCoData(model: model)
        data.forward()
        let foot = try model.requireID(of: .body, named: parts.foot.name)
        let dt = options.timestep
        for _ in 0..<Int(0.5 / dt) { data.step() }
        func yaw() -> Double {
            let q = data.bodyOrientations
            return atan2(2 * (q[4 * foot] * q[4 * foot + 3] + q[4 * foot + 1] * q[4 * foot + 2]),
                         1 - 2 * (q[4 * foot + 2] * q[4 * foot + 2] + q[4 * foot + 3] * q[4 * foot + 3]))
        }
        let start = yaw()
        var torque = 0.0
        while torque < limit {
            torque += rate * dt
            data.xfrcApplied[6 * foot + 5] = torque
            data.step()
            if abs(yaw() - start) > .pi / 180 { return torque }
        }
        return limit
    }

    // MARK: Whole-body measurements

    /// Root-mean-square linear speed of the two feet (m/s) over `seconds` of standing, after a one-second settle.
    static func footSpeedRMS(_ sim: CharacterSimulation, seconds: Double) throws -> Double {
        let dt = sim.model.timestep
        for _ in 0..<Int(1 / dt) { sim.data.step() }
        let feet = try ["left_foot", "right_foot"].map { try sim.bodyID($0) }
        var velocity = [Double](repeating: 0, count: 6)
        var sum = 0.0, count = 0
        for _ in 0..<Int(seconds / dt) {
            sim.data.step()
            for foot in feet {
                sim.data.bodyVelocity(foot, local: false, into: &velocity)
                sum += velocity[3] * velocity[3] + velocity[4] * velocity[4] + velocity[5] * velocity[5]
                count += 1
            }
        }
        return (sum / Double(count)).squareRoot()
    }

    /// Contacts between two of the character's own geoms.
    static func selfContacts(_ sim: CharacterSimulation) -> [(String, String)] {
        let m = sim.model.pointer.pointee
        return sim.data.contacts.compactMap { contact in
            let g1 = Int(contact.geom.0), g2 = Int(contact.geom.1)
            guard m.geom_bodyid[g1] != 0, m.geom_bodyid[g2] != 0 else { return nil }
            return (sim.model.name(of: .geom, id: g1) ?? "", sim.model.name(of: .geom, id: g2) ?? "")
        }
    }

    /// Normal force of the contacts between `body`'s subtree and the world.
    static func groundForce(_ sim: CharacterSimulation, bodies: Set<Int>) -> Double {
        centerOfPressure(model: sim.model, data: sim.data, bodies: bodies)?.1 ?? 0
    }
}
