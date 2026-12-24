import CMuJoCo
import Foundation

extension EvaluationCharacter {
    /// The scales gait metrics are normalised by: leg length (hip height when standing), mass and gravity.
    public func gaitScales() throws -> GaitScales {
        GaitScales(legLength: try Self.legLength(description, model: makeModel()), mass: totalMass, gravity: gravity)
    }

    /// The hip's height above flat ground when standing: the standing root height less the drop from the root to the
    /// top body of each leg (the first body on a foot's chain below the lowest body every foot shares), at the
    /// default pose. Falls back to the standing root height when the feet share no body.
    static func legLength(_ description: CharacterDescription, model: MuJoCoModel, ankleToHip: Bool = false) throws -> Double {
        let data = try MuJoCoData(model: model)
        data.reset()
        data.forward()
        let m = model.pointer, d = data.pointer
        func chain(_ body: Int) -> [Int] {
            var result: [Int] = [], current = body
            while current > 0, result.count <= model.bodyCount {
                result.append(current)
                current = Int(m.pointee.body_parentid[current])
            }
            return result
        }
        let standing = description.roles.standingRootHeight
        guard let root = model.id(of: .body, named: description.roles.rootBody) else { return standing }
        let chains = description.roles.feet.compactMap { model.id(of: .body, named: $0.body) }.map(chain)
        guard chains.count >= 2 else { return standing }
        let shared = chains.dropFirst().reduce(Set(chains[0])) { $0.intersection($1) }
        let hips = chains.compactMap { c -> Int? in
            guard let index = c.firstIndex(where: shared.contains), index > 0 else { return nil }
            return c[index - 1]
        }
        guard !hips.isEmpty else { return standing }
        if ankleToHip {
            var total = 0.0
            for leg in chains {
                let links = leg.prefix { !shared.contains($0) }
                for (child, parent) in zip(links, links.dropFirst()) {
                    let a = d.pointee.xpos + 3*child, b = d.pointee.xpos + 3*parent
                    let delta = SIMD3(a[0]-b[0], a[1]-b[1], a[2]-b[2])
                    total += sqrt(delta.x*delta.x + delta.y*delta.y + delta.z*delta.z)
                }
            }
            return total/Double(chains.count)
        }
        let rootZ = d.pointee.xpos[3 * root + 2]
        let hipZ = hips.map { d.pointee.xpos[3 * $0 + 2] }.reduce(0, +) / Double(hips.count)
        let length = standing - (rootZ - hipZ)
        return length > 0.05 * standing && length.isFinite ? length : standing
    }
}

/// Reads a `GaitFrame` from a running environment instance. Built once per scenario environment from the compiled
/// model, the environment's topology and the character's roles, so sampling does no name lookups.
struct GaitProbe {
    /// The joint and the sign that makes its angle positive when the limb swings forward.
    struct Flexion {
        var qposAddress: Int
        var sign: Double
    }

    let scales: GaitScales
    let ankleToHip: Double
    let topology: CharacterTopology
    /// Collision geoms of each foot.
    let footGeoms: [[Int]]
    let headBody: Int
    /// Left shoulder, right shoulder, left hip, right hip.
    let limbs: [Flexion]?

    init(character: EvaluationCharacter, model: MuJoCoModel, topology: CharacterTopology) throws {
        self.topology = topology
        ankleToHip = try EvaluationCharacter.legLength(character.description, model: model, ankleToHip: true)
        scales = GaitScales(legLength: try EvaluationCharacter.legLength(character.description, model: model),
                            mass: character.totalMass, gravity: character.gravity)
        footGeoms = topology.footBodies.indices.map { foot in topology.geomFoot.indices.filter { topology.geomFoot[$0] == foot } }
        let head = character.description.bodies.first { $0.name.lowercased().contains("head") }
        headBody = head.flatMap { model.id(of: .body, named: $0.name) } ?? topology.rootBody
        limbs = try Self.limbJoints(character, model: model, topology: topology)
    }

    /// The shoulder and hip flexion joints: of the mirrored hinge pairs in the "arms" group (and in the "legs" group,
    /// or on the legs' body chains when there is none), the pair closest to the root whose axis lies along the
    /// lateral axis. `nil` when the character has no such arm or leg pair.
    static func limbJoints(_ character: EvaluationCharacter, model: MuJoCoModel,
                           topology: CharacterTopology) throws -> [Flexion]? {
        let description = character.description
        let groups = description.roles.groups
        guard let arms = groups.first(where: { $0.name.lowercased() == "arms" }).map({ Set($0.joints) }), !arms.isEmpty else {
            return nil
        }
        let legs: Set<String>
        if let group = groups.first(where: { $0.name.lowercased() == "legs" }), !group.joints.isEmpty {
            legs = Set(group.joints)
        } else {
            let legBodies = legBodySet(description)
            legs = Set(description.joints.filter { legBodies.contains($0.body) }.map(\.name))
        }
        let data = try MuJoCoData(model: model)
        data.reset()
        data.forward()
        let m = model.pointer, d = data.pointer
        let r = d.pointee.xmat + 9 * topology.rootBody
        let a = topology.forwardAxis
        let forward = SIMD3(r[0] * a.x + r[1] * a.y + r[2] * a.z, r[3] * a.x + r[4] * a.y + r[5] * a.z,
                            r[6] * a.x + r[7] * a.y + r[8] * a.z)
        let lateral = CharacterGeometry.normalized(description.roles.mirror.lateralAxis)
        let down = SIMD3<Double>(0, 0, -1)

        func flexion(_ name: String) -> (Flexion, depth: Int)? {
            guard let joint = model.id(of: .joint, named: name), m.pointee.jnt_type[joint] == Int32(mjJNT_HINGE.rawValue) else {
                return nil
            }
            let axis = SIMD3(d.pointee.xaxis[3 * joint], d.pointee.xaxis[3 * joint + 1], d.pointee.xaxis[3 * joint + 2])
            guard abs((axis * lateral).sum()) > 0.7 else { return nil }
            // A positive rotation about `axis` moves a hanging limb along `axis × down`.
            let swing = (CharacterGeometry.cross(axis, down) * forward).sum()
            var depth = 0, body = Int(m.pointee.jnt_bodyid[joint])
            while body > 0, depth <= model.bodyCount {
                depth += 1
                body = Int(m.pointee.body_parentid[body])
            }
            return (Flexion(qposAddress: Int(m.pointee.jnt_qposadr[joint]), sign: swing >= 0 ? 1 : -1), depth)
        }
        func pair(in set: Set<String>) -> (left: Flexion, right: Flexion)? {
            let candidates = description.roles.mirror.jointPairs.compactMap { p -> (Flexion, Flexion, Int)? in
                guard set.contains(p.left), set.contains(p.right), let l = flexion(p.left), let r = flexion(p.right) else {
                    return nil
                }
                return (l.0, r.0, min(l.depth, r.depth))
            }
            return candidates.min { $0.2 < $1.2 }.map { ($0.0, $0.1) }
        }
        guard let shoulders = pair(in: arms), let hips = pair(in: legs) else { return nil }
        return [shoulders.left, shoulders.right, hips.left, hips.right]
    }

    /// Bodies on the feet's chains below the lowest body every foot shares.
    static func legBodySet(_ description: CharacterDescription) -> Set<String> {
        let parent = Dictionary(description.bodies.map { ($0.name, $0.parent) }, uniquingKeysWith: { first, _ in first })
        func chain(_ body: String) -> [String] {
            var result: [String] = [], current: String? = body
            while let name = current, result.count <= description.bodies.count {
                result.append(name)
                current = parent[name] ?? nil
            }
            return result
        }
        let chains = description.roles.feet.map { chain($0.body) }
        let shared = chains.dropFirst().reduce(Set(chains.first ?? [])) { $0.intersection($1) }
        return Set(chains.flatMap { $0.filter { !shared.contains($0) } })
    }

    /// The gait frame of `instance` now, at `time` seconds, with the step's `actions`.
    func frame(_ instance: EnvironmentInstance, time: Double, actions: ArraySlice<Float>) -> GaitFrame {
        let model = instance.model, data = instance.data
        let d = data.pointer
        var velocity = [Double](repeating: 0, count: 6)
        func objectVelocity(_ type: mjtObj, _ id: Int) -> SIMD3<Double> {
            velocity.withUnsafeMutableBufferPointer { v in
                guard let base = v.baseAddress else { return }
                mj_objectVelocity(model.pointer, data.pointer, Int32(type.rawValue), Int32(id), base, 0)
            }
            return SIMD3(velocity[3], velocity[4], velocity[5])
        }

        // Ground contacts per foot: normal force, and the geoms touching.
        let footCount = topology.footBodies.count
        var force = [Double](repeating: 0, count: footCount)
        var touching = [Set<Int>](repeating: [], count: footCount)
        var contactForce = [Double](repeating: 0, count: 6)
        for (i, contact) in data.contacts.enumerated() {
            guard let (foot, geom) = instance.supportingFoot(contact) else { continue }
            contactForce.withUnsafeMutableBufferPointer { c in
                guard let base = c.baseAddress else { return }
                mj_contactForce(model.pointer, data.pointer, Int32(i), base)
            }
            force[foot] += max(0, contactForce[0])
            touching[foot].insert(geom)
        }
        let feet = (0..<footCount).map { foot -> GaitFootSample in
            let body = topology.footBodies[foot]
            let position = SIMD3(d.pointee.xpos[3 * body], d.pointee.xpos[3 * body + 1], d.pointee.xpos[3 * body + 2])
            let sole = footGeoms[foot].map { geom in
                let p = d.pointee.geom_xpos + 3 * geom
                return p[2] - instance.groundHeight(x: p[0], y: p[1])
            }.min() ?? (position.z - instance.groundHeight(x: position.x, y: position.y))
            var slip = 0.0
            for geom in touching[foot] {
                let v = objectVelocity(mjOBJ_GEOM, geom)
                slip += (v.x * v.x + v.y * v.y).squareRoot()
            }
            if !touching[foot].isEmpty { slip /= Double(touching[foot].count) }
            return GaitFootSample(normalForce: force[foot], position: position, velocity: objectVelocity(mjOBJ_BODY, body),
                                  soleHeight: sole, contactSlipSpeed: slip)
        }

        // The root's rotation, read in place: copying `mjData` would put hundreds of kilobytes on the stack.
        let r = d.pointee.xmat + 9 * topology.rootBody
        func toWorld(_ v: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(r[0] * v.x + r[1] * v.y + r[2] * v.z, r[3] * v.x + r[4] * v.y + r[5] * v.z,
                  r[6] * v.x + r[7] * v.y + r[8] * v.z)
        }
        let forwardWorld = toWorld(topology.forwardAxis)
        var heading = SIMD2(forwardWorld.x, forwardWorld.y)
        let length = (heading * heading).sum().squareRoot()
        heading = length > 1e-6 ? heading / length : SIMD2(1, 0)
        let up = toWorld(topology.upAxis)
        let pitch = atan2(up.x * heading.x + up.y * heading.y, up.z)
        let roll = atan2(-up.x * heading.y + up.y * heading.x, up.z)

        let free = topology.freeBody
        let subtree = d.pointee.subtree_com + 3 * free
        let com = SIMD3(subtree[0], subtree[1], subtree[2])
        var power = 0.0
        var torques: [Double] = []
        torques.reserveCapacity(topology.actuatedJoints.count)
        for joint in topology.actuatedJoints {
            let tau = d.pointee.actuator_force[joint.forceAddress]
            power += max(0, tau * d.pointee.qvel[joint.dofAddress])
            torques.append(tau)
        }
        func angle(_ joint: Flexion) -> Double { joint.sign * d.pointee.qpos[joint.qposAddress] }
        let limbAngles = limbs.map { j in
            GaitLimbAngles(leftShoulder: angle(j[0]), rightShoulder: angle(j[1]), leftHip: angle(j[2]), rightHip: angle(j[3]))
        }
        var frame = GaitFrame(time: time, feet: feet, centerOfMass: com, heading: heading,
                         headVelocity: objectVelocity(mjOBJ_BODY, headBody), trunkPitch: pitch, trunkRoll: roll,
                         positivePower: power, actions: Array(actions), torques: torques, limbs: limbAngles)
        frame.pelvis = instance.rootKinematics().position
        return frame
    }
}
