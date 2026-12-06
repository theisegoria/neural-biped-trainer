import CMuJoCo
import Foundation

/// Two action dimensions that mirror each other (left and right joints of a `CharacterRoles.MirrorPair`).
public struct MirroredActionPair: Codable, Sendable, Equatable {
    public var left: Int
    public var right: Int
}

/// Every id and constant the environment needs, derived once from the compiled model and the roles, so the step path
/// does no name lookups.
struct CharacterTopology: Sendable {
    /// A hinge or slide joint, observed by position and velocity.
    struct ObservedJoint: Sendable {
        var qposAddress: Int
        var dofAddress: Int
        var limited: Bool
        var lower: Double
        var upper: Double
    }

    /// The joint a position actuator drives, and the range its target may span.
    struct ActuatedJoint: Sendable {
        var qposAddress: Int
        var dofAddress: Int
        var forceAddress: Int
        var defaultPosition: Double
        var lower: Double
        var upper: Double
    }

    var rootBody: Int
    /// The top body of the root's tree, which owns the free joint.
    var freeBody: Int
    var freeQposAddress: Int
    var freeDofAddress: Int
    var observedJoints: [ObservedJoint]
    var actuatedJoints: [ActuatedJoint]
    var footBodies: [Int]
    /// For each geom, the index of the foot it belongs to, or -1.
    var geomFoot: [Int]
    /// For each geom, whether it is part of the world (ground).
    var geomIsGround: [Bool]
    /// Collision geoms of the character (not the world), for placing it on the ground.
    var characterCollisionGeoms: [Int]
    /// Every body of the character's tree.
    var characterBodies: [Int]
    var mirroredActionPairs: [MirroredActionPair]
    var totalMass: Double
    var nominalHeight: Double
    var upAxis: SIMD3<Double>
    var forwardAxis: SIMD3<Double>

    init(model: MuJoCoModel, roles: CharacterRoles) throws {
        let m = model.pointer.pointee
        func fail(_ message: String, _ recovery: String? = nil) -> BipedError {
            BipedError("Unsupported character: \(message)", recovery: recovery)
        }

        guard roles.nominalHeight > 0, roles.nominalHeight.isFinite else { throw fail("nominalHeight must be positive.") }
        func unit(_ v: SIMD3<Double>, _ name: String) throws -> SIMD3<Double> {
            let length = (v * v).sum().squareRoot()
            guard length > 1e-9, length.isFinite else { throw fail("\(name) must be a non-zero vector.") }
            return v / length
        }
        upAxis = try unit(roles.upAxis, "upAxis")
        forwardAxis = try unit(roles.forwardAxis, "forwardAxis")
        nominalHeight = roles.nominalHeight

        rootBody = try model.requireID(of: .body, named: roles.rootBody)
        freeBody = Int(m.body_rootid[rootBody])
        let freeJoint = Int(m.body_jntadr[freeBody])
        guard freeBody > 0, freeJoint >= 0, m.jnt_type[freeJoint] == Int32(mjJNT_FREE.rawValue) else {
            throw fail("the root body \"\(roles.rootBody)\" is not part of a tree with a free joint at its top.",
                       "Give the character's top body a <freejoint/>.")
        }
        freeQposAddress = Int(m.jnt_qposadr[freeJoint])
        freeDofAddress = Int(m.jnt_dofadr[freeJoint])

        var observed: [ObservedJoint] = []
        for joint in 0..<model.jointCount {
            let type = m.jnt_type[joint]
            if type == Int32(mjJNT_FREE.rawValue) { continue }
            guard type == Int32(mjJNT_HINGE.rawValue) || type == Int32(mjJNT_SLIDE.rawValue) else {
                throw fail("joint \"\(model.name(of: .joint, id: joint) ?? "#\(joint)")\" is a ball joint.",
                           "Model it as three hinges.")
            }
            observed.append(ObservedJoint(qposAddress: Int(m.jnt_qposadr[joint]), dofAddress: Int(m.jnt_dofadr[joint]),
                                          limited: m.jnt_limited[joint],
                                          lower: m.jnt_range[2 * joint], upper: m.jnt_range[2 * joint + 1]))
        }
        observedJoints = observed

        var actuated: [ActuatedJoint] = []
        var actuatorOfJoint: [Int: Int] = [:]
        for actuator in 0..<model.actuatorCount {
            let name = model.name(of: .actuator, id: actuator) ?? "#\(actuator)"
            guard m.actuator_trntype[actuator] == Int32(mjTRN_JOINT.rawValue) else {
                throw fail("actuator \"\(name)\" does not drive a joint.")
            }
            let joint = Int(m.actuator_trnid[2 * actuator])
            let type = m.jnt_type[joint]
            guard type == Int32(mjJNT_HINGE.rawValue) || type == Int32(mjJNT_SLIDE.rawValue) else {
                throw fail("actuator \"\(name)\" drives a joint that is not a hinge or slide.")
            }
            let kp = m.actuator_gainprm[Int(mjNGAIN) * actuator]
            guard m.actuator_gaintype[actuator] == Int32(mjGAIN_FIXED.rawValue),
                  m.actuator_biastype[actuator] == Int32(mjBIAS_AFFINE.rawValue),
                  kp > 0, m.actuator_biasprm[Int(mjNBIAS) * actuator + 1] == -kp else {
                throw fail("actuator \"\(name)\" is not a position servo.", "Use <position> actuators.")
            }
            var lower: Double, upper: Double
            if m.jnt_limited[joint] {
                lower = m.jnt_range[2 * joint]
                upper = m.jnt_range[2 * joint + 1]
            } else if m.actuator_ctrllimited[actuator] {
                lower = m.actuator_ctrlrange[2 * actuator]
                upper = m.actuator_ctrlrange[2 * actuator + 1]
            } else {
                throw fail("actuator \"\(name)\" drives an unlimited joint and has no control range.")
            }
            if m.actuator_ctrllimited[actuator] {
                lower = max(lower, m.actuator_ctrlrange[2 * actuator])
                upper = min(upper, m.actuator_ctrlrange[2 * actuator + 1])
            }
            let qposAddress = Int(m.jnt_qposadr[joint])
            let home = min(max(m.qpos0[qposAddress], lower), upper)
            guard upper > lower else { throw fail("actuator \"\(name)\" has an empty target range.") }
            actuatorOfJoint[joint] = actuator
            actuated.append(ActuatedJoint(qposAddress: qposAddress, dofAddress: Int(m.jnt_dofadr[joint]),
                                          forceAddress: Int(m.actuator_outadr[actuator]),
                                          defaultPosition: home, lower: lower, upper: upper))
        }
        guard !actuated.isEmpty else { throw fail("the model has no actuators.") }
        actuatedJoints = actuated

        guard !roles.footBodies.isEmpty else { throw fail("no foot bodies were given.") }
        footBodies = try roles.footBodies.map { try model.requireID(of: .body, named: $0) }
        var geomFoot = [Int](repeating: -1, count: model.geomCount)
        var geomIsGround = [Bool](repeating: false, count: model.geomCount)
        var characterGeoms: [Int] = []
        for geom in 0..<model.geomCount {
            let body = Int(m.geom_bodyid[geom])
            let collides = m.geom_contype[geom] != 0 || m.geom_conaffinity[geom] != 0
            if body == 0 {
                geomIsGround[geom] = true
                continue
            }
            guard collides else { continue }
            if Int(m.body_rootid[body]) == freeBody { characterGeoms.append(geom) }
            // Walk up from the geom's body; the first foot reached owns it.
            var ancestor = body
            while ancestor > 0 {
                if let foot = footBodies.firstIndex(of: ancestor) {
                    geomFoot[geom] = foot
                    break
                }
                ancestor = Int(m.body_parentid[ancestor])
            }
        }
        for (index, foot) in footBodies.enumerated() where !geomFoot.contains(index) {
            throw fail("foot \"\(model.name(of: .body, id: foot) ?? "#\(foot)")\" has no collision geoms.")
        }
        self.geomFoot = geomFoot
        self.geomIsGround = geomIsGround
        characterCollisionGeoms = characterGeoms
        let top = freeBody
        characterBodies = (1..<model.bodyCount).filter { Int(m.body_rootid[$0]) == top }

        mirroredActionPairs = try roles.mirrorPairs.map { pair in
            func action(_ jointName: String) throws -> Int {
                let joint = try model.requireID(of: .joint, named: jointName)
                guard let actuator = actuatorOfJoint[joint] else {
                    throw fail("mirror joint \"\(jointName)\" has no actuator.")
                }
                return actuator
            }
            return MirroredActionPair(left: try action(pair.left), right: try action(pair.right))
        }

        totalMass = m.body_subtreemass[freeBody]
    }
}
