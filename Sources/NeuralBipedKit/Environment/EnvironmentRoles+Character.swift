import CMuJoCo
import Foundation

/// The learner's mirror maps (named apart from `CharacterDescription.MirrorSymmetry`, which the extension below
/// would otherwise find first).
private typealias TrainingMirror = MirrorSymmetry

/// Mirror maps for a `BipedVectorEnvironment`'s observations and actions, derived from a character description and
/// the model compiled from it.
public struct EnvironmentMirror: Sendable, Equatable {
    public var symmetry: MirrorSymmetry
    /// Joints whose mirrored observation is only approximate, because the partner's range is not the mirror image
    /// of the joint's (positions are observed normalised to their range).
    public var approximateJoints: [String]
}

extension CharacterRoles {
    /// The environment's roles for a character. This is the single place they are derived, so training and
    /// evaluation observe the character the same way:
    /// - the root (the body whose frame observations, rewards and termination use) is the description's up-reference
    ///   body, and the up axis is the up reference's axis in that body's frame;
    /// - the nominal height is that body's standing height: `standingRootHeight` plus its height above the
    ///   description's root body at the default pose;
    /// - forward is `lateral × up` in world coordinates, flipped if needed so the feet's contact geoms lie mostly
    ///   ahead of the foot bodies (toes point forward), expressed in the root's frame; without a usable lateral axis
    ///   it is the root frame's x axis;
    /// - the feet are the description's foot bodies, and the mirror pairs are its joint pairs whose joints are both
    ///   actuated.
    public init(character: CharacterDescription) throws {
        let frames = CharacterGeometry.worldRotations(bodies: character.bodies)
        let positions = CharacterDescription.worldPositions(bodies: character.bodies, frames: frames)
        let roles = character.roles
        guard let upRotation = frames[roles.up.body], let upPosition = positions[roles.up.body],
              let basePosition = positions[roles.rootBody] else {
            throw BipedError("The up-reference body \"\(roles.up.body)\" or the root body \"\(roles.rootBody)\" has no resolvable pose.",
                             recovery: "Check the character's body hierarchy.")
        }
        let toRoot = CharacterDescription.conjugate(upRotation)
        let upAxis = CharacterGeometry.normalized(roles.up.axis)
        let upWorld = CharacterGeometry.normalized(CharacterGeometry.rotate(upAxis, by: upRotation))

        var forwardRoot = SIMD3<Double>(1, 0, 0)
        let lateral = CharacterGeometry.normalized(roles.mirror.lateralAxis)
        var forwardWorld = CharacterGeometry.cross(lateral, upWorld)
        if (forwardWorld * forwardWorld).sum() > 1e-6 {
            forwardWorld = CharacterGeometry.normalized(forwardWorld)
            if character.footLead(along: forwardWorld, frames: frames, positions: positions) < 0 { forwardWorld = -forwardWorld }
            forwardRoot = CharacterGeometry.normalized(CharacterGeometry.rotate(forwardWorld, by: toRoot))
        }

        let actuated = Set(character.actuators.map(\.joint))
        let pairs = roles.mirror.jointPairs
            .filter { actuated.contains($0.left) && actuated.contains($0.right) }
            .map { MirrorPair(left: $0.left, right: $0.right) }
        self.init(rootBody: roles.up.body, footBodies: roles.feet.map(\.body), mirrorPairs: pairs,
                  nominalHeight: roles.standingRootHeight + (upPosition.z - basePosition.z), upAxis: upAxis,
                  forwardAxis: forwardRoot, upReferenceBody: roles.up.body, upReferenceAxis: upAxis)
    }
}

extension CharacterDescription {
    /// Mirror maps for observations and actions of an environment built from `model` (compiled from this
    /// description by `MJCFBuilder`) with `CharacterRoles(character:)`. Returns nil when the character declares no
    /// mirror pairs. Throws when the reflection cannot be written as a signed permutation of the observation, which
    /// needs the mirror's lateral axis to be one of the root frame's axes.
    public func environmentMirror(model: MuJoCoModel, gaitClock: Bool = false, terrainSensing: Bool = false) throws -> EnvironmentMirror? {
        guard !roles.mirror.jointPairs.isEmpty else { return nil }
        let frames = CharacterGeometry.worldRotations(bodies: bodies)
        guard let rootRotation = frames[roles.up.body] else {
            throw BipedError("The up-reference body \"\(roles.up.body)\" has no resolvable orientation.")
        }
        let lateralRoot = CharacterGeometry.normalized(
            CharacterGeometry.rotate(roles.mirror.lateralAxis, by: Self.conjugate(rootRotation)))
        let magnitudes = [abs(lateralRoot.x), abs(lateralRoot.y), abs(lateralRoot.z)]
        guard let k = magnitudes.indices.max(by: { magnitudes[$0] < magnitudes[$1] }), magnitudes[k] > 0.999 else {
            throw BipedError("Mirror symmetry is off: the lateral axis is not aligned with an axis of the root body's frame.",
                             recovery: "Orient the root body so the left–right axis is one of its x, y or z axes.")
        }

        var partner: [String: String] = [:]
        for pair in roles.mirror.jointPairs {
            partner[pair.left] = pair.right
            partner[pair.right] = pair.left
        }
        let flipped = Set(roles.mirror.signFlippedJoints)
        let m = model.pointer.pointee

        // Observed joints: every non-free joint, in model order (as `CharacterTopology` lists them).
        var jointNames: [String] = []
        var ranges: [String: (Double, Double, Bool)] = [:]
        for joint in 0..<model.jointCount where m.jnt_type[joint] != Int32(mjJNT_FREE.rawValue) {
            let name = model.name(of: .joint, id: joint) ?? "#\(joint)"
            jointNames.append(name)
            ranges[name] = (m.jnt_range[2 * joint], m.jnt_range[2 * joint + 1], m.jnt_limited[joint])
        }
        let jointIndex = Dictionary(jointNames.enumerated().map { ($1, $0) }, uniquingKeysWith: { first, _ in first })
        var approximate: [String] = []
        let jointMap: [(Int, Float)] = jointNames.enumerated().map { index, name in
            let mate = partner[name] ?? name
            let sign: Float = flipped.contains(name) ? -1 : 1
            if let a = ranges[name], let b = ranges[mate], a.2 || b.2 {
                let expected = sign < 0 ? (-a.1, -a.0) : (a.0, a.1)
                if abs(expected.0 - b.0) > 1e-6 || abs(expected.1 - b.1) > 1e-6 { approximate.append(name) }
            }
            return (jointIndex[mate] ?? index, sign)
        }

        // Actions: one per actuator, in model order.
        var actuatorJoint: [String] = []
        for actuator in 0..<model.actuatorCount {
            let joint = Int(m.actuator_trnid[2 * actuator])
            actuatorJoint.append(model.name(of: .joint, id: joint) ?? "#\(joint)")
        }
        let actuatorOf = Dictionary(actuatorJoint.enumerated().map { ($1, $0) }, uniquingKeysWith: { first, _ in first })
        let actionMap: [(Int, Float)] = actuatorJoint.enumerated().map { index, joint in
            (actuatorOf[partner[joint] ?? joint] ?? index, flipped.contains(joint) ? -1 : 1)
        }

        // Feet swap when they are a mirrored body pair.
        let feet = roles.feet.map(\.body)
        var bodyPartner: [String: String] = [:]
        for pair in roles.mirror.bodyPairs {
            bodyPartner[pair.left] = pair.right
            bodyPartner[pair.right] = pair.left
        }
        let footMap = feet.enumerated().map { index, foot in feet.firstIndex(of: bodyPartner[foot] ?? foot) ?? index }

        let layout = ObservationLayout(jointCount: jointNames.count, actionCount: actuatorJoint.count,
                                       footCount: feet.count, gaitClock: gaitClock, terrainSensing: terrainSensing)
        var indices = Array(0..<layout.count)
        var signs = [Float](repeating: 1, count: layout.count)
        func polar(_ field: ObservationLayout.Field) {
            signs[layout.range(of: field).lowerBound + k] = -1
        }
        polar(.projectedGravity)
        polar(.rootLinearVelocity)
        let angular = layout.range(of: .rootAngularVelocity)
        for axis in 0..<3 where axis != k { signs[angular.lowerBound + axis] = -1 }
        for field in [ObservationLayout.Field.jointPositions, .jointVelocities] {
            let start = layout.range(of: field).lowerBound
            for (i, entry) in jointMap.enumerated() {
                indices[start + i] = start + entry.0
                signs[start + i] = entry.1
            }
        }
        let previous = layout.range(of: .previousAction).lowerBound
        for (i, entry) in actionMap.enumerated() {
            indices[previous + i] = previous + entry.0
            signs[previous + i] = entry.1
        }
        let command = layout.range(of: .command).lowerBound
        signs[command + 1] = -1 // lateral velocity
        signs[command + 2] = -1 // yaw rate
        let footStart = layout.range(of: .footContacts).lowerBound
        let clock = layout.range(of: .gaitClock)
        for (i, j) in footMap.enumerated() {
            indices[footStart + i] = footStart + j
            // Both phase components travel with the foot, just like its contact.
            if !clock.isEmpty {
                indices[clock.lowerBound + 2 * i] = clock.lowerBound + 2 * j
                indices[clock.lowerBound + 2 * i + 1] = clock.lowerBound + 2 * j + 1
            }
        }

        let grid = layout.range(of: .terrainHeights)
        for pair in layout.footMirrorPairs where grid.contains(pair.left) {
            indices[pair.left] = pair.right
            indices[pair.right] = pair.left
        }

        guard Set(indices).count == indices.count, Set(actionMap.map(\.0)).count == actionMap.count else {
            throw BipedError("Mirror symmetry is off: the mirror pairs do not form a one-to-one map.",
                             recovery: "Check that every joint appears in at most one mirror pair.")
        }
        let symmetry = TrainingMirror(observation: SignedPermutation(indices: indices, signs: signs),
                                      action: SignedPermutation(indices: actionMap.map(\.0), signs: actionMap.map(\.1)))
        return EnvironmentMirror(symmetry: symmetry, approximateJoints: approximate)
    }

    /// How far the feet's contact geoms lie along `axis` from their foot bodies, summed, at the default pose.
    fileprivate func footLead(along axis: SIMD3<Double>, frames: [String: SIMD4<Double>],
                              positions: [String: SIMD3<Double>]) -> Double {
        let geomsByName = Dictionary(geoms.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        var lead = 0.0
        for foot in roles.feet {
            guard let anchor = positions[foot.body] else { continue }
            for name in foot.contactGeoms {
                guard let geom = geomsByName[name], let origin = positions[geom.body], let frame = frames[geom.body] else {
                    continue
                }
                let local: SIMD3<Double>
                switch geom.shape {
                case let .sphere(_, center): local = center
                case let .box(_, center, _): local = center
                case let .capsule(_, from, to): local = (from + to) / 2
                }
                let world = origin + CharacterGeometry.rotate(local, by: frame)
                lead += ((world - anchor) * axis).sum()
            }
        }
        return lead
    }

    /// Each body's world position at the default pose (joint angles zero).
    static func worldPositions(bodies: [Body], frames: [String: SIMD4<Double>]) -> [String: SIMD3<Double>] {
        let byName = Dictionary(bodies.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        var result: [String: SIMD3<Double>] = [:]
        func resolve(_ name: String, depth: Int) -> SIMD3<Double>? {
            if let known = result[name] { return known }
            guard depth <= bodies.count, let body = byName[name] else { return nil }
            let world: SIMD3<Double>
            if let parent = body.parent {
                guard let origin = resolve(parent, depth: depth + 1), let frame = frames[parent] else { return nil }
                world = origin + CharacterGeometry.rotate(body.position, by: frame)
            } else {
                world = body.position
            }
            result[name] = world
            return world
        }
        for body in bodies { _ = resolve(body.name, depth: 0) }
        return result
    }

    fileprivate static func conjugate(_ q: SIMD4<Double>) -> SIMD4<Double> { SIMD4(q[0], -q[1], -q[2], -q[3]) }
}
