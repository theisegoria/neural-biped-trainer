import Foundation

extension CharacterDescription {
    /// Semantic facts about a character that rewards, observations, termination and curricula are derived from.
    public struct Roles: Codable, Sendable, Equatable {
        /// The body carrying the free joint.
        public var rootBody: String
        /// The two feet; their contact geoms define foot contact.
        public var feet: [Foot]
        /// The body and body-frame axis whose world alignment with +z measures uprightness.
        public var up: UpReference
        /// The root body's height above flat ground when standing in the default pose, in metres.
        public var standingRootHeight: Double
        public var mirror: MirrorSymmetry
        /// Named sets of joints a curriculum may lock or release together.
        public var groups: [JointGroup]

        public init(rootBody: String, feet: [Foot], up: UpReference, standingRootHeight: Double,
                    mirror: MirrorSymmetry, groups: [JointGroup] = []) {
            self.rootBody = rootBody
            self.feet = feet
            self.up = up
            self.standingRootHeight = standingRootHeight
            self.mirror = mirror
            self.groups = groups
        }
    }

    /// A foot: the body that bears weight and the geoms (on it or on bodies below it) that count as ground contact.
    public struct Foot: Codable, Sendable, Equatable {
        public var body: String
        public var contactGeoms: [String]

        public init(body: String, contactGeoms: [String]) {
            self.body = body
            self.contactGeoms = contactGeoms
        }
    }

    /// The body and the axis in its frame that points up when the character stands upright.
    public struct UpReference: Codable, Sendable, Equatable {
        public var body: String
        public var axis: SIMD3<Double>

        public init(body: String, axis: SIMD3<Double> = SIMD3(0, 0, 1)) {
            self.body = body
            self.axis = axis
        }
    }

    /// A left and a right element that mirror each other.
    public struct MirrorPair: Codable, Sendable, Equatable {
        public var left: String
        public var right: String

        public init(left: String, right: String) {
            self.left = left
            self.right = right
        }
    }

    /// Left/right symmetry. The mirror is a reflection across the plane through the root whose normal is
    /// `lateralAxis` (in world coordinates at the default pose). Unpaired joints mirror onto themselves.
    public struct MirrorSymmetry: Codable, Sendable, Equatable {
        public var lateralAxis: SIMD3<Double>
        public var bodyPairs: [MirrorPair]
        public var jointPairs: [MirrorPair]
        /// Joints whose angle changes sign under mirroring (both members of a pair, or an unpaired joint).
        public var signFlippedJoints: [String]

        public init(lateralAxis: SIMD3<Double>, bodyPairs: [MirrorPair], jointPairs: [MirrorPair],
                    signFlippedJoints: [String]) {
            self.lateralAxis = lateralAxis
            self.bodyPairs = bodyPairs
            self.jointPairs = jointPairs
            self.signFlippedJoints = signFlippedJoints
        }

        /// The joints whose angle flips sign under this reflection, derived from the joints' world axes at the
        /// default pose: a joint flips when its partner's axis equals the reflected axis rather than its negation.
        /// Description builders call this to fill `signFlippedJoints`; validation checks the declared list against it.
        public static func signFlippedJoints(bodies: [Body], joints: [Joint], jointPairs: [MirrorPair],
                                             lateralAxis: SIMD3<Double>) -> [String] {
            let frames = CharacterGeometry.worldRotations(bodies: bodies)
            let byName = Dictionary(joints.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
            var partner: [String: String] = [:]
            for pair in jointPairs {
                partner[pair.left] = pair.right
                partner[pair.right] = pair.left
            }
            return joints.filter { joint in
                guard joint.kind == .hinge, let mate = byName[partner[joint.name] ?? joint.name] else { return false }
                return CharacterGeometry.mirrorAlignment(joint, mate, frames: frames, lateralAxis: lateralAxis) > 0
            }.map(\.name)
        }
    }

    /// A named set of joints, such as "hands" or "spine".
    public struct JointGroup: Codable, Sendable, Equatable {
        public var name: String
        public var joints: [String]

        public init(name: String, joints: [String]) {
            self.name = name
            self.joints = joints
        }
    }
}

/// Small rigid-body helpers shared by validation and mirror inference.
enum CharacterGeometry {
    /// Rotates `v` by the unit quaternion `q = (w, x, y, z)`.
    static func rotate(_ v: SIMD3<Double>, by q: SIMD4<Double>) -> SIMD3<Double> {
        let vector = SIMD3(q[1], q[2], q[3])
        let t = 2 * cross(vector, v)
        return v + q[0] * t + cross(vector, t)
    }

    /// The Hamilton product `a * b` of quaternions in `(w, x, y, z)` order.
    static func multiply(_ a: SIMD4<Double>, _ b: SIMD4<Double>) -> SIMD4<Double> {
        SIMD4(a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
              a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
              a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
              a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])
    }

    static func cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
    }

    static func normalized(_ v: SIMD3<Double>) -> SIMD3<Double> {
        let length = (v * v).sum().squareRoot()
        return length > 0 ? v / length : v
    }

    /// Each body's world orientation at the default pose (joint angles zero), keyed by name. Bodies whose parent
    /// chain is broken or cyclic are left out.
    static func worldRotations(bodies: [CharacterDescription.Body]) -> [String: SIMD4<Double>] {
        let byName = Dictionary(bodies.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        var result: [String: SIMD4<Double>] = [:]
        func resolve(_ name: String, depth: Int) -> SIMD4<Double>? {
            if let known = result[name] { return known }
            guard depth <= bodies.count, let body = byName[name] else { return nil }
            let local = body.orientation / (body.orientation * body.orientation).sum().squareRoot()
            let world: SIMD4<Double>
            if let parent = body.parent {
                guard let parentWorld = resolve(parent, depth: depth + 1) else { return nil }
                world = multiply(parentWorld, local)
            } else {
                world = local
            }
            result[name] = world
            return world
        }
        for body in bodies { _ = resolve(body.name, depth: 0) }
        return result
    }

    /// `dot(reflect(axis(a)), axis(b))` in world coordinates: +1 when `b` turns like the reflection of `a` with the
    /// angle negated (sign flips), -1 when it turns the same way with the angle kept, anything else when the two axes
    /// are not mirror images.
    static func mirrorAlignment(_ a: CharacterDescription.Joint, _ b: CharacterDescription.Joint,
                                frames: [String: SIMD4<Double>], lateralAxis: SIMD3<Double>) -> Double {
        guard let fa = frames[a.body], let fb = frames[b.body] else { return 0 }
        let n = normalized(lateralAxis)
        let wa = normalized(rotate(a.axis, by: fa)), wb = normalized(rotate(b.axis, by: fb))
        let reflected = wa - 2 * (wa * n).sum() * n
        return (reflected * wb).sum()
    }
}
