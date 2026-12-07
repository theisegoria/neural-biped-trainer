import Foundation

/// A skeleton-agnostic description of an articulated biped: a tree of bodies with joints, collision geoms,
/// position actuators and the semantic roles the trainer relies on. It is validated whenever it is created or decoded.
///
/// Conventions: lengths in metres, masses in kilograms, angles in radians, quaternions as `(w, x, y, z)`.
/// Positions and orientations are relative to the parent body; the root body's are relative to the world.
public struct CharacterDescription: Codable, Sendable, Equatable {
    /// The character's name, used as the MuJoCo model name.
    public let name: String
    /// Every body, in the order children are emitted under their parent. Exactly one has no parent: the root.
    public let bodies: [Body]
    /// Every joint. Joints on the same body are emitted in this order.
    public let joints: [Joint]
    /// Every collision or mass-carrying geom. Geoms on the same body are emitted in this order.
    public let geoms: [Geom]
    /// Named reference points attached to bodies (sole probes, for example).
    public let sites: [Site]
    /// Position-controlled actuators, in the order of the action vector.
    public let actuators: [Actuator]
    /// Contact parameters shared by every geom, including the ground.
    public let contact: ContactDefaults
    /// What the trainer needs to know about the character and must not guess.
    public let roles: Roles
    /// Body pairs whose geoms never collide with each other, on top of MuJoCo's own parent–child filter; `nil` or
    /// empty for none. Used with self-collision to drop pairs that touch at rest.
    public let contactExclusions: [BodyPair]?

    /// Creates a description and validates it, throwing a `BipedError` that names the first problem found.
    public init(name: String, bodies: [Body], joints: [Joint], geoms: [Geom], sites: [Site] = [],
                actuators: [Actuator], contact: ContactDefaults = ContactDefaults(), roles: Roles,
                contactExclusions: [BodyPair]? = nil) throws {
        self.name = name
        self.bodies = bodies
        self.joints = joints
        self.geoms = geoms
        self.sites = sites
        self.actuators = actuators
        self.contact = contact
        self.roles = roles
        self.contactExclusions = contactExclusions
        try CharacterValidator(self).validate()
    }

    private enum CodingKeys: String, CodingKey {
        case name, bodies, joints, geoms, sites, actuators, contact, roles, contactExclusions
    }

    /// Decodes a description and validates it like `init` does.
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(name: try c.decode(String.self, forKey: .name),
                      bodies: try c.decode([Body].self, forKey: .bodies),
                      joints: try c.decode([Joint].self, forKey: .joints),
                      geoms: try c.decode([Geom].self, forKey: .geoms),
                      sites: try c.decodeIfPresent([Site].self, forKey: .sites) ?? [],
                      actuators: try c.decode([Actuator].self, forKey: .actuators),
                      contact: try c.decodeIfPresent(ContactDefaults.self, forKey: .contact) ?? ContactDefaults(),
                      roles: try c.decode(Roles.self, forKey: .roles),
                      contactExclusions: try c.decodeIfPresent([BodyPair].self, forKey: .contactExclusions))
    }
}

// MARK: - Bodies, joints, geoms, sites, actuators

extension CharacterDescription {
    /// The identity rotation, `(w, x, y, z) = (1, 0, 0, 0)`.
    public static let identityRotation = SIMD4<Double>(1, 0, 0, 0)

    /// A rigid body. Its mass comes from an explicit `inertial`, or else from its geoms.
    public struct Body: Codable, Sendable, Equatable {
        public var name: String
        /// The parent body's name; `nil` only for the root body.
        public var parent: String?
        /// Position of the body frame in the parent frame.
        public var position: SIMD3<Double>
        /// Orientation of the body frame in the parent frame, `(w, x, y, z)`.
        public var orientation: SIMD4<Double>
        /// Explicit mass properties; when set, MuJoCo ignores the geoms' masses for this body.
        public var inertial: Inertial?

        public init(name: String, parent: String?, position: SIMD3<Double>,
                    orientation: SIMD4<Double> = CharacterDescription.identityRotation, inertial: Inertial? = nil) {
            self.name = name
            self.parent = parent
            self.position = position
            self.orientation = orientation
            self.inertial = inertial
        }
    }

    /// Explicit mass properties of a body: mass, centre of mass and principal moments along the body axes.
    public struct Inertial: Codable, Sendable, Equatable {
        public var mass: Double
        public var centerOfMass: SIMD3<Double>
        public var diagonalInertia: SIMD3<Double>

        public init(mass: Double, centerOfMass: SIMD3<Double> = .zero, diagonalInertia: SIMD3<Double>) {
            self.mass = mass
            self.centerOfMass = centerOfMass
            self.diagonalInertia = diagonalInertia
        }
    }

    /// The kinds of joint a character may use. A ball joint is written as three hinges on the same body.
    public enum JointKind: String, Codable, Sendable {
        /// Six degrees of freedom; only the root body may have one.
        case free
        /// One rotational degree of freedom about `axis`.
        case hinge
    }

    /// A lower and upper bound, in radians for joints and in control units for actuators.
    public struct Limits: Codable, Sendable, Equatable {
        public var lower: Double
        public var upper: Double

        public init(_ lower: Double, _ upper: Double) {
            self.lower = lower
            self.upper = upper
        }

        /// The midpoint of the range.
        public var center: Double { (lower + upper) / 2 }
    }

    /// A joint between a body and its parent.
    public struct Joint: Codable, Sendable, Equatable {
        public var name: String
        /// The body this joint moves relative to its parent.
        public var body: String
        public var kind: JointKind
        /// The hinge axis in the body frame (ignored for a free joint).
        public var axis: SIMD3<Double>
        /// The hinge's limits; required for hinges, `nil` for a free joint.
        public var range: Limits?
        public var damping: Double
        public var armature: Double
        public var stiffness: Double
        /// The joint angle of the standing pose, within `range`.
        public var defaultAngle: Double
        /// How the range limits feel: `nil` uses MuJoCo's stiff default limit.
        public var limitSoftness: LimitSoftness?

        public init(name: String, body: String, kind: JointKind = .hinge, axis: SIMD3<Double> = SIMD3(0, 0, 1),
                    range: Limits?, damping: Double = 0, armature: Double = 0, stiffness: Double = 0,
                    defaultAngle: Double = 0, limitSoftness: LimitSoftness? = nil) {
            self.name = name
            self.body = body
            self.kind = kind
            self.axis = axis
            self.range = range
            self.damping = damping
            self.armature = armature
            self.stiffness = stiffness
            self.defaultAngle = defaultAngle
            self.limitSoftness = limitSoftness
        }

        /// A free root joint with the given passive parameters.
        public static func free(name: String, body: String, damping: Double = 0, armature: Double = 0) -> Joint {
            Joint(name: name, body: body, kind: .free, axis: .zero, range: nil, damping: damping, armature: armature)
        }
    }

    /// A soft range limit, written as MuJoCo's joint `margin`, `solreflimit` and `solimplimit`.
    ///
    /// The limit constraint engages `margin` radians inside the range. Its impedance then rises from `solimp.x` at
    /// the margin to `solimp.y` once the joint has gone `solimp.z` radians past it, so the resisting torque grows
    /// faster than linearly toward the limit: a cushion, not a wall.
    public struct LimitSoftness: Codable, Sendable, Equatable {
        /// Radians inside the range at which the limit starts to act.
        public var margin: Double
        /// MuJoCo's solref for the limit: time constant and damping ratio.
        public var solref: SIMD2<Double>
        /// MuJoCo's solimp for the limit: dmin, dmax and width (radians).
        public var solimp: SIMD3<Double>

        public init(margin: Double, solref: SIMD2<Double>, solimp: SIMD3<Double>) {
            self.margin = margin
            self.solref = solref
            self.solimp = solimp
        }
    }

    /// Two bodies, by name, in no particular order.
    public struct BodyPair: Codable, Sendable, Equatable, Hashable {
        public var first: String
        public var second: String

        public init(_ first: String, _ second: String) {
            self.first = first
            self.second = second
        }
    }

    /// A geom's shape and placement in its body's frame.
    public enum Shape: Codable, Sendable, Equatable {
        case sphere(radius: Double, center: SIMD3<Double>)
        case box(halfExtents: SIMD3<Double>, center: SIMD3<Double>, orientation: SIMD4<Double>)
        /// A capsule of `radius` around the segment from `from` to `to`.
        case capsule(radius: Double, from: SIMD3<Double>, to: SIMD3<Double>)
    }

    /// How a geom contributes mass to its body.
    public enum MassSource: Codable, Sendable, Equatable {
        case mass(kilograms: Double)
        case density(kilogramsPerCubicMetre: Double)
    }

    /// A geom attached to a body. `collisionType` and `collisionAffinity` are MuJoCo's contype/conaffinity bitmasks;
    /// zero for both makes a geom that only carries mass.
    public struct Geom: Codable, Sendable, Equatable {
        public var name: String
        public var body: String
        public var shape: Shape
        public var massSource: MassSource
        /// Sliding, torsional and rolling friction; `nil` uses `ContactDefaults.friction`.
        public var friction: SIMD3<Double>?
        public var collisionType: Int
        public var collisionAffinity: Int
        /// Contact dimensionality for this geom (MuJoCo takes the larger of a pair's); `nil` uses
        /// `ContactDefaults.condim`. Use 6 for torsional and rolling friction.
        public var condim: Int?

        public init(name: String, body: String, shape: Shape, massSource: MassSource, friction: SIMD3<Double>? = nil,
                    collisionType: Int, collisionAffinity: Int, condim: Int? = nil) {
            self.name = name
            self.body = body
            self.shape = shape
            self.massSource = massSource
            self.friction = friction
            self.collisionType = collisionType
            self.collisionAffinity = collisionAffinity
            self.condim = condim
        }

        /// The geom's volume in cubic metres, as MuJoCo computes it.
        public var volume: Double {
            switch shape {
            case let .sphere(r, _): return 4.0 / 3.0 * .pi * r * r * r
            case let .box(h, _, _): return 8 * h.x * h.y * h.z
            case let .capsule(r, a, b):
                let d = b - a
                return .pi * r * r * (d * d).sum().squareRoot() + 4.0 / 3.0 * .pi * r * r * r
            }
        }

        /// The geom's mass in kilograms.
        public var mass: Double {
            switch massSource {
            case let .mass(kg): return kg
            case let .density(rho): return rho * volume
            }
        }
    }

    /// A named point on a body, for sensors and probes.
    public struct Site: Codable, Sendable, Equatable {
        public var name: String
        public var body: String
        public var position: SIMD3<Double>
        public var radius: Double

        public init(name: String, body: String, position: SIMD3<Double>, radius: Double) {
            self.name = name
            self.body = body
            self.position = position
            self.radius = radius
        }
    }

    /// A PD position servo on one hinge: torque `kp (target - q) - kd q'`, clamped to `forceLimit` when set.
    public struct Actuator: Codable, Sendable, Equatable {
        public var name: String
        public var joint: String
        public var kp: Double
        public var kd: Double
        /// Largest torque magnitude in newton metres; `nil` means unlimited.
        public var forceLimit: Double?
        /// The allowed target range; `nil` uses the joint's range.
        public var controlRange: Limits?

        public init(name: String, joint: String, kp: Double, kd: Double = 0, forceLimit: Double? = nil,
                    controlRange: Limits? = nil) {
            self.name = name
            self.joint = joint
            self.kp = kp
            self.kd = kd
            self.forceLimit = forceLimit
            self.controlRange = controlRange
        }
    }

    /// Contact parameters applied to every geom unless a geom overrides its friction.
    public struct ContactDefaults: Codable, Sendable, Equatable {
        /// MuJoCo contact dimensionality: 1, 3, 4 or 6.
        public var condim: Int
        public var friction: SIMD3<Double>
        /// MuJoCo's solref: time constant and damping ratio.
        public var solref: SIMD2<Double>
        /// MuJoCo's solimp: dmin, dmax and width.
        public var solimp: SIMD3<Double>

        public init(condim: Int = 3, friction: SIMD3<Double> = SIMD3(1, 0.005, 0.0001),
                    solref: SIMD2<Double> = SIMD2(0.02, 1), solimp: SIMD3<Double> = SIMD3(0.9, 0.95, 0.001)) {
            self.condim = condim
            self.friction = friction
            self.solref = solref
            self.solimp = solimp
        }
    }
}

// MARK: - Lookup

extension CharacterDescription {
    /// The root body (the one without a parent).
    public var rootBody: Body {
        bodies.first { $0.name == roles.rootBody } ?? bodies[0]
    }

    /// The hinge joints, in description order.
    public var hingeJoints: [Joint] { joints.filter { $0.kind == .hinge } }

    /// The joint with this name, if any.
    public func joint(named name: String) -> Joint? { joints.first { $0.name == name } }

    /// The bodies whose parent is `name`, in description order.
    public func children(of name: String) -> [Body] { bodies.filter { $0.parent == name } }

    /// `name` and every body below it.
    public func subtree(of name: String) -> Set<String> {
        var result: Set<String> = [name]
        var frontier = [name]
        while let next = frontier.popLast() {
            for child in children(of: next) where result.insert(child.name).inserted { frontier.append(child.name) }
        }
        return result
    }

    /// Total mass in kilograms, counting each body's explicit inertial or else its geoms.
    public var totalMass: Double {
        bodies.reduce(0) { total, body in total + bodyMass(body) }
    }

    /// The mass of one body: its explicit inertial mass, or else the sum of its geoms' masses.
    public func bodyMass(_ body: Body) -> Double {
        if let inertial = body.inertial { return inertial.mass }
        return geoms.filter { $0.body == body.name }.reduce(0) { $0 + $1.mass }
    }
}
