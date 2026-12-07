import Foundation

/// How `CharacterDescription.humanoid(_:)` builds its humanoid: size, mass, articulation and build.
public struct HumanoidOptions: Codable, Sendable, Equatable {
    /// How the trunk is articulated.
    public enum Spine: String, Codable, Sendable {
        /// One 3-DOF joint between the pelvis and a single torso.
        case single
        /// A 3-DOF lumbar joint (pelvis to abdomen) and a 3-DOF thoracic joint (abdomen to thorax).
        case lumbarThoracic
    }

    /// How the hands are articulated.
    public enum Hands: String, Codable, Sendable {
        /// Each hand is one rigid body moved by the wrist.
        case mitten
        /// Four fingers with flexion at three joints and abduction at the knuckle, and a four-joint thumb.
        case fingers
    }

    /// The foot's contact shapes.
    public enum Foot: String, Codable, Sendable {
        /// A heel box and a forefoot box (and a toe box): flat, with edges the foot tips over.
        case boxes
        /// A heel capsule, a ball-of-foot capsule across the metatarsal heads and a toe-pad capsule, so the
        /// centre of pressure rolls from heel to toe as the shank rotates over the foot.
        case rounded
    }

    /// Contact parameters between the body and the world.
    public enum ContactModel: String, Codable, Sendable {
        /// Sliding friction 1, MuJoCo's soft-contact time constant and a stiff impedance; feet slide-only (condim 3).
        case reference
        /// A shoe on a hard floor: sliding friction 0.9, torsional and rolling friction on the feet (condim 6), a
        /// slightly softer and progressive impedance. Pair it with an elliptic cone (`SimulationOptions.realistic`).
        case shoe
    }

    /// How joint limits and passive joint properties behave.
    public enum JointModel: String, Codable, Sendable {
        /// MuJoCo's stiff default limits; knees and elbows straighten 3° past zero.
        case reference
        /// Soft, progressive limits that engage inside the range (ligament-like), no knee hyperextension, and a
        /// passive spring at the toes.
        case physiological
    }

    /// Where the servo damping is written.
    public enum ServoDamping: String, Codable, Sendable {
        /// All of it as passive joint damping, which MuJoCo's Euler integrator treats implicitly. The damping then
        /// caps a saturated joint's speed at force limit / damping (about 5.6 rad/s at the hip).
        case passive
        /// A small passive joint damping (a tenth) and the rest as the servo's velocity gain, inside its force limit,
        /// so a saturated servo is not speed-capped by damping. Needs an integrator that treats actuator velocity
        /// gains implicitly (`implicitfast` or `implicit`): under Euler the explicit gain is unstable at 120, 240 and
        /// 500 Hz.
        case actuator
    }

    /// Per-region multipliers on the anthropometric table, for builds that depart from the average adult.
    /// Lengths scale a region's segment lengths; masses scale its mass before every segment is renormalised so
    /// the body still weighs `mass`. Segment radii follow `sqrt(mass scale / length scale)`, so density is kept.
    public struct Build: Codable, Sendable, Equatable {
        public var legLength: Double
        public var armLength: Double
        public var trunkLength: Double
        public var legMass: Double
        public var armMass: Double
        public var trunkMass: Double
        public var headMass: Double

        public init(legLength: Double = 1, armLength: Double = 1, trunkLength: Double = 1, legMass: Double = 1,
                    armMass: Double = 1, trunkMass: Double = 1, headMass: Double = 1) {
            self.legLength = legLength
            self.armLength = armLength
            self.trunkLength = trunkLength
            self.legMass = legMass
            self.armMass = armMass
            self.trunkMass = trunkMass
            self.headMass = headMass
        }

        /// The anthropometric average.
        public static let average = Build()
        /// A heavy, long-armed build: arms 15% longer and 30% heavier, a 25% heavier trunk.
        public static let heavyLongArmed = Build(armLength: 1.15, armMass: 1.3, trunkMass: 1.25)
    }

    /// Standing height of the average build, in metres (vertex above the sole). Region length scales change the
    /// actual height.
    public var height: Double
    /// Total mass in kilograms; the segment masses sum to it.
    public var mass: Double
    public var spine: Spine
    /// Whether each foot carries a toe body on a 1-DOF metatarsophalangeal hinge.
    public var toes: Bool
    public var hands: Hands
    public var build: Build
    public var foot: Foot
    public var contactModel: ContactModel
    /// Whether limbs collide with the trunk and with each other. Parent–child pairs and pairs that touch at rest
    /// are excluded.
    public var selfCollision: Bool
    public var joints: JointModel
    public var servoDamping: ServoDamping

    public init(height: Double = 1.75, mass: Double = 75, spine: Spine = .lumbarThoracic, toes: Bool = true,
                hands: Hands = .mitten, build: Build = .average, foot: Foot = .boxes,
                contactModel: ContactModel = .reference, selfCollision: Bool = false, joints: JointModel = .reference,
                servoDamping: ServoDamping = .passive) {
        self.height = height
        self.mass = mass
        self.spine = spine
        self.toes = toes
        self.hands = hands
        self.build = build
        self.foot = foot
        self.contactModel = contactModel
        self.selfCollision = selfCollision
        self.joints = joints
        self.servoDamping = servoDamping
    }

    private enum CodingKeys: String, CodingKey {
        case height, mass, spine, toes, hands, build, foot, contactModel, selfCollision, joints, servoDamping
    }

    /// Decodes options; fields added after the first release fall back to the standard humanoid's values.
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(height: try c.decode(Double.self, forKey: .height), mass: try c.decode(Double.self, forKey: .mass),
                  spine: try c.decode(Spine.self, forKey: .spine), toes: try c.decode(Bool.self, forKey: .toes),
                  hands: try c.decode(Hands.self, forKey: .hands), build: try c.decode(Build.self, forKey: .build),
                  foot: try c.decodeIfPresent(Foot.self, forKey: .foot) ?? .boxes,
                  contactModel: try c.decodeIfPresent(ContactModel.self, forKey: .contactModel) ?? .reference,
                  selfCollision: try c.decodeIfPresent(Bool.self, forKey: .selfCollision) ?? false,
                  joints: try c.decodeIfPresent(JointModel.self, forKey: .joints) ?? .reference,
                  servoDamping: try c.decodeIfPresent(ServoDamping.self, forKey: .servoDamping) ?? .passive)
    }

    /// Whether every physical-realism option is at its reference value.
    var hasReferencePhysics: Bool {
        foot == .boxes && contactModel == .reference && !selfCollision && joints == .reference
            && servoDamping == .passive
    }

    /// The locomotion humanoid: 1.75 m, 75 kg, lumbar and thoracic spine, toes and mitten hands (37 hinges).
    public static let standard = HumanoidOptions()
    /// The smallest articulation: one spine joint, no toes, mitten hands (32 hinges).
    public static let minimal = HumanoidOptions(spine: .single, toes: false)
    /// The high-DOF humanoid: the standard one with articulated fingers (77 hinges).
    public static let fingered = HumanoidOptions(hands: .fingers)
    /// A heavy, long-armed variant for the test zoo: 1.80 m, 105 kg.
    public static let heavyLongArmed = HumanoidOptions(height: 1.80, mass: 105, build: .heavyLongArmed)
    /// The standard humanoid with every physical-realism option on: rounded rolling feet, shoe-on-floor contact,
    /// self-collision, physiological joints and servo damping in the actuators. Simulate it with
    /// `SimulationOptions.realistic`.
    public static let realistic = HumanoidOptions(foot: .rounded, contactModel: .shoe, selfCollision: true,
                                                  joints: .physiological, servoDamping: .actuator)
}
