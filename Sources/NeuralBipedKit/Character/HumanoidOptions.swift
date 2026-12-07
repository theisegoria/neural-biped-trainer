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

    public init(height: Double = 1.75, mass: Double = 75, spine: Spine = .lumbarThoracic, toes: Bool = true,
                hands: Hands = .mitten, build: Build = .average) {
        self.height = height
        self.mass = mass
        self.spine = spine
        self.toes = toes
        self.hands = hands
        self.build = build
    }

    /// The locomotion humanoid: 1.75 m, 75 kg, lumbar and thoracic spine, toes and mitten hands (37 hinges).
    public static let standard = HumanoidOptions()
    /// The smallest articulation: one spine joint, no toes, mitten hands (32 hinges).
    public static let minimal = HumanoidOptions(spine: .single, toes: false)
    /// The high-DOF humanoid: the standard one with articulated fingers (77 hinges).
    public static let fingered = HumanoidOptions(hands: .fingers)
    /// A heavy, long-armed variant for the test zoo: 1.80 m, 105 kg.
    public static let heavyLongArmed = HumanoidOptions(height: 1.80, mass: 105, build: .heavyLongArmed)
}
