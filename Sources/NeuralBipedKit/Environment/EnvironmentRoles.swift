import Foundation

/// The few facts about a character the environment cannot derive from its compiled model. Everything else (joints,
/// ranges, actuators, contact geoms, masses) is read from the `mjModel`.
public struct CharacterRoles: Codable, Sendable, Equatable {
    /// One left/right joint pair, by joint name.
    public struct MirrorPair: Codable, Sendable, Equatable {
        public var left: String
        public var right: String
        public init(left: String, right: String) {
            self.left = left
            self.right = right
        }
    }

    /// The body whose frame the observation, rewards and termination use (usually the pelvis). It must belong to a
    /// tree whose top body has a free joint.
    public var rootBody: String
    /// The feet, by body name. A foot's contact geoms are the collision geoms of the body and its descendants (toes).
    public var footBodies: [String]
    /// Left/right joint pairs for mirror symmetry; may be empty.
    public var mirrorPairs: [MirrorPair]
    /// Height of the root body's origin above the ground when standing, in metres.
    public var nominalHeight: Double
    /// The root body's "up" direction in its own frame.
    public var upAxis: SIMD3<Double>
    /// The root body's "forward" direction in its own frame; commands are given relative to it.
    public var forwardAxis: SIMD3<Double>
    /// The body whose steadiness `RewardTerm.upperBodyStability` judges (the head or upper torso); nil uses the root.
    /// Map it from `CharacterDescription.Roles.up`.
    public var upReferenceBody: String?
    /// That body's up direction in its own frame; nil uses `upAxis` for the root and +z for any other body.
    public var upReferenceAxis: SIMD3<Double>?

    public init(rootBody: String, footBodies: [String], mirrorPairs: [MirrorPair] = [], nominalHeight: Double,
                upAxis: SIMD3<Double> = [0, 0, 1], forwardAxis: SIMD3<Double> = [1, 0, 0],
                upReferenceBody: String? = nil, upReferenceAxis: SIMD3<Double>? = nil) {
        self.rootBody = rootBody
        self.footBodies = footBodies
        self.mirrorPairs = mirrorPairs
        self.nominalHeight = nominalHeight
        self.upAxis = upAxis
        self.forwardAxis = forwardAxis
        self.upReferenceBody = upReferenceBody
        self.upReferenceAxis = upReferenceAxis
    }
}
