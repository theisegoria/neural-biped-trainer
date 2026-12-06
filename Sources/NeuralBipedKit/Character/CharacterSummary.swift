import Foundation

/// Facts derived from a `CharacterDescription` that the environment and trainer size themselves by.
public struct CharacterSummary: Codable, Sendable, Equatable {
    /// One entry of the action vector: the actuator, its joint, its target range and the standing-pose target.
    public struct ActuatedJoint: Codable, Sendable, Equatable {
        public var actuator: String
        public var joint: String
        public var range: CharacterDescription.Limits
        public var defaultAngle: Double
        public var kp: Double
    }

    /// Hinge joints (actuated or not).
    public var jointCount: Int
    /// Length of the action vector.
    public var actuatorCount: Int
    /// Total mass in kilograms.
    public var totalMass: Double
    /// The action vector's entries, in actuator order.
    public var actuatedJoints: [ActuatedJoint]
    /// Mirroring an action vector `a` gives `m[i] = mirrorSigns[i] * a[mirrorPermutation[i]]`. It is an involution.
    public var mirrorPermutation: [Int]
    public var mirrorSigns: [Float]
    /// Every foot contact geom, left foot first.
    public var footContactGeoms: [String]
    /// Suggested hidden-layer width: `4 * actuators + 64`, rounded up to a multiple of 64 and clamped to 128...1024.
    public var suggestedHiddenWidth: Int
    /// Suggested action scale, the fraction of each joint's half-range that an action of ±1 reaches from the default:
    /// `0.5 * sqrt(24 / actuators) * (75 kg / mass)^0.25`, clamped to 0.1...1. Larger characters explore more gently.
    public var suggestedActionScale: Double

    /// Derives the summary from a validated description.
    public init(_ character: CharacterDescription) {
        let jointsByName = Dictionary(character.joints.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        jointCount = character.hingeJoints.count
        actuatorCount = character.actuators.count
        totalMass = character.totalMass
        actuatedJoints = character.actuators.map { actuator in
            let joint = jointsByName[actuator.joint]
            return ActuatedJoint(actuator: actuator.name, joint: actuator.joint,
                                 range: actuator.controlRange ?? joint?.range ?? CharacterDescription.Limits(-1, 1),
                                 defaultAngle: joint?.defaultAngle ?? 0, kp: actuator.kp)
        }
        var partner: [String: String] = [:]
        for pair in character.roles.mirror.jointPairs {
            partner[pair.left] = pair.right
            partner[pair.right] = pair.left
        }
        let actuatorIndex = Dictionary(character.actuators.enumerated().map { ($1.joint, $0) },
                                       uniquingKeysWith: { first, _ in first })
        let flipped = Set(character.roles.mirror.signFlippedJoints)
        mirrorPermutation = character.actuators.enumerated().map { index, actuator in
            actuatorIndex[partner[actuator.joint] ?? actuator.joint] ?? index
        }
        mirrorSigns = character.actuators.map { flipped.contains($0.joint) ? -1 : 1 }
        footContactGeoms = character.roles.feet.flatMap(\.contactGeoms)
        let width = (4 * actuatorCount + 64 + 63) / 64 * 64
        suggestedHiddenWidth = min(1024, max(128, width))
        let n = Double(max(actuatorCount, 1)), mass = max(totalMass, 1e-3)
        suggestedActionScale = min(1, max(0.1, 0.5 * (24 / n).squareRoot() * Foundation.pow(75 / mass, 0.25)))
    }

    /// Mirrors an action (or any actuator-ordered) vector.
    public func mirror(_ values: [Float]) -> [Float] {
        precondition(values.count == actuatorCount, "vector length does not match the actuator count")
        return mirrorPermutation.indices.map { mirrorSigns[$0] * values[mirrorPermutation[$0]] }
    }
}

extension CharacterDescription {
    /// The derived facts for this character.
    public var summary: CharacterSummary { CharacterSummary(self) }
}
