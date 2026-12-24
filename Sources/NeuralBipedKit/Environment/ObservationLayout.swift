import Foundation

/// Where each part of an observation lives. The parts tile the observation in order, with no gaps.
public struct ObservationLayout: Codable, Sendable, Equatable {
    /// The parts of an observation, in order.
    public enum Field: String, Codable, Sendable, CaseIterable {
        /// World "down" in the root frame (3).
        case projectedGravity
        /// Root linear velocity in the root frame, m/s (3).
        case rootLinearVelocity
        /// Root angular velocity in the root frame, rad/s (3).
        case rootAngularVelocity
        /// Root height above the ground minus the nominal height, metres (1).
        case rootHeight
        /// Each hinge and slide joint's position mapped to [-1, 1] across its range; unlimited joints raw (joints).
        case jointPositions
        /// Each hinge and slide joint's velocity times `jointVelocityScale` (joints).
        case jointVelocities
        /// The action chosen at the previous step (actions).
        case previousAction
        /// Commanded forward and lateral velocity (m/s) and yaw rate (rad/s), heading frame (3).
        case command
        /// 1 for each foot touching the ground, else 0 (feet).
        case footContacts
        /// For each foot, the sine and cosine of its gait-clock phase, feet in `CharacterRoles.footBodies` order with
        /// a half-cycle offset between two feet (2 × feet). Present only with `BipedEnvironmentConfiguration.gaitClock`.
        case gaitClock
        case terrainHeights

        /// The fields every observation has, in order. Optional fields (`optionalCases`) are left out so that a
        /// layout without them still lists exactly `allCases`.
        public static let allCases: [Field] = [
            .projectedGravity, .rootLinearVelocity, .rootAngularVelocity, .rootHeight, .jointPositions,
            .jointVelocities, .previousAction, .command, .footContacts,
        ]

        /// Fields that appear, after `allCases`, only when their option is on.
        public static let optionalCases: [Field] = [.gaitClock, .terrainHeights]
    }

    public struct Entry: Codable, Sendable, Equatable {
        public var field: Field
        public var range: Range<Int>
    }

    public let entries: [Entry]

    init(jointCount: Int, actionCount: Int, footCount: Int, gaitClock: Bool = false, terrainSensing: Bool = false) {
        var sizes: [(Field, Int)] = [
            (.projectedGravity, 3), (.rootLinearVelocity, 3), (.rootAngularVelocity, 3), (.rootHeight, 1),
            (.jointPositions, jointCount), (.jointVelocities, jointCount), (.previousAction, actionCount),
            (.command, 3), (.footContacts, footCount),
        ]
        if gaitClock { sizes.append((.gaitClock, 2 * footCount)) }
        if terrainSensing { sizes.append((.terrainHeights, BipedEnvironmentConfiguration.TerrainSensing.count)) }
        var start = 0
        entries = sizes.map { field, size in
            defer { start += size }
            return Entry(field: field, range: start..<(start + size))
        }
    }

    /// Total observation size.
    public var count: Int { entries.last?.range.upperBound ?? 0 }

    /// The range of a field.
    public func range(of field: Field) -> Range<Int> {
        entries.first { $0.field == field }?.range ?? 0..<0
    }

    /// Observation indices that swap under left–right mirroring because they belong to one foot each: the foot
    /// contacts and the gait clock. Defined for two feet (`footBodies` ordered left, right or right, left); empty
    /// otherwise. Swapping the clock entries is exact because the second foot's clock is the first foot's shifted by
    /// half a cycle, so the mirrored state is the same gait half a cycle later. Joint, velocity and action entries
    /// mirror by the character's own map (`CharacterSummary.mirrorPermutation`), which this does not cover.
    public var footMirrorPairs: [MirroredObservationPair] {
        let contacts = range(of: .footContacts), clock = range(of: .gaitClock)
        guard contacts.count == 2 else { return [] }
        var pairs = [MirroredObservationPair(left: contacts.lowerBound, right: contacts.lowerBound + 1)]
        if clock.count == 4 {
            pairs.append(MirroredObservationPair(left: clock.lowerBound, right: clock.lowerBound + 2))
            pairs.append(MirroredObservationPair(left: clock.lowerBound + 1, right: clock.lowerBound + 3))
        }
        let grid = range(of: .terrainHeights)
        let width = BipedEnvironmentConfiguration.TerrainSensing.lateral.count
        for start in stride(from: grid.lowerBound, to: grid.upperBound, by: width) where start + width <= grid.upperBound {
            for i in 0..<(width / 2) {
                pairs.append(.init(left: start + i, right: start + width - 1 - i))
            }
        }
        return pairs
    }

    /// `observation` with every pair in `footMirrorPairs` swapped. Applying it twice gives back `observation`.
    public func mirroringFeet(_ observation: [Float]) -> [Float] {
        var mirrored = observation
        for pair in footMirrorPairs where pair.left < mirrored.count && pair.right < mirrored.count {
            mirrored.swapAt(pair.left, pair.right)
        }
        return mirrored
    }
}

/// Two observation indices that exchange values under left–right mirroring.
public struct MirroredObservationPair: Codable, Sendable, Equatable {
    public var left: Int
    public var right: Int
}
