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
    }

    public struct Entry: Codable, Sendable, Equatable {
        public var field: Field
        public var range: Range<Int>
    }

    public let entries: [Entry]

    init(jointCount: Int, actionCount: Int, footCount: Int) {
        let sizes: [(Field, Int)] = [
            (.projectedGravity, 3), (.rootLinearVelocity, 3), (.rootAngularVelocity, 3), (.rootHeight, 1),
            (.jointPositions, jointCount), (.jointVelocities, jointCount), (.previousAction, actionCount),
            (.command, 3), (.footContacts, footCount),
        ]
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
}
