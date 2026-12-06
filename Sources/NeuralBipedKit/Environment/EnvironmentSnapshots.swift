import Foundation

/// A full simulation state of one environment, for restarting episodes from chosen states (failure states, reference
/// poses).
public struct PhysicsState: Codable, Sendable, Equatable {
    public var qpos: [Double]
    public var qvel: [Double]
    public init(qpos: [Double], qvel: [Double]) {
        self.qpos = qpos
        self.qvel = qvel
    }
}

/// What the viewer needs to draw one environment, copied out of the simulation.
public struct ViewerFrame: Sendable, Equatable {
    /// World position of every body frame, indexed by MuJoCo body id (entry 0 is the world).
    public var bodyPositions: [SIMD3<Float>]
    /// World orientation of every body frame as a quaternion `(x, y, z, w)`.
    public var bodyOrientations: [SIMD4<Float>]
    /// World positions of the current contacts.
    public var contactPoints: [SIMD3<Float>]
    /// The character's centre of mass.
    public var centerOfMass: SIMD3<Float>
    /// The current command: forward and lateral velocity (m/s), yaw rate (rad/s).
    public var command: SIMD3<Float>
    /// Simulation time within the episode, in seconds.
    public var time: Double
}

/// The totals of a finished episode.
public struct EpisodeSummary: Sendable, Equatable {
    /// Control steps the episode lasted.
    public var length: Int
    /// True if it ended in a fall, false if it was truncated.
    public var terminated: Bool
    /// Sum of each weighted reward term over the episode, in `RewardTerm.allCases` order.
    public var rewardTermSums: [Double]
    /// Sum of all terms.
    public var totalReward: Double { rewardTermSums.reduce(0, +) }
}
