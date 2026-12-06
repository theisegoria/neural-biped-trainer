import Foundation

/// The named reward terms. The reward is `Σ weight[term] × value(term)`; each weighted term is also reported on its
/// own. Values are per control step; penalties are negative before weighting.
public enum RewardTerm: String, CaseIterable, Codable, Sendable {
    /// `exp(-|v_xy - command_xy|² / σ²)`, root planar velocity in the heading frame against the command.
    case linearVelocityTracking
    /// `exp(-(ω_z - command_yaw)² / σ²)`, world yaw rate against the command.
    case yawRateTracking
    /// The world-vertical component of the root's up axis, in [-1, 1].
    case uprightness
    /// `exp(-((z - nominal) / (heightSigmaFraction × nominal))²)`.
    case height
    /// 1 on every step that does not end in a fall.
    case alive
    /// `-mean((a - a_previous)²)` over action dimensions.
    case actionRate
    /// `-mean(max(0, |q_normalised| - soft) / (1 - soft))` over limited joints.
    case jointLimit
    /// `-Σ|τ · q̇| / (m g)`: mechanical power over body weight, in m/s.
    case energy
    /// `-Σ (foot planar speed)²` over feet touching the ground.
    case footSlip
    /// `Σ (air time - target)` over feet touching down this step, when the planar command exceeds a minimum.
    case feetAirTime

    /// The default weights.
    public static let defaultWeights: [String: Double] = [
        RewardTerm.linearVelocityTracking.rawValue: 1.0,
        RewardTerm.yawRateTracking.rawValue: 0.5,
        RewardTerm.uprightness.rawValue: 0.2,
        RewardTerm.height.rawValue: 0.2,
        RewardTerm.alive.rawValue: 0.2,
        RewardTerm.actionRate.rawValue: 0.05,
        RewardTerm.jointLimit.rawValue: 0.5,
        RewardTerm.energy.rawValue: 0.02,
        RewardTerm.footSlip.rawValue: 0.1,
        RewardTerm.feetAirTime.rawValue: 0.5,
    ]
}
