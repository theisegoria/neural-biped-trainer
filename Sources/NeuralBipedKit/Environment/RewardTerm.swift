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

    // Natural-motion terms. They weigh zero in `defaultWeights`; `BipedEnvironmentConfiguration.natural()` turns them
    // on. Each is scaled by the character's weight `m g`, leg length `L` (the nominal root height) and speed scale
    // `√(g L)`, so the same weight means the same thing on any character. Constants live in
    // `BipedEnvironmentConfiguration.MotionShaping`.

    /// `-Σ max(0, τ · q̇) / (m g max(v, v_min))`: positive mechanical power per unit weight per metre travelled
    /// (dimensionless cost of transport), with `v` the root's planar speed and `v_min` a floor in units of `√(g L)`.
    case costOfTransport
    /// `-mean((a - 2 a_previous + a_before)²)`: the second difference of the policy's actions (jerk).
    case actionAcceleration
    /// `-mean((q̈ L / g)²)` over actuated joints, with `q̈` the change in joint velocity over one control step.
    case jointAcceleration
    /// `mean(w · exp(-((h - h*) / σ)²))` over feet in the air, where `h` is the foot's height above its standing height,
    /// `h*` the target clearance, and `w = sin(π p)` peaks at mid-swing (`p` is swing progress, from the gait clock or
    /// from air time against the expected swing duration). Zero on a stand command.
    case swingFootClearance
    /// `-mean(low · s / √(g L))` over feet in the air, where `low` rises from 0 at half the target clearance to 1 at the
    /// ground and `s` is the foot's planar speed: feet skimming the ground.
    case footScuff
    /// `-mean(s / √(g L))` over feet touching the ground, `s` the foot's planar (tangential) speed.
    case footContactSlip
    /// `-mean((min(0, v_z) / √(g L))²)` over feet touching down this step, `v_z` the foot's vertical speed on the step
    /// before contact.
    case footImpact
    /// `-(H_x² + H_y² + k H_z²) / (m L √(g L))²`: whole-body angular momentum about the centre of mass, world frame,
    /// with extra weight `k` on the vertical axis. Cancelling it is what makes arm swing emerge.
    case angularMomentum
    /// `-(|a| / g)² - k (1 - u_z)` for the up-reference body (`CharacterRoles.upReferenceBody`, else the root): its
    /// linear acceleration over one control step and the tilt of its up axis.
    case upperBodyStability
    /// `-((T_left - T_right) / (T_left + T_right))²` at each touchdown once both feet have stepped, `T` the time from
    /// the other foot's touchdown to this foot's. Two-footed characters only; zero on a stand command.
    case stepTimingSymmetry
    /// -1 on a step with no foot on the ground while the commanded speed is a walk (Froude number below
    /// `MotionShaping.walkingFroudeLimit`, standing included).
    case doubleFlight
    /// `mean((2 c - 1)(2 ℓ - 1))` over feet, with `c` the gait clock's smooth stance window (1 in stance, 0 in swing)
    /// and `ℓ = min(1, F_n / (m g / 2))` the foot's normal load. Needs `BipedEnvironmentConfiguration.gaitClock`;
    /// zero without it.
    case gaitPhaseContact

    /// The number of terms that existed before the natural-motion terms; the default configuration computes only
    /// these.
    static let legacyCount = 10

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
