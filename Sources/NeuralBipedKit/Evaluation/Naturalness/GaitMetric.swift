import Foundation

/// The gait naturalness metrics. Each is written into a scenario's metrics under `key` (`gait.<name>`). Lengths are
/// in leg lengths `L`, times in natural times `sqrt(L / g)`, speeds in `sqrt(g L)` and accelerations in `g`, so the
/// same gait on a larger or heavier character measures the same.
public enum GaitMetric: String, Codable, Sendable, CaseIterable {
    /// Complete strides (heel strike to heel strike of the same foot) over every foot and episode.
    case strides
    /// Fraction of the analysed time with no foot on the ground.
    case flightFraction
    /// Froude number `v² / (g L)` of the mean horizontal centre-of-mass speed.
    case froude
    /// Positive mechanical work `Σ max(τ q̇, 0) dt` divided by `m g` times the distance travelled.
    case costOfTransport
    /// Strides per second, divided by `sqrt(g / L)`.
    case strideFrequency
    /// Horizontal distance a foot moves from one heel strike to its next, divided by `L`.
    case strideLength
    /// Stance time as a fraction of stride time.
    case dutyFactor
    /// Fraction of time with both feet down, between the first and last heel strike.
    case doubleSupportFraction
    /// `|mean left − mean right| / mean` of step lengths; 0 is symmetric.
    case stepLengthAsymmetry
    /// `|mean left − mean right| / mean` of step times; 0 is symmetric.
    case stepTimeAsymmetry
    /// Lateral distance between the feet at heel strike, divided by `L`.
    case stepWidth
    /// Minimum height of the swing foot's lowest contact geom over the middle third of swing, above its height in
    /// stance, divided by `L`.
    case swingClearance
    /// Distance the foot's ground-touching geoms slide during one stance, divided by `L`.
    case stanceSlip
    /// Downward speed of the foot just before heel strike, divided by `sqrt(g L)`.
    case touchdownSpeed
    /// Vertical range of the centre of mass within a stride, divided by `L`.
    case comExcursion
    /// RMS acceleration of the head (or the up reference body), divided by `g`.
    case headAcceleration
    /// Range of trunk pitch within a stride, degrees.
    case trunkPitchRange
    /// Range of trunk roll within a stride, degrees.
    case trunkRollRange
    /// Range of shoulder flexion within a stride, degrees.
    case armSwing
    /// Correlation of each shoulder's flexion with the opposite hip's: +1 is the human counter-swing.
    case armLegCoordination
    /// Fraction of the action spectrum's power above the jitter cutoff.
    case actionJitter
    /// Fraction of the actuator-torque spectrum's power above the jitter cutoff.
    case torqueJitter
    /// Coefficient of variation of stride time.
    case strideTimeVariability

    /// The name in `EvaluationReport.ScenarioResult.metrics`.
    public var key: String { "gait." + rawValue }

    /// A short label for tables.
    public var label: String {
        switch self {
        case .strides: "strides"
        case .flightFraction: "flight fraction"
        case .froude: "Froude number"
        case .costOfTransport: "cost of transport"
        case .strideFrequency: "stride frequency /√(g/L)"
        case .strideLength: "stride length /L"
        case .dutyFactor: "duty factor"
        case .doubleSupportFraction: "double support"
        case .stepLengthAsymmetry: "step length asymmetry"
        case .stepTimeAsymmetry: "step time asymmetry"
        case .stepWidth: "step width /L"
        case .swingClearance: "swing clearance /L"
        case .stanceSlip: "slip per stance /L"
        case .touchdownSpeed: "touchdown speed /√(gL)"
        case .comExcursion: "COM excursion /L"
        case .headAcceleration: "head accel RMS /g"
        case .trunkPitchRange: "trunk pitch range °"
        case .trunkRollRange: "trunk roll range °"
        case .armSwing: "arm swing °"
        case .armLegCoordination: "arm-leg correlation"
        case .actionJitter: "action jitter"
        case .torqueJitter: "torque jitter"
        case .strideTimeVariability: "stride time CV"
        }
    }

    /// The scenario's naturalness score in [0, 1], under `naturalnessScoreKey`.
    public static let naturalnessScoreKey = "naturalness.score"
}
