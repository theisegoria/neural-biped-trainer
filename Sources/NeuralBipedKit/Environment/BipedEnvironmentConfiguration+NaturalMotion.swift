import Foundation

extension BipedEnvironmentConfiguration {
    /// Constants of the natural-motion reward terms. Lengths are fractions of the leg length `L` (the nominal root
    /// height) and speeds fractions of `√(g L)`, so one setting suits any character.
    public struct MotionShaping: Codable, Sendable, Equatable {
        /// Floor on the speed dividing `costOfTransport`, in units of `√(g L)`, so standing still does not divide by
        /// zero. Default 0.1 (about 0.3 m/s on a 1.75 m human).
        public var costOfTransportMinimumSpeed = 0.1
        /// Target swing-foot clearance at mid-swing, as a fraction of `L`. Default 0.08 (about 8 cm on a human,
        /// the foot origin's typical lift).
        public var swingClearance = 0.08
        /// Width of the clearance kernel, as a fraction of the target clearance. Default 0.5.
        public var swingClearanceWidth = 0.5
        /// Height below which an airborne foot counts as skimming the ground for `footScuff`, as a fraction of the
        /// target clearance. Default 0.5.
        public var scuffHeight = 0.5
        /// Extra weight of the vertical axis in `angularMomentum`. Default 2.
        public var verticalAngularMomentumWeight = 2.0
        /// Weight of the tilt part of `upperBodyStability` against its acceleration part. Default 1.
        public var stabilityTiltWeight = 1.0
        /// Commanded Froude number `v² / (g L)` below which the command counts as a walk for `doubleFlight`. Humans
        /// switch from walking to running near 0.5; default 0.4.
        public var walkingFroudeLimit = 0.4
        public init() {}
    }

    /// A gait clock: each environment carries a phase in [0, 1) that advances at a stride frequency set by the
    /// commanded speed and the leg length. Each foot sees the phase shifted by `foot index / foot count` (half a cycle
    /// for two feet); its stance window is `[0, stance fraction)` of that shifted phase.
    ///
    /// Stride frequency follows dynamic similarity (Alexander, "Optimization and gaits in the locomotion of
    /// vertebrates", Physiol. Rev. 69, 1989; Alexander & Jayes 1983): animals of any size moving at the same Froude
    /// number `Fr = v² / (g L)` take strides of the same relative length, `λ / L ≈ 2.3 Fr^0.3`. The frequency is
    /// `v / λ`, floored at a fraction of the leg's pendulum frequency `√(g / L) / 2π` for slow commands. This is an
    /// approximation fitted to walking and running humans and quadrupeds, not an exact law.
    public struct GaitClock: Codable, Sendable, Equatable {
        /// `a` in `λ / L = a Fr^b`. Default 2.3.
        public var strideLengthCoefficient = 2.3
        /// `b` in `λ / L = a Fr^b`. Default 0.3.
        public var strideLengthExponent = 0.3
        /// Lowest stride frequency, as a fraction of the pendulum frequency `√(g / L) / 2π`. Default 0.6 (about
        /// 0.3 Hz on a human).
        public var minimumFrequencyFraction = 0.6
        /// Stance fraction (duty factor) at zero speed. Default 0.65.
        public var slowStanceFraction = 0.65
        /// How fast the stance fraction falls with `√Fr`: `stance = slow - slope √Fr`, clamped to
        /// `minimumStanceFraction...slowStanceFraction`. Default 0.2, giving about 0.59 at 1 m/s on a human and 0.51
        /// at the walk–run transition (Fr 0.5), in line with measured duty factors. Approximate.
        public var stanceFractionSlope = 0.2
        /// Lowest stance fraction (fast running). Default 0.35.
        public var minimumStanceFraction = 0.35
        /// Half-width of the smooth stance-window edges, in cycles. Default 0.04.
        public var edgeWidth = 0.04
        /// Draw the phase uniformly at each reset (otherwise it starts at 0). Default true.
        public var randomizePhaseAtReset = true
        public init() {}
    }

    /// How an action in [-1, 1] maps to a PD target.
    public enum ActionMapping: String, Codable, Sendable, Equatable {
        /// The default: `home + actionScale · a · (limit - home)`, toward the limit on the action's side.
        case towardLimits
        /// An offset from the default pose scaled by the joint's whole range of motion:
        /// `home + actionScale · a · (upper - lower) / 2`, clamped to the range. Equal actions move every joint by the
        /// same fraction of its range, whatever its default pose.
        case rangeOfMotion
    }

    /// Muscle-like actuation, applied in the environment step after the action delay.
    ///
    /// Order: the policy's action is clamped and stored (the `previousAction` observation and the action penalties
    /// always see the raw action); the action delay picks which stored action is applied; the low-pass filter smooths
    /// it; `actionMapping` and `actionScale` turn it into a PD target; before every physics step the torque–speed
    /// limit clamps the control so the servo's force stays inside the limit for the joint's current speed.
    public struct MuscleActuation: Codable, Sendable, Equatable {
        /// Clamp each servo's force by a torque that falls linearly with joint speed in the direction of motion, from
        /// the actuator's peak force at rest to zero at the joint's maximum speed, with full force against the motion
        /// (a Hill-type force–velocity curve without the eccentric bonus). Default true.
        public var torqueSpeedLimit = true
        /// Default maximum joint speed is `scale · √(g / ℓ)` rad/s, `ℓ` the length of the segment the joint moves
        /// (distance to the farthest child body, or the extent of the body's geoms). Default 4: about 19 rad/s at a
        /// human knee, near measured peak knee extension speeds.
        public var maximumSpeedScale = 4.0
        /// Per-joint maximum speeds by joint name, in rad/s (m/s for slides), replacing the rule.
        public var maximumSpeeds: [String: Double] = [:]
        /// Cutoff of the first-order low-pass filter on actions, in Hz; nil turns the filter off. Default 8 Hz,
        /// within the range of muscle activation dynamics (time constants of 10 to 40 ms).
        public var lowPassCutoffHertz: Double? = 8
        /// How actions map to targets. Default `.towardLimits`, as without muscle actuation.
        public var actionMapping = ActionMapping.towardLimits
        public init() {}
    }

    /// The default weights of the natural-motion terms in `natural()`, chosen so that under random actions on
    /// `CharacterDescription.humanoid()` no new term's mean weighted magnitude exceeds about a tenth of the task reward
    /// (velocity tracking, uprightness, height and alive, about 0.9 per step there). `NaturalPresetTests` prints the
    /// measured table.
    public static let naturalRewardWeights: [String: Double] = [
        RewardTerm.costOfTransport.rawValue: 0.01,
        RewardTerm.actionAcceleration.rawValue: 0.02,
        RewardTerm.jointAcceleration.rawValue: 5e-5,
        RewardTerm.swingFootClearance.rawValue: 0.3,
        RewardTerm.footScuff.rawValue: 0.5,
        RewardTerm.footContactSlip.rawValue: 0.3,
        RewardTerm.footImpact.rawValue: 5,
        RewardTerm.angularMomentum.rawValue: 5,
        RewardTerm.upperBodyStability.rawValue: 0.02,
        RewardTerm.stepTimingSymmetry.rawValue: 0.5,
        RewardTerm.doubleFlight.rawValue: 0.1,
        RewardTerm.gaitPhaseContact.rawValue: 0.15,
    ]

    /// The default task with the natural-motion behaviour on: the new reward terms at `naturalRewardWeights`, the
    /// legacy `footSlip` (unscaled) and `energy` terms replaced by their scaled successors `footContactSlip` and
    /// `costOfTransport`, and optionally the gait clock and muscle-like actuation.
    public static func natural(gaitClock: Bool = true, muscleActuation: Bool = true) -> BipedEnvironmentConfiguration {
        var configuration = BipedEnvironmentConfiguration()
        configuration.rewardWeights[RewardTerm.footSlip.rawValue] = 0
        configuration.rewardWeights[RewardTerm.energy.rawValue] = 0
        for (name, weight) in naturalRewardWeights { configuration.rewardWeights[name] = weight }
        if !gaitClock { configuration.rewardWeights[RewardTerm.gaitPhaseContact.rawValue] = 0 }
        configuration.motionShaping = MotionShaping()
        configuration.gaitClock = gaitClock ? GaitClock() : nil
        configuration.muscleActuation = muscleActuation ? MuscleActuation() : nil
        return configuration
    }

    func validateNaturalMotion() throws {
        func fail(_ message: String) -> BipedError { BipedError("Invalid environment configuration: \(message)") }
        func positive(_ values: Double...) -> Bool { values.allSatisfy { $0 > 0 && $0.isFinite } }
        if let shaping = motionShaping {
            guard positive(shaping.costOfTransportMinimumSpeed, shaping.swingClearance, shaping.swingClearanceWidth,
                           shaping.scuffHeight, shaping.walkingFroudeLimit),
                  shaping.verticalAngularMomentumWeight >= 0, shaping.stabilityTiltWeight >= 0 else {
                throw fail("motionShaping constants must be positive (weights zero or positive).")
            }
        }
        if let clock = gaitClock {
            guard positive(clock.strideLengthCoefficient, clock.minimumFrequencyFraction, clock.edgeWidth),
                  clock.strideLengthExponent >= 0, clock.edgeWidth < 0.25,
                  clock.minimumStanceFraction > 0, clock.minimumStanceFraction <= clock.slowStanceFraction,
                  clock.slowStanceFraction < 1, clock.stanceFractionSlope >= 0 else {
                throw fail("gaitClock needs positive stride constants, an edge width below 0.25 and stance fractions "
                           + "with 0 < minimum ≤ slow < 1.")
            }
        }
        if let muscle = muscleActuation {
            guard positive(muscle.maximumSpeedScale), muscle.maximumSpeeds.values.allSatisfy({ positive($0) }) else {
                throw fail("muscleActuation maximum speeds must be positive.")
            }
            if let cutoff = muscle.lowPassCutoffHertz, !positive(cutoff) {
                throw fail("muscleActuation.lowPassCutoffHertz must be positive or nil.")
            }
        }
    }
}
