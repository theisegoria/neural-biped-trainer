import Foundation

/// One environment's natural-motion state: the gait clock, the action filter and what the rewards remember from the
/// previous step. Its arrays are sized once at construction (empty when natural motion is off), so stepping never
/// allocates.
struct MotionState {
    /// Gait-clock phase in [0, 1); foot `f` sees `phase + f / footCount`.
    var phase = 0.0
    /// Stride frequency (Hz) and stance fraction for the current command; 0 and 1 on a stand command.
    var strideFrequency = 0.0
    var stanceFraction = 1.0
    /// Whether the current command is "stand still"; the clock freezes and every foot is in stance.
    var standing = true

    /// Low-pass filtered actions and the PD targets they map to, per actuator.
    var filteredActions: [Double]
    var targets: [Double]
    /// Actuated joint velocities at the previous control step.
    var previousJointVelocity: [Double]
    /// The up-reference body's world linear velocity at the previous control step.
    var previousUpVelocity = SIMD3<Double>.zero

    // Per foot.
    var footWasInContact: [Bool]
    var footPreviousVerticalSpeed: [Double]
    /// Episode time of the last touchdown, or -1 before the first.
    var footLastTouchdown: [Double]
    /// Time from the other foot's touchdown to this foot's latest one, or 0 before it is known.
    var footStepDuration: [Double]
    /// Normal contact force on the foot this step, newtons.
    var footLoad: [Double]

    init(actionCount: Int, footCount: Int) {
        filteredActions = .init(repeating: 0, count: actionCount)
        targets = filteredActions
        previousJointVelocity = filteredActions
        footWasInContact = .init(repeating: false, count: footCount)
        footPreviousVerticalSpeed = .init(repeating: 0, count: footCount)
        footLastTouchdown = .init(repeating: -1, count: footCount)
        footStepDuration = .init(repeating: 0, count: footCount)
        footLoad = .init(repeating: 0, count: footCount)
    }
}
