import Foundation

/// Soft, progressive range limits for `HumanoidOptions.JointModel.physiological`.
///
/// MuJoCo has no nonlinear passive spring, so the ligament-like stiffening near a limit is made from the limit
/// constraint itself. Each hinge's limit engages `margin` inside the range; from there its impedance rises from
/// `dmin` to `dmax` by the time the joint reaches the anatomical limit (MuJoCo's solimp width equals the margin).
/// A soft constraint at rest holds a torque of about `M (d / (1 - d)) r / (dmax² τ² ζ²)` for a violation `r`, with
/// `M` the joint's effective inertia and `d` the impedance at `r`, so the resisting stiffness climbs with `d` across
/// the margin: little resistance on entry, a firm cushion at the end (measured at the hip: 160 N·m/rad on entry,
/// 10,000 N·m/rad at the limit, and the hip's full 187 N·m holds it 4.7° into its 10° margin). Being
/// mass-normalised, the cushion feels alike on light and heavy segments.
///
/// The margin is 10°, or less where the range is small: at most 15% of the range and half the distance from the
/// standing angle to the nearer limit, so the default pose never touches a limit. Where that leaves less than 1°
/// (the knee, which now stops at straight), the limit has no margin and is a firm stop: impedance from 0.9 to 0.99
/// over the first degree of overtravel.
enum HumanoidJointRealism {
    static let maximumMargin = 10 * Double.pi / 180
    static let minimumWidth = 1 * Double.pi / 180
    static let solref = SIMD2(0.02, 1.0)

    /// The soft limit for a hinge with `range` standing at `defaultAngle`.
    static func softness(range: CharacterDescription.Limits, defaultAngle: Double) -> CharacterDescription.LimitSoftness {
        let span = range.upper - range.lower
        let gap = min(defaultAngle - range.lower, range.upper - defaultAngle)
        var margin = min(maximumMargin, 0.15 * span, 0.5 * gap)
        if margin < minimumWidth { margin = 0 }
        let solimp = margin > 0 ? SIMD3(0.05, 0.95, margin) : SIMD3(0.9, 0.99, minimumWidth)
        return CharacterDescription.LimitSoftness(margin: margin, solref: solref, solimp: solimp)
    }

    /// The hinges with soft limits applied.
    static func apply(to specs: [HumanoidJointSpec]) -> [HumanoidJointSpec] {
        specs.map { spec in
            var spec = spec
            if let range = spec.joint.range {
                spec.joint.limitSoftness = softness(range: range, defaultAngle: spec.joint.defaultAngle)
            }
            return spec
        }
    }
}
