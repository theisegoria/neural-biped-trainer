import Foundation

/// The closed-form pieces of the gait clock, the muscle model and the natural-motion rewards, kept free of simulation
/// state so each can be checked by hand.
enum MotionMath {
    // MARK: Gait timing

    /// Froude number `v² / (g L)`.
    static func froude(speed: Double, legLength: Double, gravity: Double) -> Double {
        speed * speed / (gravity * legLength)
    }

    /// Stride frequency in Hz for planar speed `speed` (see `BipedEnvironmentConfiguration.GaitClock`): `v / λ` with
    /// `λ = a L Fr^b`, floored at `minimumFrequencyFraction · √(g / L) / 2π`.
    static func strideFrequency(speed: Double, legLength: Double, gravity: Double,
                                clock: BipedEnvironmentConfiguration.GaitClock) -> Double {
        let floor = clock.minimumFrequencyFraction * (gravity / legLength).squareRoot() / (2 * .pi)
        let fr = froude(speed: speed, legLength: legLength, gravity: gravity)
        guard speed > 0, fr > 0 else { return floor }
        let strideLength = clock.strideLengthCoefficient * legLength * pow(fr, clock.strideLengthExponent)
        return max(speed / strideLength, floor)
    }

    /// Stance fraction `slow - slope √Fr`, clamped to `minimumStanceFraction...slowStanceFraction`.
    static func stanceFraction(speed: Double, legLength: Double, gravity: Double,
                               clock: BipedEnvironmentConfiguration.GaitClock) -> Double {
        let fr = froude(speed: speed, legLength: legLength, gravity: gravity)
        let value = clock.slowStanceFraction - clock.stanceFractionSlope * fr.squareRoot()
        return min(max(value, clock.minimumStanceFraction), clock.slowStanceFraction)
    }

    /// `x` wrapped into [0, 1).
    static func wrap(_ x: Double) -> Double {
        let r = x - x.rounded(.down)
        return r < 1 ? r : 0
    }

    /// Smooth stance indicator for a foot at phase `phase` whose stance window is `[0, stance)`: about 1 inside the
    /// window, 0 outside, with `tanh` edges of half-width `edge` cycles centred on the window's ends. Periodic in phase.
    static func stanceWeight(phase: Double, stance: Double, edge: Double) -> Double {
        let center = 0.5 * stance, halfWidth = 0.5 * stance
        var offset = wrap(phase) - center
        if offset > 0.5 { offset -= 1 } else if offset < -0.5 { offset += 1 }
        return 0.5 * (1 + tanh((halfWidth - abs(offset)) / edge))
    }

    /// Progress through the swing window `[stance, 1)` in [0, 1], or nil in stance.
    static func swingProgress(phase: Double, stance: Double) -> Double? {
        let p = wrap(phase)
        guard p >= stance, stance < 1 else { return nil }
        return (p - stance) / (1 - stance)
    }

    /// The periodic contact reward for one foot: `(2 c - 1)(2 ℓ - 1)` with stance weight `c` and load fraction `ℓ`,
    /// both in [0, 1].
    static func phaseContact(stanceWeight c: Double, load ℓ: Double) -> Double {
        (2 * c - 1) * (2 * min(max(ℓ, 0), 1) - 1)
    }

    // MARK: Muscle model

    /// The force bounds of a joint moving at `speed` with peak forces `peakPositive` (> 0) and `peakNegative` (> 0,
    /// as a magnitude): the bound in the direction of motion falls linearly to zero at `maximumSpeed`; the bound
    /// against the motion stays at the peak. Returns `(lower, upper)` with `lower ≤ 0 ≤ upper`.
    static func torqueBounds(speed: Double, maximumSpeed: Double, peakPositive: Double,
                             peakNegative: Double) -> (lower: Double, upper: Double) {
        let fraction = min(max(1 - abs(speed) / maximumSpeed, 0), 1)
        if speed > 0 { return (-peakNegative, peakPositive * fraction) }
        if speed < 0 { return (-peakNegative * fraction, peakPositive) }
        return (-peakNegative, peakPositive)
    }

    /// The control that keeps a position servo `force = kp (ctrl - q) - kv q̇` inside `bounds`: `target` clamped to
    /// `[q + (kv q̇ + lower) / kp, q + (kv q̇ + upper) / kp]`.
    static func boundedControl(target: Double, position q: Double, velocity qdot: Double, kp: Double, kv: Double,
                               bounds: (lower: Double, upper: Double)) -> Double {
        let base = q + kv * qdot / kp
        return min(max(target, base + bounds.lower / kp), base + bounds.upper / kp)
    }

    /// Coefficient `α` of the first-order low-pass `y += α (x - y)` with cutoff `cutoff` Hz sampled every `timestep`
    /// seconds: `1 - exp(-2π f_c Δt)`, the exact discretisation of `τ ẏ = x - y` with `τ = 1 / (2π f_c)` under a
    /// held input.
    static func lowPassCoefficient(cutoff: Double, timestep: Double) -> Double {
        1 - exp(-2 * .pi * cutoff * timestep)
    }

    // MARK: Rewards

    /// Dimensionless cost of transport: positive power over weight times speed, with the speed floored.
    static func costOfTransport(positivePower: Double, weight: Double, speed: Double, minimumSpeed: Double) -> Double {
        positivePower / (weight * max(speed, minimumSpeed))
    }

    /// Mid-swing weight `sin(π p)` for swing progress `p` (clamped to [0, 1]).
    static func midSwingWeight(progress: Double) -> Double {
        sin(.pi * min(max(progress, 0), 1))
    }

    /// The clearance kernel `exp(-((h - target) / width)²)`.
    static func clearanceKernel(height: Double, target: Double, width: Double) -> Double {
        let z = (height - target) / width
        return exp(-z * z)
    }

    /// How close an airborne foot is to the ground for scuffing: 1 at or below the ground, 0 at or above `limit`.
    static func lowness(height: Double, limit: Double) -> Double {
        min(max(1 - height / limit, 0), 1)
    }

    /// Step-timing asymmetry `((a - b) / (a + b))²`.
    static func timingAsymmetry(_ a: Double, _ b: Double) -> Double {
        let total = a + b
        guard total > 0 else { return 0 }
        let r = (a - b) / total
        return r * r
    }
}
