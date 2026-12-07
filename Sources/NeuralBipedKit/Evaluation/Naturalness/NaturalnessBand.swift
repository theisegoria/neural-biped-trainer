import Foundation

/// The reference range of one gait metric, possibly a function of Froude number, and how a value outside it is
/// scored. Plain data, so a suite's bands can be corrected in its JSON without code changes.
public struct NaturalnessBand: Codable, Sendable, Equatable {
    /// The band's bounds at one Froude number. Between points the bounds are interpolated linearly; outside the
    /// first and last points they are held.
    public struct Point: Codable, Sendable, Equatable {
        public var froude: Double
        public var lower: Double
        public var upper: Double

        public init(froude: Double = 0, lower: Double, upper: Double) {
            self.froude = froude
            self.lower = lower
            self.upper = upper
        }
    }

    /// The `GaitMetric` raw value this band applies to.
    public var metric: String
    /// Bounds by Froude number, in increasing Froude order. One point is a constant band.
    public var points: [Point]
    /// Distance outside the band at which the metric's score halves (score `2^-(d / tolerance)²`).
    public var tolerance: Double
    /// Weight in the scenario's naturalness score.
    public var weight: Double
    /// True for bands that describe people specifically; skipped for characters judged without a human reference.
    public var humanSpecific: Bool
    /// Where the band comes from.
    public var source: String
    /// False while the band is recalled rather than checked against its source.
    public var verified: Bool

    public init(_ metric: GaitMetric, points: [Point], tolerance: Double, weight: Double = 1, humanSpecific: Bool,
                source: String, verified: Bool = false) {
        self.metric = metric.rawValue
        self.points = points
        self.tolerance = tolerance
        self.weight = weight
        self.humanSpecific = humanSpecific
        self.source = source
        self.verified = verified
    }

    /// A band with the same bounds at every Froude number.
    public init(_ metric: GaitMetric, _ lower: Double, _ upper: Double, tolerance: Double, weight: Double = 1,
                humanSpecific: Bool, source: String, verified: Bool = false) {
        self.init(metric, points: [Point(lower: lower, upper: upper)], tolerance: tolerance, weight: weight,
                  humanSpecific: humanSpecific, source: source, verified: verified)
    }

    /// The bounds at `froude` (the first point's for `nil`).
    public func range(atFroude froude: Double?) -> (lower: Double, upper: Double) {
        guard let first = points.first, let last = points.last else { return (-.infinity, .infinity) }
        guard let froude, froude.isFinite, froude > first.froude else { return (first.lower, first.upper) }
        guard froude < last.froude else { return (last.lower, last.upper) }
        for (a, b) in zip(points, points.dropFirst()) where froude <= b.froude {
            let t = b.froude > a.froude ? (froude - a.froude) / (b.froude - a.froude) : 1
            return (a.lower + t * (b.lower - a.lower), a.upper + t * (b.upper - a.upper))
        }
        return (last.lower, last.upper)
    }

    /// 1 inside the band at `froude`, falling smoothly outside it: `2^-(d / tolerance)²` at distance `d`.
    public func score(_ value: Double, froude: Double?) -> Double {
        guard value.isFinite else { return 0 }
        let (lower, upper) = range(atFroude: froude)
        let distance = value < lower ? lower - value : (value > upper ? value - upper : 0)
        guard distance > 0 else { return 1 }
        let x = distance / max(tolerance, 1e-12)
        return exp2(-x * x)
    }
}

extension NaturalnessBand {
    /// Alexander's dynamic-similarity fit for human walking, `stride length / L ≈ 2.3 Fr^0.3`, sampled at Froude
    /// numbers 0.05 to 0.5 with ±`spread` around it; stride frequency follows as `f / sqrt(g/L) = Fr^0.2 / 2.3`.
    static func alexanderPoints(spread: Double, frequency: Bool) -> [Point] {
        [0.05, 0.1, 0.2, 0.3, 0.4, 0.5].map { fr in
            let centre = frequency ? pow(fr, 0.2) / 2.3 : 2.3 * pow(fr, 0.3)
            return Point(froude: fr, lower: centre * (1 - spread), upper: centre * (1 + spread))
        }
    }

    /// The default reference bands for human walking. Every band is from memory and unverified: check each against
    /// its source before relying on it, and correct the suite's JSON rather than this code.
    public static var humanWalking: [NaturalnessBand] {
        [
            // Walking gives way to running near Fr 0.5 in people and other bipeds.
            NaturalnessBand(.froude, 0, 0.5, tolerance: 0.1, weight: 0.5, humanSpecific: false,
                            source: "Alexander 1989, Physiol. Rev. 69:1199; Kram, Domingo & Ferris 1997, J. Exp. Biol. "
                                + "200:821 (walk-run transition near Fr 0.5). From memory, unverified."),
            // Human metabolic cost of transport is about 0.2-0.4 with its minimum near 1.2-1.4 m/s (Fr about 0.2 for a
            // 0.9 m leg). This metric is positive mechanical work, about a quarter of the metabolic cost at muscle
            // efficiency near 25%, so the human band is used as an upper limit and any lower cost is in band.
            NaturalnessBand(.costOfTransport, points: [.init(froude: 0.02, lower: 0, upper: 0.5),
                                                       .init(froude: 0.2, lower: 0, upper: 0.35),
                                                       .init(froude: 0.5, lower: 0, upper: 0.5)],
                            tolerance: 0.15, humanSpecific: true,
                            source: "Ralston 1958, Int. Z. angew. Physiol. 17:277 (U-shaped cost against speed); "
                                + "Margaria 1976, Biomechanics and Energetics of Muscular Exercise (muscle efficiency "
                                + "about 25%). From memory, unverified."),
            NaturalnessBand(.strideFrequency, points: alexanderPoints(spread: 0.15, frequency: true), tolerance: 0.05,
                            humanSpecific: true,
                            source: "Alexander 1984, Int. J. Robotics Res. 3(2):49 (λ/L = 2.3 Fr^0.3, hence "
                                + "f/√(g/L) = Fr^0.2/2.3); Grieve & Gear 1966, Ergonomics 9:379 (preferred cadence "
                                + "against speed). ±15% is a judgment. From memory, unverified."),
            NaturalnessBand(.strideLength, points: alexanderPoints(spread: 0.15, frequency: false), tolerance: 0.2,
                            humanSpecific: true,
                            source: "Alexander 1984, Int. J. Robotics Res. 3(2):49 (λ/L = 2.3 Fr^0.3). ±15% is a "
                                + "judgment. From memory, unverified."),
            NaturalnessBand(.dutyFactor, points: [.init(froude: 0.05, lower: 0.62, upper: 0.72),
                                                  .init(froude: 0.15, lower: 0.59, upper: 0.67),
                                                  .init(froude: 0.3, lower: 0.56, upper: 0.64),
                                                  .init(froude: 0.5, lower: 0.52, upper: 0.60)],
                            tolerance: 0.05, humanSpecific: true,
                            source: "Alexander 1984, Int. J. Robotics Res. 3(2):49 (duty factor falls with speed); "
                                + "Perry & Burnfield 2010, Gait Analysis, 2nd ed. (stance about 60% at normal speed). "
                                + "From memory, unverified."),
            NaturalnessBand(.doubleSupportFraction, points: [.init(froude: 0.05, lower: 0.22, upper: 0.40),
                                                             .init(froude: 0.15, lower: 0.18, upper: 0.32),
                                                             .init(froude: 0.3, lower: 0.12, upper: 0.26),
                                                             .init(froude: 0.5, lower: 0.06, upper: 0.20)],
                            tolerance: 0.05, humanSpecific: true,
                            source: "Perry & Burnfield 2010, Gait Analysis, 2nd ed. (two double-support periods of "
                                + "about 10% each at normal speed). From memory, unverified."),
            NaturalnessBand(.stepLengthAsymmetry, 0, 0.1, tolerance: 0.1, humanSpecific: false,
                            source: "Robinson, Herzog & Nigg 1987, J. Manipulative Physiol. Ther. 10:172 (symmetry "
                                + "index); Patterson et al. 2010, Gait Posture 31:241 (healthy asymmetry within a few "
                                + "percent). From memory, unverified."),
            NaturalnessBand(.stepTimeAsymmetry, 0, 0.1, tolerance: 0.1, humanSpecific: false,
                            source: "Patterson et al. 2010, Gait Posture 31:241. From memory, unverified."),
            NaturalnessBand(.stepWidth, 0.10, 0.15, tolerance: 0.05, weight: 0.5, humanSpecific: true,
                            source: "Donelan, Kram & Kuo 2001, Proc. R. Soc. B 268:1985 (preferred step width about "
                                + "0.13 L). From memory, unverified."),
            NaturalnessBand(.swingClearance, 0.01, 0.06, tolerance: 0.02, humanSpecific: true,
                            source: "Winter 1992, Physiother. Can. 44:245 (minimum toe clearance about 1.3 cm, about "
                                + "0.015 L). Upper bound is a judgment. From memory, unverified."),
            NaturalnessBand(.stanceSlip, 0, 0.03, tolerance: 0.03, humanSpecific: false,
                            source: "Redfern et al. 2001, Gait Posture 13:212 (heel slip in normal walking of a few "
                                + "centimetres at most). From memory, unverified."),
            NaturalnessBand(.touchdownSpeed, 0, 0.12, tolerance: 0.06, weight: 0.5, humanSpecific: false,
                            source: "Winter 1992, Physiother. Can. 44:245 (gentle vertical heel velocity at contact). "
                                + "Bound is a judgment. From memory, unverified."),
            NaturalnessBand(.comExcursion, points: [.init(froude: 0.05, lower: 0.015, upper: 0.045),
                                                    .init(froude: 0.2, lower: 0.022, upper: 0.06),
                                                    .init(froude: 0.5, lower: 0.03, upper: 0.08)],
                            tolerance: 0.02, weight: 0.5, humanSpecific: true,
                            source: "Gard, Miff & Kuo 2004, Hum. Mov. Sci. 22:597 (vertical excursion about 2-5 cm, "
                                + "growing with speed). From memory, unverified."),
            NaturalnessBand(.headAcceleration, 0.05, 0.35, tolerance: 0.1, weight: 0.5, humanSpecific: true,
                            source: "Menz, Lord & Fitzpatrick 2003, Gait Posture 18:35 (head acceleration RMS in "
                                + "walking). From memory, unverified."),
            NaturalnessBand(.trunkPitchRange, 1, 8, tolerance: 3, weight: 0.5, humanSpecific: true,
                            source: "Perry & Burnfield 2010, Gait Analysis, 2nd ed. (pelvic tilt about 4° in a "
                                + "stride); Thorstensson et al. 1984, Acta Physiol. Scand. 121:9. From memory, unverified."),
            NaturalnessBand(.trunkRollRange, 2, 12, tolerance: 4, weight: 0.5, humanSpecific: true,
                            source: "Perry & Burnfield 2010, Gait Analysis, 2nd ed. (pelvic obliquity about 8°). "
                                + "From memory, unverified."),
            NaturalnessBand(.armSwing, 10, 50, tolerance: 8, weight: 0.5, humanSpecific: true,
                            source: "Collins, Adamczyk & Kuo 2009, Proc. R. Soc. B 276:3679 (shoulder swing about "
                                + "30° at normal speed). From memory, unverified."),
            NaturalnessBand(.armLegCoordination, 0.4, 1, tolerance: 0.3, weight: 0.5, humanSpecific: true,
                            source: "Meyns, Bruijn & Duysens 2013, Gait Posture 38:555 (arms swing with the opposite "
                                + "leg). Bound is a judgment. From memory, unverified."),
            NaturalnessBand(.actionJitter, 0, 0.1, tolerance: 0.1, humanSpecific: false,
                            source: "Winter 2009, Biomechanics and Motor Control of Human Movement, 4th ed. (gait "
                                + "kinematics almost all below 6 Hz). Bound is a judgment. From memory, unverified."),
            NaturalnessBand(.torqueJitter, 0, 0.15, tolerance: 0.1, weight: 0.5, humanSpecific: false,
                            source: "Winter 2009, Biomechanics and Motor Control of Human Movement, 4th ed. Bound is a "
                                + "judgment. From memory, unverified."),
            NaturalnessBand(.strideTimeVariability, 0, 0.04, tolerance: 0.03, weight: 0.5, humanSpecific: false,
                            source: "Hausdorff 2005, J. NeuroEng. Rehabil. 2:19 (healthy stride-time CV about 1-3%). "
                                + "From memory, unverified."),
        ]
    }
}
