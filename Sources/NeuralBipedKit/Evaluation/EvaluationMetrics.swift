import Foundation

/// The metrics a scenario reports, by the names written into `EvaluationReport.ScenarioResult.metrics`.
///
/// Per-step metrics are averaged over every control step of every episode while it was still standing (the step a
/// fall happens on is not measured; the character has already left the task).
public enum EvaluationMetric: String, Codable, Sendable, CaseIterable {
    /// Fraction of episodes that neither fell nor became physically unstable before the scenario's end.
    case survivalFraction
    /// Mean time an episode lasted, seconds, capped at the scenario's duration.
    case meanSurvivalSeconds
    /// Mean `|v_xy − command_xy|` of the root in the heading frame, m/s.
    case planarVelocityError
    /// Mean `|ω_z − command_yaw|`, rad/s.
    case yawRateError
    /// Mean horizontal distance between the root's start and end positions, metres. Reported only when every
    /// command of the scenario is zero.
    case standDrift
    /// Mean mechanical power `Σ |τ q̇|` over actuators, watts.
    case meanPower
    /// Mean `|τ|` over actuators, newton metres.
    case meanTorque
    /// Mean of `mean((a_t − a_{t−1})²)` over action dimensions; the first step compares against zero, as the
    /// environment's action history does.
    case actionRate
    /// Mean horizontal speed of feet touching the ground, over the steps each foot touches it, m/s.
    case footSlip
    /// Fraction of (step, limited joint) pairs within 2% of the joint's range of either limit.
    case jointLimitFraction
    /// Episodes ended by a physics instability (counted as falls).
    case unstableEpisodes
    /// Push scenarios: the largest push survived, as the whole-body speed change it imparts, m/s (0 if none).
    case largestPushSurvived
    /// Push scenarios: the same push as a force, newtons.
    case largestPushSurvivedNewtons
    /// A single number in [0, 1] for stage gating. Nominal and robustness scenarios:
    /// `(meanSurvivalSeconds / duration) / (1 + (planarError / planarScale)² + (yawError / yawScale)²)`.
    /// Push scenarios: the fraction of push levels survived.
    case score
}

/// Joint positions within this fraction of the range of either limit count as "at the limit".
let jointLimitBand = 0.02

/// Tracking measurements for one command interval. Missing intervals have zero completion and no error value,
/// so a policy that terminates before a later command cannot receive a zero-error pass for it.
struct CommandSegmentAccumulator {
    var episodes = 0
    var completedEpisodes = 0
    var measuredSteps = 0
    var absoluteError: SIMD3<Double> = .zero

    static let axes = ["forwardVelocityError", "lateralVelocityError", "yawRateError"]
    static func key(_ index: Int, _ metric: String) -> String { "segment\(index + 1).\(metric)" }

    mutating func merge(_ other: Self) {
        episodes += other.episodes
        completedEpisodes += other.completedEpisodes
        measuredSteps += other.measuredSteps
        absoluteError += other.absoluteError
    }

    func metrics(index: Int) -> [String: Double] {
        var values = [Self.key(index, "completionFraction"): episodes > 0 ? Double(completedEpisodes) / Double(episodes) : 0]
        if measuredSteps > 0 {
            for axis in 0..<3 { values[Self.key(index, Self.axes[axis])] = absoluteError[axis] / Double(measuredSteps) }
        }
        return values
    }
}

/// Running sums for one scenario, across its episodes.
struct MetricAccumulator {
    var courseMetrics: [String: Double] = [:]
    var commandSegments: [CommandSegmentAccumulator] = []
    var signedForwardMetres = 0.0
    var signedHeadingRadians = 0.0
    var episodes = 0
    var survivors = 0
    var unstable = 0
    var survivalSeconds = 0.0
    var drift = 0.0
    var measuredSteps = 0
    var planarError = 0.0
    var yawError = 0.0
    var power = 0.0
    var torque = 0.0
    var actionRate = 0.0
    var slipSpeed = 0.0
    var slipSamples = 0
    var limitHits = 0
    var limitSamples = 0
    /// Each episode's gait, when the scenario records it.
    var gaitTraces: [GaitTrace] = []
    /// The scales the gait is normalised by, when recorded.
    var gaitScales: GaitScales?
    var ankleToHip: Double?

    mutating func merge(_ other: MetricAccumulator) {
        if commandSegments.count < other.commandSegments.count {
            commandSegments += Array(repeating: CommandSegmentAccumulator(), count: other.commandSegments.count - commandSegments.count)
        }
        for i in other.commandSegments.indices { commandSegments[i].merge(other.commandSegments[i]) }
        signedForwardMetres += other.signedForwardMetres
        signedHeadingRadians += other.signedHeadingRadians
        episodes += other.episodes
        survivors += other.survivors
        unstable += other.unstable
        survivalSeconds += other.survivalSeconds
        drift += other.drift
        measuredSteps += other.measuredSteps
        planarError += other.planarError
        yawError += other.yawError
        power += other.power
        torque += other.torque
        actionRate += other.actionRate
        slipSpeed += other.slipSpeed
        slipSamples += other.slipSamples
        limitHits += other.limitHits
        limitSamples += other.limitSamples
        gaitTraces += other.gaitTraces
        gaitScales = gaitScales ?? other.gaitScales
    }

    var survivalFraction: Double { episodes > 0 ? Double(survivors) / Double(episodes) : 0 }

    /// The metric values for a scenario of `duration` seconds.
    func metrics(duration: Double, standing: Bool, scales: ScoreScales) -> [String: Double] {
        func perStep(_ sum: Double) -> Double { measuredSteps > 0 ? sum / Double(measuredSteps) : 0 }
        var m: [EvaluationMetric: Double] = [
            .survivalFraction: survivalFraction,
            .meanSurvivalSeconds: episodes > 0 ? survivalSeconds / Double(episodes) : 0,
            .planarVelocityError: perStep(planarError),
            .yawRateError: perStep(yawError),
            .meanPower: perStep(power),
            .meanTorque: perStep(torque),
            .actionRate: perStep(actionRate),
            .footSlip: slipSamples > 0 ? slipSpeed / Double(slipSamples) : 0,
            .jointLimitFraction: limitSamples > 0 ? Double(limitHits) / Double(limitSamples) : 0,
            .unstableEpisodes: Double(unstable),
        ]
        if standing { m[.standDrift] = episodes > 0 ? drift / Double(episodes) : 0 }
        m[.score] = Self.score(timeFraction: (m[.meanSurvivalSeconds] ?? 0) / duration,
                               planarError: m[.planarVelocityError] ?? 0, yawError: m[.yawRateError] ?? 0, scales: scales)
        var values = Dictionary(uniqueKeysWithValues: m.map { ($0.key.rawValue, $0.value) })
        if episodes > 0 {
            values["meanForwardDisplacementMetres"] = signedForwardMetres / Double(episodes)
            values["meanHeadingChangeRadians"] = signedHeadingRadians / Double(episodes)
        }
        for (i, segment) in commandSegments.enumerated() { values.merge(segment.metrics(index: i)) { _, new in new } }
        return values
    }

    /// `timeFraction / (1 + (planarError / planarScale)² + (yawError / yawScale)²)`, clamped to [0, 1].
    static func score(timeFraction: Double, planarError: Double, yawError: Double, scales: ScoreScales) -> Double {
        let p = planarError / max(scales.planarVelocity, 1e-9), y = yawError / max(scales.yawRate, 1e-9)
        let value = timeFraction / (1 + p * p + y * y)
        return value.isFinite ? min(max(value, 0), 1) : 0
    }
}
