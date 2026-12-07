import Foundation

/// Evaluation reports for demo runs: a locomotion suite whose scenario scores follow the policy's skill, harder
/// scenarios passing later.
enum DemoEvaluations {
    static let suite = "locomotion"
    /// A score at or above this passes a scenario.
    static let passScore = 0.7

    /// The suite's scenarios and how hard each is (0 easiest).
    static let scenarios: [(name: String, difficulty: Double)] = [
        ("stand", 0.0), ("walk-forward", 0.1), ("walk-backward", 0.25), ("sidestep", 0.3), ("turn", 0.25),
        ("command-changes", 0.35), ("push-recovery", 0.6), ("low-friction", 0.5), ("high-friction", 0.15),
        ("added-mass", 0.4), ("observation-noise", 0.3), ("action-delay", 0.45),
    ]

    /// The file name of the report for an update.
    static func fileName(update: Int) -> String { String(format: "%06d.json", update) }

    /// A report for a policy of the given skill, and its overall score (the mean scenario score).
    static func report(skill: Double, generator: inout SeededGenerator) -> (report: EvaluationReport, score: Double) {
        var results: [EvaluationReport.ScenarioResult] = []
        var total = 0.0
        for (name, difficulty) in scenarios {
            let raw = pow(max(0, skill), 1 + 3 * difficulty) + 0.03 * Double(generator.nextGaussian())
            let score = min(1, max(0, raw))
            total += score
            let survival = min(1, score + 0.12)
            let episodeSeconds = 20.0
            var metrics = ["score": score, "survivalFraction": survival,
                           "velocityError": 0.6 * (1 - score) + 0.03, "energyPerMetre": 2.4 - 0.9 * score]
            if name == "push-recovery" { metrics["largestPushNewtons"] = (300 * score).rounded() }
            let note = survival < 1 ? String(format: "Falls after %.1f s on average.", survival * episodeSeconds) : nil
            results.append(.init(name: name, passed: score >= passScore, metrics: metrics, note: note))
        }
        return (EvaluationReport(suite: suite, scenarios: results), total / Double(scenarios.count))
    }
}
