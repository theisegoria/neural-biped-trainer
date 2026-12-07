import Foundation

/// The plain-text `log.txt` of a demo run, in the helper's style: one line per event, stamped with the run's elapsed
/// time.
struct DemoRunLog {
    private(set) var lines: [String] = []

    static func stamp(_ seconds: Double) -> String {
        let total = Int(seconds.rounded(.down))
        return String(format: "[%d:%02d:%02d]", total / 3_600, total / 60 % 60, total % 60)
    }

    mutating func add(_ seconds: Double, _ text: String) { lines.append("\(Self.stamp(seconds)) \(text)") }

    mutating func start(spec: DemoRunSpec, configuration: DemoRunConfiguration) {
        add(0, "neural-biped \(NeuralBipedKit.version): run '\(spec.name)' in project '\(spec.project)', seed \(spec.seed) (demo data)")
        add(0, "character \(configuration.character); \(configuration.environments) environments, "
            + "\(configuration.stepsPerUpdate) steps per update, budget \(configuration.totalSteps) steps")
        add(0.4, "PPO: learning rate \(String(format: "%.1e", configuration.ppo.learningRate)), "
            + "\(configuration.ppo.epochs) epochs × \(configuration.ppo.minibatches) minibatches, hidden \(configuration.ppo.hiddenLayers)")
        add(1.2, "building MuJoCo models and worker pool")
    }

    mutating func update(_ m: MetricsRecord) {
        add(m.wallTimeSeconds, String(format: "update %d  return %.1f  length %.0f  kl %.4f  lr %.1e  %.1fk samples/s",
                                      m.updateIndex, m.meanReturn, m.meanEpisodeLength, m.approximateKL, m.learningRate,
                                      m.collectSamplesPerSecond / 1_000))
    }

    mutating func intervention(_ r: InterventionRecord) {
        add(r.timeSeconds, "supervisor: \(r.signal) → \(r.action): \(r.detail)")
    }

    mutating func evaluation(update: Int, report: EvaluationReport, score: Double, seconds: Double) {
        let passed = report.scenarios.filter(\.passed).count
        add(seconds, String(format: "evaluation at update %d: %d of %d scenarios passed, score %.3f",
                            update, passed, report.scenarios.count, score))
    }

    var text: String { lines.joined(separator: "\n") + "\n" }
}
