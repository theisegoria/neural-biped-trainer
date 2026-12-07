import Foundation

/// The `run.json` of a demo run: a small stand-in with the fields a run library shows. The real `RunConfiguration`
/// (character, environment, PPO, supervisor, seed) is coming from the training module; once it lands, demo runs
/// should write that instead.
public struct DemoRunConfiguration: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-demo-run/1"

    public struct PPO: Codable, Sendable, Equatable {
        public var learningRate: Double
        public var discount: Double
        public var gaeLambda: Double
        public var clipRange: Double
        public var epochs: Int
        public var minibatches: Int
        public var targetKL: Double
        public var hiddenLayers: [Int]
    }

    public var schema: String = DemoRunConfiguration.currentSchema
    /// Marks the run as generated demo data, not a real training run.
    public var demo: Bool = true
    public var name: String
    public var project: String
    public var scenario: String
    /// When the run was created, ISO 8601. Fixed per seed, so the files are deterministic.
    public var createdAt: String
    public var seed: UInt64
    public var character: String
    public var environments: Int
    public var stepsPerUpdate: Int
    public var totalSteps: Int
    public var curriculum: [String]
    public var evaluationSuite: String
    public var evaluationInterval: Int
    public var ppo: PPO

    init(spec: DemoRunSpec, timeline: DemoTimeline) {
        name = spec.name
        project = spec.project
        scenario = spec.scenario.rawValue
        // A fixed day per seed: 1 to 28 November 2026, at a time from the seed too.
        let day = 1 + Int(spec.seed % 28), minutes = Int((spec.seed &* 7_919) % 1_440)
        createdAt = String(format: "2026-11-%02dT%02d:%02d:00Z", day, minutes / 60, minutes % 60)
        seed = spec.seed
        character = "canonical_human_biped_v2"
        environments = timeline.environments
        stepsPerUpdate = timeline.stepsPerUpdate
        totalSteps = timeline.plannedUpdates * timeline.stepsPerUpdate
        curriculum = DemoTrainingCurves.stages
        evaluationSuite = DemoEvaluations.suite
        evaluationInterval = timeline.evaluationInterval
        ppo = PPO(learningRate: DemoTrainingCurves.initialLearningRate, discount: 0.99, gaeLambda: 0.95, clipRange: 0.2,
                  epochs: 5, minibatches: 4, targetKL: 0.01, hiddenLayers: [256, 256])
    }
}
