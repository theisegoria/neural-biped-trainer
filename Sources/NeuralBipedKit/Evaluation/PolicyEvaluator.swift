import CoreML
import Foundation

/// Judges a policy on an `EvaluationSuite` for one character.
///
/// Evaluation always runs with the balance assist off, deterministic actions (`tanh(mean)`), the scenario's fixed
/// seeds and no training-time randomisation except what a scenario asks for, so the same policy always gets the same
/// report, whatever the thread count.
///
/// **Concurrency and cost.** An evaluator holds only immutable data and is `Sendable`; every `evaluate` call builds
/// its own environments, so it can run on another thread while training continues. Scenarios run one after another
/// on the calling thread, each stepping `episodes` environments on `threadCount` worker threads (default 2). Memory
/// is one model copy and one simulation state per episode of the scenario in flight (`memoryEstimate()`), plus the
/// recording when one is requested (about `30 × bodies` bytes per recorded step).
public struct PolicyEvaluator: PolicyEvaluating {
    public struct Options: Sendable, Equatable {
        /// Worker threads stepping each scenario's environments. Results do not depend on it.
        public var threadCount: Int
        /// When set, one representative episode per scenario is recorded to this `FrameStream` file (a run folder's
        /// `RunLayout.recording`).
        public var recordingURL: URL?

        public var recordingEpisode: Int
        var evidence: RecordingIndex.Evidence?

        public init(threadCount: Int = 2, recordingURL: URL? = nil, recordingEpisode: Int = 0) {
            self.recordingEpisode = recordingEpisode
            self.threadCount = threadCount
            self.recordingURL = recordingURL
        }
    }

    public let character: EvaluationCharacter
    public let suite: EvaluationSuite
    public let options: Options

    /// - Parameter suite: defaults to `EvaluationSuite.locomotion(for: character)`.
    public init(character: EvaluationCharacter, suite: EvaluationSuite? = nil, options: Options = Options()) throws {
        let suite = suite ?? .locomotion(for: character)
        try suite.validate()
        self.character = character
        self.suite = suite
        self.options = options
    }

    public var suiteName: String { suite.name }

    public func evaluate(_ policy: PolicySnapshot, stage: String?) throws -> EvaluationReport {
        try run(policy, stage: stage).report
    }

    /// Evaluates `policy` with CPU inference and returns the report with its details.
    public func run(_ policy: PolicySnapshot, stage: String? = nil) throws -> EvaluationRun {
        let capacity = try suite.scenarios(forStage: stage).map(\.episodes).max() ?? 1
        return try run(using: CPUEvaluationPolicy(policy, capacity: capacity), stage: stage)
    }

    /// Evaluates an exported Core ML policy package: the actions come from Core ML, not from the weights.
    public func runCoreML(packageURL: URL, batch: CoreMLPolicyExporter.BatchDimension,
                          computeUnits: MLComputeUnits = .cpuOnly, stage: String? = nil) async throws -> EvaluationRun {
        let policy = try await CoreMLEvaluationPolicy.load(packageURL: packageURL, batch: batch, computeUnits: computeUnits)
        return try run(using: policy, stage: stage)
    }

    /// Evaluates any action source.
    public func run(using policy: some EvaluationPolicy, stage: String? = nil) throws -> EvaluationRun {
        let clock = ContinuousClock(), started = clock.now
        let scenarios = try suite.scenarios(forStage: stage)
        if let recording = options.recordingURL { try EvaluationOutput.validateRecording(at: recording) }
        let runner = ScenarioRunner(character: character, threadCount: max(1, options.threadCount))
        let recorder = options.recordingURL.map { EvaluationRecorder(url: $0, episode: options.recordingEpisode) }
        var results: [EvaluationReport.ScenarioResult] = []
        var details: [EvaluationRun.ScenarioDetail] = []
        var assessments: [NaturalnessAssessment] = []
        for scenario in scenarios {
            let criteria = suite.naturalness.flatMap { $0.applies(to: scenario.name) ? $0 : nil }
            let gait = criteria?.analysis ?? (suite.name == EvaluationSuite.signedTurnsName || scenario.course != nil ? GaitAnalysisOptions() : nil)
            var measured = try runner.run(scenario, policy: policy, recorder: recorder, gait: gait)
            let assessment = criteria?.assess(scenario: scenario.name, metrics: measured.metrics)
            if let assessment {
                measured.metrics[GaitMetric.naturalnessScoreKey] = assessment.score
                assessments.append(assessment)
            }
            let failed = scenario.thresholds.filter { !$0.isMet(by: measured.metrics[$0.metric]) }
            var note = scenario.summary
            let f = EvaluationFormat.number
            if let survival = measured.metrics[EvaluationMetric.meanSurvivalSeconds.rawValue] {
                note += " Mean survival \(f(survival)) of \(f(scenario.durationSeconds)) s."
            }
            if !measured.notes.isEmpty { note += " " + measured.notes.joined(separator: "; ") + "." }
            if !failed.isEmpty {
                note += " Failed: " + failed.map { t in
                    "\(t.metric) = \(measured.metrics[t.metric].map(f) ?? "not measured"), needs \(t.description)"
                }.joined(separator: "; ") + "."
            }
            if let assessment {
                note += " " + assessment.summary
                if !assessment.passed { note += " Naturalness failed: " + assessment.failures.joined(separator: "; ") + "." }
            }
            let passed = failed.isEmpty && (assessment?.passed ?? true)
            results.append(.init(name: scenario.name, passed: passed, metrics: measured.metrics, note: note))
            details.append(.init(name: scenario.name, stage: scenario.stage, kind: scenario.kind,
                                 durationSeconds: scenario.durationSeconds, episodes: scenario.episodes,
                                 thresholds: scenario.thresholds, failedThresholds: failed.map(\.description),
                                 evaluationSeed: scenario.seed, course: scenario.course))
        }
        let report = EvaluationReport(suite: suite.name, scenarios: results)
        let recording = try recorder?.finish(evidence: options.evidence, report: report)
        let score = results.isEmpty ? 0 : results.map { $0.metrics[EvaluationMetric.score.rawValue] ?? 0 }.reduce(0, +)
            / Double(results.count)
        return EvaluationRun(report: report, stage: stage, characterName: character.name, score: score,
                             scenarios: details, notEvaluated: suite.notEvaluated, recording: recording,
                             elapsedSeconds: (clock.now - started) / .seconds(1),
                             naturalness: suite.naturalness == nil ? nil : assessments)
    }

    /// Approximate bytes an evaluation holds at its peak: one MuJoCo model copy and one simulation state per episode
    /// of the largest scenario.
    public func memoryEstimate() throws -> Int {
        let model = try character.makeModel()
        let data = try MuJoCoData(model: model)
        let perEpisode = Int(model.pointer.pointee.nbuffer) + Int(data.pointer.pointee.nbuffer)
        return perEpisode * (suite.scenarios.map(\.episodes).max() ?? 1)
    }
}

/// An `EvaluationReport` with what produced it: the stage, the overall score, each scenario's thresholds, the
/// conditions the suite could not test, and where the recording is.
public struct EvaluationRun: Codable, Sendable, Equatable {
    public struct ScenarioDetail: Codable, Sendable, Equatable {
        public var name: String
        public var stage: String
        public var kind: EvaluationScenario.Kind
        public var durationSeconds: Double
        public var episodes: Int
        public var thresholds: [MetricThreshold]
        public var failedThresholds: [String]
        public var evaluationSeed: UInt64?
        public var course: BipedEnvironmentConfiguration.Terrain?
    }

    public var report: EvaluationReport
    public var stage: String?
    public var characterName: String
    /// Mean of the scenarios' scores, in [0, 1].
    public var score: Double
    public var scenarios: [ScenarioDetail]
    public var notEvaluated: [String]
    public var recording: RecordingIndex?
    /// Wall-clock time; the only field that differs between two evaluations of the same policy.
    public var elapsedSeconds: Double
    /// Each judged scenario's naturalness, when the suite has a naturalness layer; `nil` (and absent from the JSON)
    /// otherwise.
    public var naturalness: [NaturalnessAssessment]? = nil

    public var passed: Bool { report.passed }
}
