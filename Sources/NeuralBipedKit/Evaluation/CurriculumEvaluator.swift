import Foundation

/// The evaluator a training run uses: one evaluation suite, judged in parts as the curriculum advances.
///
/// A curriculum stage and a suite stage are different things. The suite groups its scenarios into stages
/// (`stand`, `walk`, `turn`, `robust`); the curriculum has its own stages (`assisted-standing`, `assisted-walking`,
/// `walking`). `gates` says which suite stages a curriculum stage must pass to be promoted. A curriculum stage with
/// no entry is looked up as a suite stage of the same name, so a custom curriculum can simply reuse the suite's
/// names. The final curriculum stage is always judged on the whole suite (`stage == nil`).
///
/// Evaluation runs with the balance assist off, so an assisted stage is promoted only once the policy manages its
/// scenarios unaided.
public struct CurriculumEvaluator: PolicyEvaluating {
    /// Suite stages that gate each curriculum stage of `CurriculumStage.locomotionDefaults`.
    public static let locomotionGates: [String: [String]] = [
        "assisted-standing": ["stand"],
        "assisted-walking": ["stand", "walk"],
    ]

    public let whole: PolicyEvaluator
    public let gates: [String: [String]]
    private let parts: [String: PolicyEvaluator]

    /// - Parameter curriculumStages: the run's curriculum stage names, in order. Every one but the last must map to
    ///   at least one scenario; otherwise this throws, naming the stage, rather than failing at the first evaluation.
    public init(character: EvaluationCharacter, suite: EvaluationSuite, curriculumStages: [String],
                gates: [String: [String]] = CurriculumEvaluator.locomotionGates,
                options: PolicyEvaluator.Options = PolicyEvaluator.Options()) throws {
        whole = try PolicyEvaluator(character: character, suite: suite, options: options)
        self.gates = gates
        var parts: [String: PolicyEvaluator] = [:]
        for stage in curriculumStages.dropLast() {
            let suiteStages = gates[stage] ?? [stage]
            let unknown = suiteStages.filter { !suite.stages.contains($0) }
            let scenarios = suite.scenarios.filter { suiteStages.contains($0.stage) }
            guard unknown.isEmpty, !scenarios.isEmpty else {
                throw BipedError("The \(suite.name) suite has nothing to judge the curriculum stage \"\(stage)\" on.",
                                 recovery: "Name the stage after one of the suite's stages (\(suite.stages.joined(separator: ", "))), "
                                     + "or give it promotion.fallback thresholds and train without an evaluator.")
            }
            var part = suite
            part.scenarios = scenarios
            // The gait checks apply only to the scenarios this part still holds.
            if var naturalness = part.naturalness {
                let kept = Set(scenarios.map(\.name))
                naturalness.scenarios = naturalness.scenarios.filter(kept.contains)
                part.naturalness = naturalness.scenarios.isEmpty ? nil : naturalness
            }
            parts[stage] = try PolicyEvaluator(character: character, suite: part, options: options)
        }
        self.parts = parts
    }

    public var suiteName: String { whole.suiteName }

    public func evaluate(_ policy: PolicySnapshot, stage: String?) throws -> EvaluationReport {
        guard let stage else { return try whole.evaluate(policy, stage: nil) }
        guard let part = parts[stage] else {
            throw BipedError("The evaluator was not set up for the curriculum stage \"\(stage)\".",
                             recovery: "Stages it knows: \(parts.keys.sorted().joined(separator: ", ")).")
        }
        return try part.evaluate(policy, stage: nil)
    }
}

extension RunConfiguration {
    /// The evaluator for this run: its character, simulation and environment settings, on the suite named in
    /// `evaluation.suite` (the locomotion suite when unset).
    public func makeEvaluator(relativeTo folder: URL?, threadCount: Int? = nil) throws -> CurriculumEvaluator {
        let character = try EvaluationCharacter(self.character.load(relativeTo: folder), simulation: simulation,
                                                environment: environment)
        let suite = try EvaluationSuite.named(evaluation.suite ?? EvaluationSuite.locomotionName, for: character)
        return try CurriculumEvaluator(character: character, suite: suite, curriculumStages: curriculum.map(\.name),
                                       options: .init(threadCount: threadCount ?? min(4, self.threadCount)))
    }
}
