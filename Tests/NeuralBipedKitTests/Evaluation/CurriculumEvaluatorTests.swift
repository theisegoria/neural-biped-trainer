import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct CurriculumEvaluatorTests {
    static let curriculum = ["assisted-standing", "assisted-walking", "walking"]

    @Test("Each curriculum stage is judged on its own part of the suite; the last on all of it")
    func stagesMapToScenarios() throws {
        let character = try StableBox.character()
        let suite = EvaluationTesting.shortSuite(character)
        let evaluator = try CurriculumEvaluator(character: character, suite: suite, curriculumStages: Self.curriculum)
        let policy = try EvaluationTesting.constantPolicy(character)

        let standing = try evaluator.evaluate(policy, stage: "assisted-standing")
        #expect(standing.scenarios.map(\.name) == ["stand"])
        #expect(standing.passed, "a zero policy stands on the stable box")

        let walking = try evaluator.evaluate(policy, stage: "assisted-walking")
        let expected = suite.scenarios.filter { ["stand", "walk"].contains($0.stage) }.map(\.name)
        #expect(walking.scenarios.map(\.name) == expected)

        let whole = try evaluator.evaluate(policy, stage: nil)
        #expect(whole.scenarios.count == suite.scenarios.count)
        #expect(evaluator.suiteName == suite.name)
    }

    @Test("A curriculum stage named after a suite stage needs no mapping")
    func suiteStageNamesPassThrough() throws {
        let character = try StableBox.character()
        let suite = EvaluationTesting.shortSuite(character)
        let evaluator = try CurriculumEvaluator(character: character, suite: suite, curriculumStages: ["stand", "turn", "everything"])
        let report = try evaluator.evaluate(EvaluationTesting.constantPolicy(character), stage: "turn")
        #expect(Set(report.scenarios.map(\.name)) == Set(suite.scenarios.filter { $0.stage == "turn" }.map(\.name)))
    }

    @Test("A stage the suite cannot judge is refused when the evaluator is made, not at the first evaluation")
    func unknownStageIsRefusedUpFront() throws {
        let character = try StableBox.character()
        let suite = EvaluationTesting.shortSuite(character)
        #expect(throws: BipedError.self) {
            try CurriculumEvaluator(character: character, suite: suite, curriculumStages: ["crawling", "walking"])
        }
        // The final stage's name does not matter: it is always the whole suite.
        _ = try CurriculumEvaluator(character: character, suite: suite, curriculumStages: ["stand", "anything"])
    }

    @Test("The default run configuration gets an evaluator for its own curriculum, and old run files still load")
    func runConfigurationMakesItsEvaluator() throws {
        let configuration = try RunConfiguration.defaults(character: .builtIn(name: CharacterRegistry.defaultName, options: [:]),
                                                          environmentCount: 4)
        let evaluator = try configuration.makeEvaluator(relativeTo: nil)
        #expect(evaluator.suiteName == EvaluationSuite.locomotionName)

        var natural = configuration
        natural.evaluation.suite = EvaluationSuite.naturalLocomotionName
        #expect(try natural.makeEvaluator(relativeTo: nil).suiteName == EvaluationSuite.naturalLocomotionName)
        natural.evaluation.suite = "no-such-suite"
        #expect(throws: BipedError.self) { try natural.makeEvaluator(relativeTo: nil) }

        // A cadence written before `suite` existed has no such key.
        let old = try JSONDecoder().decode(EvaluationCadence.self, from: Data(#"{"everyUpdates": 10}"#.utf8))
        #expect(old.everyUpdates == 10 && old.suite == nil)
    }
}
