import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct EvaluationSuiteTests {
    @Test func forwardOnlyTrainingStillChallengesBackwardSidestepAndTurning() throws {
        let original = try StableBox.character()
        var environment = original.environment
        environment.commands.forwardVelocity = 0...1
        environment.commands.lateralVelocity = 0...0
        environment.commands.yawRate = 0...0
        let character = try EvaluationCharacter(original.description, simulation: original.simulation, environment: environment)
        let suite = EvaluationSuite.locomotion(for: character, episodes: 1)
        for (name, metric) in [("walk-backward", EvaluationMetric.planarVelocityError),
                               ("sidestep", .planarVelocityError), ("turn", .yawRateError)] {
            let scenario = try #require(suite.scenarios.first { $0.name == name })
            let command = try #require(scenario.commands.first)
            let magnitude = max(abs(command.forward), abs(command.lateral), abs(command.yawRate))
            let tolerance = try #require(scenario.thresholds.first { $0.metric == metric.rawValue }).value
            #expect(magnitude > tolerance)
            if name == "walk-backward" { #expect(command.forward < 0) }
        }
        let run = try PolicyEvaluator(character: character, suite: suite).run(EvaluationTesting.constantPolicy(character))
        for name in ["walk-backward", "sidestep", "turn"] {
            #expect(run.report.scenarios.first { $0.name == name }?.passed == false)
        }
        let changes = try #require(suite.scenarios.first { $0.name == "command-changes" })
        #expect(changes.commands[2].yawRate > 0)
        #expect(changes.commands[3].lateral > 0)
    }

    @Test func omittedForwardRangeDoesNotBecomeStandingAndDefaultsStayUnchanged() throws {
        let original = try StableBox.character()
        let baseline = EvaluationSuite.locomotion(for: original)
        let defaults = original.environment.commands
        #expect(baseline.scenarios.first { $0.name == "walk-forward-slow" }?.commands.first?.forward
                == 0.5 * defaults.forwardVelocity.upperBound)
        #expect(baseline.scenarios.first { $0.name == "walk-backward" }?.commands.first?.forward
                == 0.8 * defaults.forwardVelocity.lowerBound)
        #expect(baseline.scenarios.first { $0.name == "turn" }?.commands.first?.yawRate
                == 0.8 * defaults.yawRate.upperBound)
        var environment = original.environment
        environment.commands.forwardVelocity = 0...0
        let character = try EvaluationCharacter(original.description, simulation: original.simulation, environment: environment)
        let suite = EvaluationSuite.naturalLocomotion(for: character)
        #expect(suite.scenarios.first { $0.name == "walk-forward-slow" }?.commands.first?.forward ?? 0 > 0)
        #expect(suite.scenarios.first { $0.name == "walk-forward-fast" }?.commands.first?.forward ?? 0 > 0)
    }

    @Test func zeroPolicyOnTheReferenceHumanoidFallsAndStandFailsHonestly() throws {
        let character = try EvaluationCharacters.resolve("reference-humanoid")
        let evaluator = try PolicyEvaluator(character: character, suite: .locomotion(for: character, episodes: 4))
        let run = try evaluator.run(EvaluationTesting.constantPolicy(character), stage: "stand")
        let stand = try #require(run.report.scenarios.first)
        #expect(run.report.scenarios.map(\.name) == ["stand"])
        #expect(!stand.passed)
        #expect(!run.passed)
        #expect(stand.metrics["survivalFraction"] == 0)
        let survival = try #require(stand.metrics["meanSurvivalSeconds"])
        // It stands about 2.8 s with the assist off before falling.
        #expect(survival > 1.5 && survival < 5, "measured \(survival) s")
        #expect(stand.note?.contains("Failed: survivalFraction = 0.000") == true)
        #expect(run.notEvaluated.contains { $0.contains("Uneven ground") })
    }

    @Test func zeroPolicyOnAStaticallyStableBoxPassesStand() throws {
        let character = try StableBox.character()
        let evaluator = try PolicyEvaluator(character: character, suite: .locomotion(for: character, episodes: 3))
        let report = try evaluator.evaluate(EvaluationTesting.constantPolicy(character), stage: "stand")
        let stand = try #require(report.scenarios.first)
        #expect(stand.passed, "\(stand.note ?? "")")
        #expect(stand.metrics["survivalFraction"] == 1)
        #expect(abs((stand.metrics["meanSurvivalSeconds"] ?? 0) - 10) < 0.02)
        #expect((stand.metrics["standDrift"] ?? 1) < 0.02)
        #expect(report.passed)
    }

    @Test func sameReportTwiceAndForEveryThreadCount() throws {
        let character = try StableBox.character()
        let suite = EvaluationTesting.shortSuite(character, seconds: 1, episodes: 3)
        let policy = try EvaluationTesting.constantPolicy(character, action: 0.1)
        let one = try PolicyEvaluator(character: character, suite: suite, options: .init(threadCount: 1))
        let three = try PolicyEvaluator(character: character, suite: suite, options: .init(threadCount: 3))
        let first = try one.evaluate(policy, stage: nil)
        #expect(try one.evaluate(policy, stage: nil) == first)
        #expect(try three.evaluate(policy, stage: nil) == first)
        #expect(first.scenarios.count == suite.scenarios.count)
    }

    @Test func stagesSelectTheirScenarios() throws {
        let character = try StableBox.character()
        let suite = EvaluationTesting.shortSuite(character, seconds: 0.5, episodes: 1)
        #expect(try suite.scenarios(forStage: "stand").map(\.name) == ["stand"])
        #expect(try suite.scenarios(forStage: "walk").map(\.name)
                == ["walk-forward-slow", "walk-forward-fast", "walk-backward", "sidestep"])
        #expect(try suite.scenarios(forStage: "turn").map(\.name) == ["turn", "command-changes"])
        #expect(try suite.scenarios(forStage: "robust").count == 9)
        #expect(throws: BipedError.self) { try suite.scenarios(forStage: "fly") }
        let evaluator = try PolicyEvaluator(character: character, suite: suite)
        let report = try evaluator.evaluate(EvaluationTesting.constantPolicy(character), stage: "turn")
        #expect(report.scenarios.map(\.name) == ["turn", "command-changes"])
        #expect(throws: BipedError.self) { try evaluator.evaluate(EvaluationTesting.constantPolicy(character), stage: "fly") }
    }

    @Test func thresholdsScaleWithTheCharacter() throws {
        let small = EvaluationSuite.locomotion(for: try StableBox.character(scale: 1))
        let large = EvaluationSuite.locomotion(for: try StableBox.character(scale: 2))
        func threshold(_ suite: EvaluationSuite, _ scenario: String, _ metric: EvaluationMetric) throws -> Double {
            let s = try #require(suite.scenarios.first { $0.name == scenario })
            return try #require(s.thresholds.first { $0.metric == metric.rawValue }).value
        }
        // Drift scales with height; velocity tolerances with sqrt(g h); yaw tolerance with sqrt(g h) / h.
        #expect(abs(try threshold(large, "stand", .standDrift) / threshold(small, "stand", .standDrift) - 2) < 1e-9)
        let planarRatio = try threshold(large, "walk-forward-slow", .planarVelocityError)
            / threshold(small, "walk-forward-slow", .planarVelocityError)
        #expect(abs(planarRatio - 2.squareRoot()) < 1e-9)
        let yawRatio = try threshold(large, "turn", .yawRateError) / threshold(small, "turn", .yawRateError)
        #expect(abs(yawRatio - 1 / 2.squareRoot()) < 1e-9)
        // Push forces scale with mass (×8) and speed (×√2).
        let smallPush = try #require(small.scenarios.first { $0.name == "push" }?.pushLevels)
        let largePush = try #require(large.scenarios.first { $0.name == "push" }?.pushLevels)
        #expect(abs(largePush[0].newtons / smallPush[0].newtons - 8 * 2.squareRoot()) < 1e-6)
        let smallMass = try #require(small.scenarios.first { $0.name == "added-mass" }?.overrides.addedMass)
        let largeMass = try #require(large.scenarios.first { $0.name == "added-mass" }?.overrides.addedMass)
        #expect(abs(largeMass.kilograms / smallMass.kilograms - 8) < 1e-9)
        #expect(smallMass.body == "torso")
    }

    @Test func suiteRoundTripsAsJSONAndRejectsBadSuites() throws {
        let suite = EvaluationSuite.locomotion(for: try StableBox.character())
        let decoded = try JSONDecoder().decode(EvaluationSuite.self, from: JSONEncoder().encode(suite))
        #expect(decoded == suite)
        var bad = suite
        bad.scenarios[0].stage = "nowhere"
        #expect(throws: BipedError.self) { try bad.validate() }
        bad = suite
        bad.scenarios[1].commands = []
        #expect(throws: BipedError.self) { try bad.validate() }
    }

    @Test func derivedRolesFaceTheFeet() throws {
        // The box's plates sit forward of its ankles along +x, and its lateral axis is +y: forward is +x.
        let box = try StableBox.character()
        #expect(box.roles.rootBody == "torso")
        #expect(abs(box.roles.forwardAxis.x - 1) < 1e-9)
        #expect(box.roles.footBodies == ["left_foot", "right_foot"])
        let humanoid = try EvaluationCharacters.resolve("reference-humanoid")
        #expect(humanoid.roles.rootBody == "pelvis")
        #expect(abs((humanoid.roles.forwardAxis * humanoid.roles.forwardAxis).sum() - 1) < 1e-9)
    }
}
