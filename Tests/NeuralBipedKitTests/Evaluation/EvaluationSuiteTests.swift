import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct EvaluationSuiteTests {
    @Test func turningProbeHoldsTheStartingConditionsAndScoringFixed() throws {
        let character = try StableBox.character()
        let legacy = EvaluationSuite.locomotion(for: character, episodes: 2)
        let probe = EvaluationSuite.signedTurns(for: character, episodes: 2)
        let original = try #require(legacy.scenarios.first { $0.name == "turn" })
        #expect(legacy.scenarios.count == 16)
        #expect(probe.scenarios.map(\.name) == ["turn-left", "turn-right"])
        #expect(probe.scenarios.allSatisfy { $0.seed == original.seed && $0.thresholds == original.thresholds })
        #expect(probe.scenarios.map { $0.commands[0].yawRate } == [abs(original.commands[0].yawRate), -abs(original.commands[0].yawRate)])
    }

    @Test func mixedCommandsRejectStandingEvenWhenWholeScenarioAveragesPass() throws {
        let character = try StableBox.character(scale: 4)
        var suite = EvaluationSuite.locomotion(for: character, episodes: 1)
        suite.scenarios = suite.scenarios.filter { $0.name == "command-changes" }
        let run = try PolicyEvaluator(character: character, suite: suite).run(EvaluationTesting.constantPolicy(character))
        let result = try #require(run.report.scenarios.first)
        let scenario = try #require(suite.scenarios.first)
        for gate in scenario.thresholds where !gate.metric.hasPrefix("segment") {
            #expect(gate.isMet(by: result.metrics[gate.metric]), "The old whole-scenario gate passes: \(gate.metric)")
        }
        #expect(!result.passed)
        #expect(result.note?.contains("segment2.forwardVelocityError") == true)
        #expect(result.note?.contains("segment3.yawRateError") == true)
        #expect(result.note?.contains("segment4.lateralVelocityError") == true)
        #expect(result.note?.contains("segment3: 6.000–9.000 s") == true)
    }

    @Test func mixedSegmentsCheckEachActiveAxisAndKeepWholeScenarioGates() throws {
        let character = try EvaluationCharacters.resolve("reference-humanoid")
        let scenario = try #require(EvaluationSuite.locomotion(for: character).scenarios.first { $0.name == "command-changes" })
        let turn = scenario.commands[2]
        var measured = CommandSegmentAccumulator(episodes: 1, completedEpisodes: 1, measuredSteps: 60)
        // Perfect forward tracking during the combined segment must not conceal completely ignored yaw.
        measured.absoluteError = SIMD3(0, 0, 60 * abs(turn.yawRate))
        let values = measured.metrics(index: 2)
        let gates = scenario.thresholds.filter { $0.metric.hasPrefix("segment3.") }
        #expect(gates.count == 3)
        #expect(gates.filter { !$0.isMet(by: values[$0.metric]) }.map(\.metric) == ["segment3.yawRateError"])
        #expect(!scenario.thresholds.contains { $0.metric.hasPrefix("segment1.") }, "Standing interval keeps whole-scenario checks")
        #expect(!scenario.thresholds.contains { $0.metric == "segment3.lateralVelocityError" }, "Zero axis keeps whole-scenario limit")
        #expect(scenario.thresholds.contains { $0.metric == EvaluationMetric.survivalFraction.rawValue && $0.value == 0.85 })
    }

    @Test func earlyTerminationDoesNotCreateZeroErrorForLaterCommandSegments() throws {
        let character = try EvaluationCharacters.resolve("reference-humanoid")
        var suite = EvaluationSuite.locomotion(for: character, episodes: 1)
        suite.scenarios = suite.scenarios.filter { $0.name == "command-changes" }
        let run = try PolicyEvaluator(character: character, suite: suite).run(EvaluationTesting.constantPolicy(character))
        let result = try #require(run.report.scenarios.first)
        #expect(!result.passed)
        #expect(result.metrics["segment4.completionFraction"] == 0)
        #expect(result.metrics["segment4.lateralVelocityError"] == nil)
        #expect(result.note?.contains("segment4.lateralVelocityError = not measured") == true)
        #expect(run.scenarios.first?.failedThresholds.contains { $0.hasPrefix("segment4.completionFraction") } == true)
        // A partially observed interval also cannot pass merely because its early measurements were accurate.
        let partial = CommandSegmentAccumulator(episodes: 2, completedEpisodes: 1, measuredSteps: 100)
        let completion = try #require(suite.scenarios[0].thresholds.first { $0.metric == "segment2.completionFraction" })
        #expect(!completion.isMet(by: partial.metrics(index: 1)[completion.metric]))
    }

    @Test func constantMotionNeedsHalfTargetTrackingAcrossCharacterSizes() throws {
        let characters = [try EvaluationCharacters.resolve("reference-humanoid"),
                          try StableBox.character(scale: 0.5), try StableBox.character(scale: 2)]
        for character in characters {
            let suite = EvaluationSuite.locomotion(for: character)
            let absolutePlanar = 0.08 * character.speedScale
            let absoluteYaw = absolutePlanar / character.nominalHeight
            for scenario in suite.scenarios where scenario.commands.count == 1 && scenario.name != "stand" && scenario.name != "push" {
                let command = try #require(scenario.commands.first)
                let planar = try #require(scenario.thresholds.first { $0.metric == EvaluationMetric.planarVelocityError.rawValue })
                let yaw = try #require(scenario.thresholds.first { $0.metric == EvaluationMetric.yawRateError.rawValue })
                let factor = scenario.kind == .robustness ? 1.5 : 1.0
                let speed = hypot(command.forward, command.lateral)
                let turn = abs(command.yawRate)
                #expect(planar.value == (speed > 0 ? min(factor * absolutePlanar, 0.5 * speed) : factor * absolutePlanar))
                #expect(yaw.value == (turn > 0 ? min(factor * absoluteYaw, 0.5 * turn) : factor * absoluteYaw))
                if speed > 0 { #expect(!planar.isMet(by: 0.99 * speed)) }
                if turn > 0 { #expect(!yaw.isMet(by: 0.99 * turn)) }
            }
            let mixed = try #require(suite.scenarios.first { $0.name == "command-changes" })
            #expect(mixed.thresholds.first { $0.metric == EvaluationMetric.planarVelocityError.rawValue }?.value
                    == 1.5 * absolutePlanar)
            #expect(mixed.thresholds.first { $0.metric == EvaluationMetric.yawRateError.rawValue }?.value
                    == 1.5 * absoluteYaw)
            #expect(suite.scenarios.first { $0.name == "stand" }?.thresholds.map(\.metric)
                    == [EvaluationMetric.survivalFraction.rawValue, EvaluationMetric.standDrift.rawValue])
        }
        let native = EvaluationSuite.locomotion(for: try EvaluationCharacters.resolve("reference-humanoid"))
        let sidestep = try #require(native.scenarios.first { $0.name == "sidestep" })
        let gate = try #require(sidestep.thresholds.first { $0.metric == EvaluationMetric.planarVelocityError.rawValue })
        #expect(!gate.isMet(by: 0.238), "The measured 0.238 error on a 0.240 target must fail")
        #expect(gate.isMet(by: 0.120))
    }

    @Test func stationaryPolicyCannotPassSmallWalkingTurningOrRobustnessCommands() throws {
        let original = try StableBox.character()
        var environment = original.environment
        environment.commands.forwardVelocity = -0.02...0.04
        environment.commands.lateralVelocity = -0.01...0.01
        environment.commands.yawRate = -0.02...0.02
        let character = try EvaluationCharacter(original.description, simulation: original.simulation, environment: environment)
        let suite = EvaluationSuite.locomotion(for: character, episodes: 1)
        let run = try PolicyEvaluator(character: character, suite: suite).run(EvaluationTesting.constantPolicy(character))
        for scenario in suite.scenarios where scenario.commands.count == 1 && !scenario.commands[0].isZero {
            #expect(run.report.scenarios.first { $0.name == scenario.name }?.passed == false,
                    "Stationary policy must fail small target in \(scenario.name)")
        }
        #expect(run.report.scenarios.first { $0.name == "stand" }?.passed == true)
    }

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
        let yawRatio = try threshold(large, "walk-forward-slow", .yawRateError) / threshold(small, "walk-forward-slow", .yawRateError)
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
