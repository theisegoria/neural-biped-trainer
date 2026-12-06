import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct EvaluationMetricTests {
    /// Aggregation, by hand: two episodes, one survived 2 s, one fell at 0.5 s, over 4 measured steps.
    @Test func accumulatorAveragesAsDocumented() {
        var a = MetricAccumulator()
        a.episodes = 2
        a.survivors = 1
        a.unstable = 0
        a.survivalSeconds = 2.5
        a.drift = 0.3
        a.measuredSteps = 4
        a.planarError = 0.8
        a.yawError = 0.4
        a.power = 40
        a.torque = 8
        a.actionRate = 0.2
        a.slipSpeed = 0.6
        a.slipSamples = 3
        a.limitHits = 2
        a.limitSamples = 10
        let scales = ScoreScales(planarVelocity: 0.2, yawRate: 0.1)
        let m = a.metrics(duration: 2, standing: true, scales: scales)
        #expect(m["survivalFraction"] == 0.5)
        #expect(m["meanSurvivalSeconds"] == 1.25)
        #expect(m["planarVelocityError"] == 0.2)
        #expect(m["yawRateError"] == 0.1)
        #expect(m["meanPower"] == 10)
        #expect(m["meanTorque"] == 2)
        #expect(m["actionRate"] == 0.05)
        #expect(abs((m["footSlip"] ?? 0) - 0.2) < 1e-12)
        #expect(m["jointLimitFraction"] == 0.2)
        #expect(m["standDrift"] == 0.15)
        // score = (1.25 / 2) / (1 + 1² + 1²)
        #expect(abs((m["score"] ?? 0) - 0.625 / 3) < 1e-12)
        #expect(a.metrics(duration: 2, standing: false, scales: scales)["standDrift"] == nil)
        #expect(MetricAccumulator.score(timeFraction: 1, planarError: 0, yawError: 0, scales: scales) == 1)
    }

    @Test func thresholdsCompareAndRejectMissingValues() {
        let atLeast = MetricThreshold(.survivalFraction, .atLeast, 0.85)
        #expect(atLeast.isMet(by: 0.85))
        #expect(!atLeast.isMet(by: 0.8))
        #expect(!atLeast.isMet(by: nil))
        #expect(!atLeast.isMet(by: .nan))
        #expect(MetricThreshold(.planarVelocityError, .atMost, 0.2).isMet(by: 0.1))
    }

    /// A box that stands still while commanded to walk and turn: its tracking errors are the commands themselves.
    @Test func standingStillAgainstAWalkCommandMeasuresTheCommandAsError() throws {
        let character = try StableBox.character()
        let command = CommandSegment(forward: 0.3, lateral: 0, yawRate: 0.4)
        let suite = EvaluationTesting.suite([EvaluationTesting.scenario(seconds: 2, command: command)])
        let report = try PolicyEvaluator(character: character, suite: suite)
            .evaluate(EvaluationTesting.constantPolicy(character), stage: nil)
        let m = try #require(report.scenarios.first?.metrics)
        #expect(m["survivalFraction"] == 1)
        #expect(abs((m["meanSurvivalSeconds"] ?? 0) - 2) < 1e-9)
        #expect(abs((m["planarVelocityError"] ?? 0) - 0.3) < 0.02)
        #expect(abs((m["yawRateError"] ?? 0) - 0.4) < 0.02)
        #expect(m["standDrift"] == nil)
        #expect((m["footSlip"] ?? 1) < 0.02)
        #expect(m["actionRate"] == 0)
        #expect(m["jointLimitFraction"] == 0)
        #expect(m["unstableEpisodes"] == 0)
    }

    /// A constant action `c` changes once, at the first step (from the zero history): the mean action rate over
    /// `n` steps is `c² / n`.
    @Test func constantActionRateIsItsFirstStepOverTheStepCount() throws {
        let character = try StableBox.character()
        let suite = EvaluationTesting.suite([EvaluationTesting.scenario(seconds: 1)])
        let report = try PolicyEvaluator(character: character, suite: suite)
            .evaluate(EvaluationTesting.constantPolicy(character, action: 0.2), stage: nil)
        let m = try #require(report.scenarios.first?.metrics)
        let steps = 60.0 // 1 s at 60 Hz
        #expect(abs((m["actionRate"] ?? 0) - Double(Float(0.2) * Float(0.2)) / steps) < 1e-6)
        #expect(m["survivalFraction"] == 1)
    }

    /// Full-scale actions drive every joint to its limit; zero actions hold the default pose, far from them.
    @Test func jointLimitFractionAndPowerFollowTheActions() throws {
        var environment = BipedEnvironmentConfiguration()
        environment.actionScale = 1
        let character = try StableBox.character(environment: environment)
        let suite = EvaluationTesting.suite([EvaluationTesting.scenario(seconds: 1)])
        let evaluator = try PolicyEvaluator(character: character, suite: suite)
        let still = try #require(try evaluator.evaluate(EvaluationTesting.constantPolicy(character), stage: nil).scenarios.first)
        let pinned = try #require(try evaluator.evaluate(EvaluationTesting.constantPolicy(character, action: 0.999), stage: nil)
            .scenarios.first)
        #expect(still.metrics["jointLimitFraction"] == 0)
        #expect((pinned.metrics["jointLimitFraction"] ?? 0) > 0.5)
        #expect((pinned.metrics["meanPower"] ?? 0) > (still.metrics["meanPower"] ?? 0))
        #expect((pinned.metrics["meanTorque"] ?? 0) > 0)
    }

    @Test func pushScenarioReportsTheLargestPushSurvived() throws {
        let character = try StableBox.character()
        var scenario = EvaluationTesting.scenario("push", seconds: 1, overrides: EnvironmentOverrides(pushIntervalSeconds: 0.3))
        let mass = character.totalMass
        scenario.pushLevels = [PushLevel(newtons: mass * 0.5 / 0.15, speedChange: 0.5),
                               PushLevel(newtons: mass * 40 / 0.15, speedChange: 40)]
        scenario.thresholds = [MetricThreshold(.largestPushSurvived, .atLeast, 0.5)]
        let report = try PolicyEvaluator(character: character, suite: EvaluationTesting.suite([scenario]))
            .evaluate(EvaluationTesting.constantPolicy(character), stage: nil)
        let result = try #require(report.scenarios.first)
        // A small shove does not topple the box; a 40 m/s one does.
        #expect(result.metrics["largestPushSurvived"] == 0.5)
        #expect(abs((result.metrics["largestPushSurvivedNewtons"] ?? 0) - mass * 0.5 / 0.15) < 1e-9)
        #expect(result.metrics["score"] == 0.5)
        #expect(result.passed)
        #expect(result.note?.contains("survived 2/2") == true)
    }
}

@Suite struct EvaluationOverrideTests {
    let character: EvaluationCharacter
    init() throws { character = try StableBox.character() }

    @Test func addedMassAndActuatorStrengthChangeTheModel() throws {
        let runner = ScenarioRunner(character: character, threadCount: 1)
        let plain = try runner.model(for: EvaluationTesting.scenario())
        let torso = try plain.requireID(of: .body, named: "torso")
        let heavy = try runner.model(for: EvaluationTesting.scenario(overrides: .init(addedMass: .init(body: "torso", kilograms: 3))))
        #expect(abs(heavy.pointer.pointee.body_mass[torso] - plain.pointer.pointee.body_mass[torso] - 3) < 1e-9)
        let ratio = heavy.pointer.pointee.body_mass[torso] / plain.pointer.pointee.body_mass[torso]
        #expect(abs(heavy.pointer.pointee.body_inertia[3 * torso] / plain.pointer.pointee.body_inertia[3 * torso] - ratio) < 1e-9)
        // Subtree masses are recomputed: the root's subtree gains the 3 kg.
        #expect(abs(heavy.pointer.pointee.body_subtreemass[torso] - plain.pointer.pointee.body_subtreemass[torso] - 3) < 1e-9)

        let weak = try runner.model(for: EvaluationTesting.scenario(overrides: .init(actuatorStrengthScale: 0.8)))
        let n = Int(mjNGAIN), b = Int(mjNBIAS)
        #expect(abs(weak.pointer.pointee.actuator_gainprm[0] - 0.8 * plain.pointer.pointee.actuator_gainprm[0]) < 1e-9)
        #expect(abs(weak.pointer.pointee.actuator_biasprm[b + 1] - 0.8 * plain.pointer.pointee.actuator_biasprm[b + 1]) < 1e-9)
        #expect(abs(weak.pointer.pointee.actuator_gainprm[n] - 0.8 * plain.pointer.pointee.actuator_gainprm[n]) < 1e-9)
    }

    @Test func frictionScalesTheGeomsAfterReset() throws {
        let runner = ScenarioRunner(character: character, threadCount: 1)
        let scenario = EvaluationTesting.scenario(overrides: .init(frictionScale: 0.4))
        #expect(runner.configuration(for: scenario, push: nil).randomization.frictionScale == 0.4...0.4)
        let env = try runner.makeEnvironment(scenario, push: nil)
        env.reset(seed: 1, into: StepBuffers(environmentCount: env.environmentCount, observationCount: env.observationCount))
        let plain = try character.makeModel()
        let plate = try plain.requireID(of: .geom, named: "left_plate")
        #expect(abs(env.instance(0).model.pointer.pointee.geom_friction[3 * plate] - 0.4 * plain.pointer.pointee.geom_friction[3 * plate]) < 1e-9)
        // Without the override, evaluation removes training's friction randomisation.
        #expect(runner.configuration(for: EvaluationTesting.scenario(), push: nil).randomization.frictionScale == 1...1)
    }

    @Test func actionDelayHoldsTheActuatorsBack() throws {
        let runner = ScenarioRunner(character: character, threadCount: 1)
        func controlAfterOneStep(delay: Int?) throws -> Double {
            let scenario = EvaluationTesting.scenario(episodes: 1, overrides: .init(actionDelaySteps: delay))
            let env = try runner.makeEnvironment(scenario, push: nil)
            let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
            env.reset(seed: 1, into: buffers)
            env.step(actions: [Float](repeating: 1, count: env.actionCount), into: buffers)
            return env.instance(0).data.ctrl[0]
        }
        #expect(runner.configuration(for: EvaluationTesting.scenario(overrides: .init(actionDelaySteps: 2)), push: nil)
            .actionDelaySteps == 2...2)
        let home = 0.0, immediate = try controlAfterOneStep(delay: nil), delayed = try controlAfterOneStep(delay: 2)
        #expect(immediate > home + 0.1)
        #expect(delayed == home)
    }

    @Test func noiseAndPushesFollowTheTrainingLevels() {
        let runner = ScenarioRunner(character: character, threadCount: 1)
        let noisy = runner.configuration(for: EvaluationTesting.scenario(overrides: .init(observationNoiseScale: 2)), push: nil)
        let trained = character.environment.observation
        #expect(noisy.observation.jointVelocityNoise == 2 * trained.jointVelocityNoise)
        #expect(noisy.observation.gravityNoise == 2 * trained.gravityNoise)
        let quiet = runner.configuration(for: EvaluationTesting.scenario(), push: nil)
        #expect(quiet.observation.jointVelocityNoise == 0)
        #expect(quiet.assistStrength == 0)
        #expect(quiet.actionDelaySteps == 0...0)
        #expect(quiet.pushes.forceNewtons == 0...0)
        let pushed = runner.configuration(for: EvaluationTesting.scenario(overrides: .init(pushIntervalSeconds: 1.5)),
                                          push: PushLevel(newtons: 80, speedChange: 0.4))
        #expect(pushed.pushes.forceNewtons == 80...80)
        #expect(pushed.pushes.intervalSeconds == 1.5...1.5)
    }

    @Test func recordingDecodesWithOneSegmentPerScenario() throws {
        let folder = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = RunLayout.url(RunLayout.recording, in: folder)
        let suite = EvaluationTesting.suite([EvaluationTesting.scenario("a", seconds: 0.5),
                                             EvaluationTesting.scenario("b", seconds: 0.25, command: CommandSegment(forward: 0.2))])
        let evaluator = try PolicyEvaluator(character: character, suite: suite, options: .init(recordingURL: url))
        let run = try evaluator.run(EvaluationTesting.constantPolicy(character))
        let index = try #require(run.recording)
        #expect(index.segments.map(\.scenario) == ["a", "b"])
        // One frame after reset plus one per control step.
        #expect(index.segments.map(\.packetCount) == [31, 16])
        let (header, packets) = try EvaluationRecorder.read(url)
        let model = try character.makeModel()
        #expect(header.bodyNames.count == model.bodyCount)
        #expect(header.bodyNames.contains("torso"))
        #expect(header.shapes.count == 5)
        #expect(header.rewardTermNames == RewardTerm.allCases.map(\.rawValue))
        #expect(packets.count == 47)
        #expect(packets.allSatisfy { $0.bodyCount == model.bodyCount && $0.command.count == 3 })
        #expect(packets[31].command == [0.2, 0, 0])
        #expect(packets[31].time == 0)
        #expect(packets.map(\.step) == (0..<47).map(UInt64.init))
        #expect(packets[10].contacts.count >= 4)
    }
}
