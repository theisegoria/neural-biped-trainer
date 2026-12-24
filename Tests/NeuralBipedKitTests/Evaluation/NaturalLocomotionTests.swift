import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct NaturalLocomotionTests {
    /// Without the naturalness layer nothing changes: no gait metrics, no naturalness in the run or its JSON, and the
    /// scenarios the layer does not judge report the same with or without it.
    @Test func reportsAreUnchangedWithoutNaturalness() throws {
        let character = try StableBox.character()
        let policy = try EvaluationTesting.constantPolicy(character, action: 0.1)
        let plain = EvaluationTesting.shortSuite(character, seconds: 1, episodes: 2)
        #expect(plain.naturalness == nil)
        let run = try PolicyEvaluator(character: character, suite: plain).run(policy, stage: "walk")
        #expect(run.naturalness == nil)
        #expect(run.report.scenarios.allSatisfy { result in !result.metrics.keys.contains { $0.hasPrefix("gait.") || $0.hasPrefix("naturalness.") } })
        let json = String(decoding: try JSONEncoder().encode(run), as: UTF8.self)
        #expect(!json.contains("naturalness"))
        let suiteJSON = String(decoding: try JSONEncoder().encode(plain), as: UTF8.self)
        #expect(!suiteJSON.contains("naturalness"))

        var natural = plain
        natural.naturalness = NaturalnessCriteria(scenarios: EvaluationSuite.naturallyJudgedScenarios)
        let judged = try PolicyEvaluator(character: character, suite: natural).run(policy, stage: "walk")
        for (a, b) in zip(run.report.scenarios, judged.report.scenarios) {
            if EvaluationSuite.naturallyJudgedScenarios.contains(a.name) {
                #expect(b.metrics.filter { !$0.key.hasPrefix("gait.") && !$0.key.hasPrefix("naturalness.") } == a.metrics)
            } else {
                #expect(a == b)
            }
        }
    }

    /// A zero-action box stands still: the natural-locomotion suite fails its walking scenarios with the gait metrics
    /// reported and says why, without crashing on zero strides.
    @Test func zeroPolicyFailsNaturalLocomotionWithMetricsReported() throws {
        let character = try StableBox.character()
        var suite = EvaluationSuite.naturalLocomotion(for: character, episodes: 2, humanReference: false)
        suite.scenarios = suite.scenarios.map { var s = $0; s.durationSeconds = 2; return s }
        let run = try PolicyEvaluator(character: character, suite: suite).run(EvaluationTesting.constantPolicy(character),
                                                                             stage: "walk")
        let assessments = try #require(run.naturalness)
        #expect(assessments.map(\.scenario) == EvaluationSuite.naturallyJudgedScenarios)
        for assessment in assessments {
            #expect(!assessment.passed && assessment.strides == 0)
            #expect(assessment.summary.hasPrefix("Takes no complete strides"))
            let result = try #require(run.report.scenarios.first { $0.name == assessment.scenario })
            #expect(!result.passed)
            #expect(result.metrics[GaitMetric.strides.key] == 0)
            #expect(result.metrics[GaitMetric.flightFraction.key] == 0)
            #expect(result.metrics[GaitMetric.froude.key] != nil)
            #expect(result.metrics[GaitMetric.naturalnessScoreKey] == assessment.score)
            #expect(result.note?.contains("Naturalness failed: 0 complete strides") == true)
        }
        let unjudged = try #require(run.report.scenarios.first { $0.name == "walk-backward" })
        #expect(!unjudged.metrics.keys.contains { $0.hasPrefix("gait.") })
        // The run round-trips with its naturalness.
        let decoded = try JSONDecoder().decode(EvaluationRun.self, from: JSONEncoder().encode(run))
        #expect(decoded.naturalness == run.naturalness)
    }

    @Test func naturalLocomotionIsTheLocomotionSuitePlusTheLayer() throws {
        let character = try StableBox.character()
        let natural = try EvaluationSuite.named(EvaluationSuite.naturalLocomotionName, for: character)
        let plain = EvaluationSuite.locomotion(for: character)
        #expect(natural.scenarios == plain.scenarios && natural.stages == plain.stages)
        #expect(natural.naturalness?.scenarios == EvaluationSuite.naturallyJudgedScenarios)
        #expect(natural.naturalness?.humanReference == true)
        try natural.validate()
        let decoded = try JSONDecoder().decode(EvaluationSuite.self, from: JSONEncoder().encode(natural))
        #expect(decoded == natural)
        var bad = natural
        bad.naturalness?.scenarios = ["nowhere"]
        #expect(throws: BipedError.self) { try bad.validate() }
        bad = natural
        bad.naturalness?.scenarios = ["push"]
        #expect(throws: BipedError.self) { try bad.validate() }
        #expect(throws: BipedError.self) { try EvaluationSuite.named("fly", for: character) }
    }

    /// The probe reads the box's contacts: standing, both plates carry the weight between them.
    @Test func probeReadsContactForcesFromTheSimulation() throws {
        let character = try StableBox.character()
        let suite = EvaluationTesting.suite([EvaluationTesting.scenario(seconds: 1, episodes: 1)])
        let runner = ScenarioRunner(character: character, threadCount: 1)
        let total = try runner.runEpisodes(suite.scenarios[0], push: nil, seed: 1,
                                           policy: CPUEvaluationPolicy(EvaluationTesting.constantPolicy(character), capacity: 1),
                                           recorder: nil, captureGait: true)
        let trace = try #require(total.gaitTraces.first)
        let last = try #require(trace.frames.last)
        let weight = try character.gaitScales().weight
        let carried = last.feet.map(\.normalForce).reduce(0, +)
        #expect(abs(carried - weight) < 0.05 * weight, "feet carry \(carried) N of \(weight) N")
        #expect(last.feet.allSatisfy { $0.normalForce > 0.3 * weight })
        #expect(last.feet.allSatisfy { $0.contactSlipSpeed < 0.02 })
        #expect(abs(last.trunkPitch) < 0.05 && abs(last.trunkRoll) < 0.05)
        #expect(last.limbs == nil, "the box has no arm group")
        #expect(last.actions.count == 4 && last.torques.count == 4)
        #expect(abs((total.gaitScales?.legLength ?? 0) - 0.19) < 1e-9)
    }

    /// On the humanoid the probe picks the shoulder and hip flexion hinges, signed so forward swing is positive.
    @Test func probeFindsTheHumanoidsFlexionJoints() throws {
        let character = try EvaluationCharacters.resolve("humanoid")
        let model = try character.makeModel()
        let env = try BipedVectorEnvironment(model: model, roles: character.roles, configuration: character.environment,
                                             environmentCount: 1, threadCount: 1)
        let limbs = try #require(try GaitProbe.limbJoints(character, model: model, topology: env.instance(0).settings.topology))
        let names = ["left_shoulder_flexion", "right_shoulder_flexion", "left_hip_flexion", "right_hip_flexion"]
        let addresses = try names.map { name in
            Int(model.pointer.pointee.jnt_qposadr[try model.requireID(of: .joint, named: name)])
        }
        #expect(limbs.map(\.qposAddress) == addresses)
        #expect(limbs[0].sign == limbs[2].sign && limbs[1].sign == limbs[3].sign)
        #expect(limbs[2].sign == 1, "positive hip flexion swings the thigh forward")
    }

    @Test func evaluateCommandPrintsTheNaturalnessTable() throws {
        let f = try EvaluationCommandTests.Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let output = CommandOutput()
        let status = try NeuralBipedCommands.evaluate(
            ["--policy", f.checkpointURL.path, "--character", f.characterURL.path, "--suite", "natural-locomotion",
             "--stage", "walk", "--episodes", "1"], output: output)
        #expect(status == 1)
        let text = output.text
        #expect(text.contains("Naturalness of walk-forward-slow: ") && text.contains("(needs 0.700), 0 strides, FAIL"), "\(text)")
        #expect(text.contains("Naturalness of walk-forward-fast"))
        #expect(text.contains("duty factor") && text.contains("not measured") && text.contains("0.620…0.720"))
        #expect(text.contains("Takes no complete strides, so its gait cannot be judged."))
        #expect(!text.contains("Naturalness of walk-backward"))
    }
}

@Suite struct RecordedGaitTests {
    @Test func equivalentCadenceAndTravelAreIndependentOfLegLengthAndCuts() throws {
        func gait(_ length: Double) -> [String: Double] {
            var report = ComparableGait(length: length)
            for base in [0.0, 20.0] {
                var frames = [ComparableGait.Frame]()
                for i in 0..<180 {
                    let x = base + Double(i)*length/60
                    let phase = i%60
                    let contacts = [phase >= 30, phase < 30]
                    let ankles: [SIMD3<Double>] = [0,1].map { f in
                        let height = contacts[f] ? 0.0 : 0.12 * length
                        return SIMD3(x, 0, height)
                    }
                    let angle = 0.5*sin(2*Double.pi*Double(i)/60)
                    frames.append(.init(pelvis: SIMD3(x,0,length), ankles: ankles, contacts: contacts,
                                        hipFlexion: [angle,-angle]))
                }
                report.append(frames, dt: sqrt(length)/60)
            }
            return report.metrics
        }
        let a = gait(1), b = gait(1.21)
        for key in ["strideTime", "ankleDrift", "ankleLift", "stepAsymmetry", "hipRange", "speed"] {
            let name = "gait.measured." + key
            let first = try #require(a[name]), larger = try #require(b[name])
            #expect(abs(first-larger) < 1e-8)
        }
        #expect(a["gait.measured.leftStrides"] == 4)
        #expect(a["gait.measured.rightStrides"] == 2)
        #expect(abs((a["gait.measured.ankleLift"] ?? 0) - 0.12) < 1e-8)
    }

    @Test func aMissingStrideCannotBecomeAZeroError() {
        var gait = ComparableGait(length: 1)
        let frame = ComparableGait.Frame(pelvis: .zero, ankles: [.zero,.zero],
                                         contacts: [false,false], hipFlexion: nil)
        gait.append(Array(repeating: frame, count: 100), dt: 1.0/60)
        #expect(gait.metrics["gait.measured.ankleDrift"] == nil)
        #expect(gait.metrics["gait.measured.hipRange"] == nil)
        #expect(gait.metrics["gait.measured.leftStrides"] == 0)
    }
}
