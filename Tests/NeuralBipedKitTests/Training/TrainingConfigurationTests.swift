import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct TrainingConfigurationTests {
    @Test func defaultsComeFromTheCharacterAndRoundTrip() throws {
        let configuration = try RunConfiguration.defaults(character: .builtIn(name: "reference-humanoid", options: [:]),
                                                          environmentCount: 8, threadCount: 2, seed: 3)
        let summary = try CharacterDescription.canonicalHumanoid().summary
        #expect(configuration.ppo.network.actorHidden == [summary.suggestedHiddenWidth, summary.suggestedHiddenWidth])
        #expect(configuration.environment.actionScale == summary.suggestedActionScale)
        #expect(configuration.ppo.network.actionCount == 97)
        #expect(configuration.curriculum.count == 3)
        #expect(configuration.curriculum.last?.assist == .off)
        #expect(configuration.issues(evaluatorAvailable: false).isEmpty)

        let url = TrainingFixtures.folder("config").appendingPathComponent("run.json")
        try configuration.write(to: url)
        #expect(try RunConfiguration.read(from: url) == configuration)
    }

    @Test func validationNamesTheSettingAndTheFix() {
        var c = TrainingFixtures.cueConfiguration(updates: 4)
        #expect(c.issues(evaluatorAvailable: false).isEmpty)

        c.environment.rewardWeights["walkingNicely"] = 1
        c.ppo.minibatchCount = 5
        c.budget = RunBudget(maximumSamples: 0, maximumMinutes: nil)
        c.environment.assistStrength = 0.5
        let issues = c.issues(evaluatorAvailable: false)
        let fields = Set(issues.map(\.field))
        #expect(issues.contains { $0.field == "environment" && $0.message.contains("walkingNicely") && $0.fix?.contains("linearVelocityTracking") == true })
        #expect(issues.contains { $0.field == "ppo.minibatchCount" && $0.fix?.contains("Use 4 minibatches") == true })
        #expect(fields.contains("budget.maximumSamples"))
        #expect(fields.contains("environment.assistStrength"))
        #expect(throws: BipedError.self) { try c.validate(evaluatorAvailable: false) }

        var none = TrainingFixtures.cueConfiguration(updates: 4)
        none.budget = RunBudget(maximumSamples: nil, maximumMinutes: nil)
        #expect(none.issues(evaluatorAvailable: false).contains { $0.field == "budget" })
    }

    @Test func impossibleCurriculaAreRejected() {
        var c = TrainingFixtures.cueConfiguration(updates: 4)
        c.curriculum = [
            CurriculumStage(name: "first", assist: AssistSchedule(start: 0.5, end: 0.8), promotion: PromotionRule()),
            CurriculumStage(name: "first", promotion: PromotionRule(fallback: TrainingThresholds(minimumMeanEpisodeLength: 1e9))),
            CurriculumStage(name: "last", assist: AssistSchedule(start: 0.2, end: 0)),
        ]
        let issues = c.issues(evaluatorAvailable: false)
        #expect(issues.contains { $0.field == "curriculum[0].assist" && $0.message.contains("anneal downwards") })
        #expect(issues.contains { $0.field == "curriculum[0].promotion" && $0.message.contains("never be passed") })
        #expect(issues.contains { $0.field == "curriculum[1].name" })
        #expect(issues.contains { $0.field == "curriculum[1].promotion.fallback.minimumMeanEpisodeLength" })
        #expect(issues.contains { $0.field == "curriculum[2].assist" && $0.message.contains("final stage") })
        // With an evaluator, stages without fallback thresholds can be passed.
        #expect(!c.issues(evaluatorAvailable: true).contains { $0.field == "curriculum[0].promotion" })
    }

    @Test func unknownBuiltInCharacterListsTheAvailableOnes() {
        #expect {
            _ = try CharacterSource.builtIn(name: "humanoid-x", options: [:]).load(relativeTo: nil)
        } throws: { error in
            (error as? BipedError)?.recovery?.contains("reference-humanoid") == true
        }
        #expect(throws: BipedError.self) {
            _ = try CharacterSource.builtIn(name: "reference-humanoid", options: ["height": 2]).load(relativeTo: nil)
        }
    }

    @Test func oversizedRolloutsFailNativeValidationAndPreflightWithoutAllocating() {
        for (count, steps) in [(Int.max, 32), (8, Int.max)] {
            var c = TrainingFixtures.cueConfiguration(updates: 4)
            c.environmentCount = count
            c.ppo.stepsPerRollout = steps
            let issues = c.issues(evaluatorAvailable: false)
            #expect(issues.contains { $0.field == "ppo.stepsPerRollout" && $0.severity == .error })
            #expect(!issues.contains { $0.field == "budget.maximumSamples" || $0.field == "ppo.minibatchCount" })
            #expect(throws: BipedError.self) { try c.validate(evaluatorAvailable: false) }
            let report = TrainingRun.preflight(c, task: CueTask(), options: PreflightOptions(runUpdate: false))
            #expect(report.outcome == .fail && report.sizes == nil)
            #expect(!report.checks.contains { $0.name == "environments" && $0.outcome == .pass })
        }
        // The sample count itself fits, but its storage in bytes does not.
        var c = TrainingFixtures.cueConfiguration(updates: 4)
        c.environmentCount = 8
        c.ppo.stepsPerRollout = Int.max / 16
        let report = TrainingRun.preflight(c, task: CueTask(), options: PreflightOptions(runUpdate: false))
        #expect(report.sizes == nil)
        #expect(report.checks.contains { $0.name == "memory" && $0.outcome == .fail })
    }

    @Test func preflightWithoutTheGPUReportsConfigurationAndSizes() {
        var c = TrainingFixtures.cueConfiguration(updates: 4)
        c.ppo.minibatchCount = 7
        let report = TrainingRun.preflight(c, task: CueTask(), options: PreflightOptions(runUpdate: false))
        #expect(report.outcome == .fail)
        #expect(report.checks.contains { $0.name == "configuration" && $0.message.contains("ppo.minibatchCount") })
        #expect(report.sizes?.samplesPerUpdate == 256)
        #expect(report.sizes?.mirrorSymmetry == true)

        var tight = TrainingFixtures.cueConfiguration(updates: 4)
        tight.memoryBudgetBytes = 1000
        let memory = TrainingRun.preflight(tight, task: CueTask(), options: PreflightOptions(runUpdate: false))
        #expect(memory.checks.contains { $0.name == "memory" && $0.outcome == .fail && $0.fix?.contains("environments") == true })

        let good = TrainingRun.preflight(TrainingFixtures.cueConfiguration(updates: 4), task: CueTask(),
                                         options: PreflightOptions(runUpdate: false))
        #expect(good.outcome == .pass)
        #expect(good.checks.contains { $0.name == "environments" && $0.outcome == .pass })
    }
}

@Suite struct TrainingCharacterBridgeTests {
    /// The default batch is large (see `RunConfiguration.defaultEnvironmentCount`), and its memory estimate counts the
    /// arena a biped uses, not the address space MuJoCo reserves for it, so the default fits the default budget.
    @Test func theDefaultBatchFitsTheDefaultMemoryBudget() throws {
        let configuration = try RunConfiguration.defaults(character: .builtIn(name: "reference-humanoid", options: [:]))
        #expect(configuration.environmentCount == 1024)
        #expect(configuration.issues(evaluatorAvailable: true).filter { $0.severity == .error }.isEmpty)
        let task = try BipedTrainingTask(configuration: configuration, relativeTo: nil)
        #expect(task.bytesPerEnvironment > 50_000)
        #expect(task.bytesPerEnvironment < 2_000_000)
        let sizes = try TrainingRun.sizes(configuration, task: task, mirror: task.mirror != nil)
        #expect(sizes.samplesPerUpdate == 24_576)
        #expect(sizes.estimatedMemoryBytes < 3_000_000_000)
    }

    @Test func referenceHumanoidRolesAndMirrorMaps() throws {
        let character = try CharacterDescription.canonicalHumanoid()
        let roles = try CharacterRoles(character: character)
        print("Reference humanoid roles: root \(roles.rootBody), feet \(roles.footBodies), height \(roles.nominalHeight), "
              + "up \(roles.upAxis), forward \(roles.forwardAxis), \(roles.mirrorPairs.count) mirror pairs")
        #expect(roles.rootBody == "pelvis")
        #expect(roles.upAxis == SIMD3(0, 0, 1))
        #expect(abs(roles.forwardAxis.y + 1) < 1e-9)
        #expect(roles.footBodies == ["left_foot", "right_foot"])
        #expect(abs((roles.upAxis * roles.forwardAxis).sum()) < 1e-9)
        #expect(abs(roles.forwardAxis.z) < 1e-9)
        #expect(!roles.mirrorPairs.isEmpty)

        let task = try BipedTrainingTask(character: character, simulation: SimulationOptions())
        let mirror = try #require(task.mirror)
        #expect(mirror.observation.count == task.observationCount)
        #expect(mirror.action.count == task.actionCount)
        for map in [mirror.observation, mirror.action] {
            for i in 0..<map.count {
                // An involution: mirroring twice is the identity.
                #expect(map.indices[map.indices[i]] == i)
                #expect(map.signs[i] * map.signs[map.indices[i]] == 1)
            }
        }
        #expect(mirror.action.indices == character.summary.mirrorPermutation)
        #expect(mirror.action.signs == character.summary.mirrorSigns)
        let header = try #require(task.frameHeader)
        #expect(header.bodyNames.first == "world")
        #expect(header.shapes.count == character.geoms.count)
    }
}
