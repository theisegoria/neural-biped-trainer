import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

@Suite("Native Studio training")
struct NativeTrainingMappingTests {
    @Test("Studio writes a configuration the native trainer can validate")
    func nativeConfiguration() throws {
        var settings = StudioRunSettings()
        settings.seed = 31
        settings.budget.environmentCount = 8
        settings.budget.horizon = 16
        settings.budget.totalSteps = 100_000
        settings.budget.timeLimitHours = 0.5
        settings.budget.stopOnPass = false
        settings.optimizer.adaptiveLearningRate = false
        settings.optimizer.hiddenWidth = 128
        settings.optimizer.hiddenLayers = 2
        settings.curriculum.promotionScore = 0.9
        let data = try RunConfigurationMapping.encode(settings)
        let native = try FormatsJSON.decoder().decode(RunConfiguration.self, from: data)
        try native.validate(evaluatorAvailable: true)
        #expect(native.character == .builtIn(name: CharacterRegistry.defaultName, options: [:]))
        #expect(native.seed == 31)
        #expect(native.environmentCount == 8)
        #expect(native.ppo.stepsPerRollout == 16)
        #expect(native.ppo.minimumLearningRate == native.ppo.maximumLearningRate)
        #expect(native.ppo.network.actorHidden == [128, 128])
        #expect(native.budget.maximumMinutes == 30)
        #expect(native.budget.stopOnPass == false)
        #expect(native.curriculum[0].promotion.minimumScore == 0.9)
        #expect(native.environment.commands.forwardVelocity == -1...1)
        #expect(native.environment.rewardWeights["linearVelocityTracking"] == settings.rewards.forwardVelocity)
    }

    @Test func checkpointSelectionAcceptsOnlyKnownFileStems() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let store = CheckpointStore(run: folder.url, healthyWindow: 0)
        let known = store.healthyURL(update: 150)
        try FileManager.default.createDirectory(at: known.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data().write(to: known)
        #expect(try store.selectedURL(stem: "update-000150") == known)
        for invalid in ["../x", "update-150", "update-000151", "update-０００１５０"] {
            #expect(throws: BipedError.self) { try store.selectedURL(stem: invalid) }
        }
        #expect(HelperInvocation.evaluate(run: folder.url, checkpoint: "update-000150").arguments.suffix(2) == ["--checkpoint", "update-000150"])
    }

    @Test func createRunUsesProjectCharacter() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var project = ProjectDocument(name: "Heavy")
        try project.setCharacter("humanoid-heavy")
        #expect(throws: BipedError.self) { try project.setCharacter("missing") }
        try project.write(to: folder.url)
        #expect(try ProjectDocument.read(from: folder.url) == project)
        let run = try RunFolders.createRun(in: folder.url, settings: project.settings)
        #expect(RunConfigurationMapping.isEditableDraft(in: run))
        try RunConfigurationMapping.write(project.settings, to: run)
        let native = try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: run))
        #expect(native.character == .builtIn(name: "humanoid-heavy", options: [:]))
    }

    @Test func defaultSettingsCoverSuiteTargets() throws {
        var settings = StudioRunSettings()
        let c = try RunConfigurationMapping.configuration(settings)
        let character = try EvaluationCharacter(c.character.load(relativeTo: nil), environment: c.environment)
        let commands = c.environment.commands
        for scenario in EvaluationSuite.locomotion(for: character).scenarios {
            for segment in scenario.commands {
                #expect(commands.forwardVelocity.contains(segment.forward))
                #expect(commands.lateralVelocity.contains(segment.lateral))
                #expect(commands.yawRate.contains(segment.yawRate))
            }
        }
        settings.task.command = .forward
        #expect(settings.validate().contains { $0.severity == .warning && $0.field == "task.command" })
        #expect(!settings.hasErrors)
    }

    @Test func rewritingDraftKeepsForeignThreadCount() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let file = RunLayout.url(RunLayout.configuration, in: folder.url)
        var settings = StudioRunSettings()
        try RunConfigurationMapping.encode(settings, threadCount: 3).write(to: file)
        #expect(try RunConfiguration.read(from: file).threadCount == 3)
        #expect(RunConfigurationMapping.isEditableDraft(in: folder.url))
        settings.seed = 42
        try RunConfigurationMapping.write(settings, to: folder.url)
        #expect(try RunConfiguration.read(from: file).threadCount == 3)
    }

    @Test func nativeEditsOverrideAnOldMotionGuideInSetupAndDuplicates() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let source = try MotionExample.write(in: folder.url)
        var settings = StudioRunSettings()
        settings.referenceStride = try ReferenceStride(from: source)
        settings.task.terrainRoughness = 0.137 // Inactive on flat ground, retained only in studioSettings.
        let run = try RunFolders.createRun(in: folder.url, settings: settings, character: "humanoid-heavy")
        let file = RunLayout.url(RunLayout.configuration, in: run)
        #expect(RunConfigurationMapping.read(from: run) == settings)
        #expect(RunConfigurationMapping.isEditableDraft(in: run))

        // Edit only the native fields as a person editing run.json would.
        let original = try Data(contentsOf: file)
        var object = try #require(JSONSerialization.jsonObject(with: original) as? [String: Any])
        var environment = try #require(object["environment"] as? [String: Any])
        environment.removeValue(forKey: "referenceStride")
        object["environment"] = environment
        object["seed"] = 47
        let edited = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        try edited.write(to: file)

        let native = try RunConfiguration.read(from: file)
        let shown = try #require(RunConfigurationMapping.read(from: run))
        #expect(shown == RunConfigurationMapping.settings(from: native))
        #expect(shown.referenceStride == nil && shown.seed == 47)
        #expect(!RunConfigurationMapping.isEditableDraft(in: run))
        try RunConfigurationMapping.prepareDraft(in: run)
        let copy = try RunFolders.createRun(in: folder.url, settings: shown, character: RunConfigurationMapping.character(in: run))
        let duplicated = try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: copy))
        #expect(duplicated.character == native.character)
        #expect(duplicated.environment.referenceStride == nil && duplicated.seed == 47)
        #expect(try Data(contentsOf: file) == edited)
    }

    @Test("Unknown native and editor fields keep a draft read-only without preventing native startup")
    func futureFieldsKeepDraftReadOnly() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let file = RunLayout.url(RunLayout.configuration, in: folder.url)
        let settings = StudioRunSettings()
        let data = try RunConfigurationMapping.encode(settings, threadCount: 3)
        for key in ["environment", "studioSettings"] {
            var object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
            var nested = try #require(object[key] as? [String: Any])
            nested["futureSensor"] = ["ranges": [1, 3, 5]]
            object[key] = nested
            let original = try JSONSerialization.data(withJSONObject: object)
            try original.write(to: file)
            #expect(!RunConfigurationMapping.isEditableDraft(in: folder.url))
            #expect(throws: BipedError.self) {
                try RunConfigurationMapping.saveDraft(settings, character: nil, in: folder.url, expected: original)
            }
            try RunConfigurationMapping.prepareDraft(in: folder.url, expected: original)
            #expect(try Data(contentsOf: file) == original)
        }
    }

    @Test func invalidEditorMetadataCannotUnlockOrVetoANativeDraft() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let file = RunLayout.url(RunLayout.configuration, in: folder.url)
        let original = try RunConfigurationMapping.encode(StudioRunSettings(), threadCount: 3)
        var object = try #require(JSONSerialization.jsonObject(with: original) as? [String: Any])
        var editor = try #require(object["studioSettings"] as? [String: Any])
        var budget = try #require(editor["budget"] as? [String: Any])
        let native = try FormatsJSON.decoder().decode(RunConfiguration.self, from: original)
        for count in [0, Int.max] {
            budget["environmentCount"] = count
            editor["budget"] = budget
            object["studioSettings"] = editor
            let edited = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            try edited.write(to: file)
            #expect(RunConfigurationMapping.read(from: folder.url) == RunConfigurationMapping.settings(from: native))
            #expect(!RunConfigurationMapping.isEditableDraft(in: folder.url))
            try RunConfigurationMapping.prepareDraft(in: folder.url)
            #expect(try Data(contentsOf: file) == edited)
        }
        // A missing or malformed editor cannot make a projection editable, either.
        object["studioSettings"] = NSNull()
        try JSONSerialization.data(withJSONObject: object).write(to: file)
        #expect(!RunConfigurationMapping.isEditableDraft(in: folder.url))
        object["threadCount"] = 0
        try JSONSerialization.data(withJSONObject: object).write(to: file)
        #expect(throws: BipedError.self) { try RunConfigurationMapping.prepareDraft(in: folder.url) }
    }

    @Test func overflowingNativeBudgetsRemainReadableAndCannotStart() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let file = RunLayout.url(RunLayout.configuration, in: folder.url)
        let original = try RunConfigurationMapping.encode(StudioRunSettings(), threadCount: 3)
        var object = try #require(JSONSerialization.jsonObject(with: original) as? [String: Any])
        var ppo = try #require(object["ppo"] as? [String: Any])
        // Leave editor metadata valid and change only the native rollout.
        for (count, steps) in [(Int.max, 32), (8, Int.max)] {
            object["environmentCount"] = count
            ppo["stepsPerRollout"] = steps
            object["ppo"] = ppo
            let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            try data.write(to: file)
            let shown = try #require(RunConfigurationMapping.read(from: folder.url))
            #expect(shown.budget.environmentCount == count && shown.budget.horizon == steps)
            #expect(shown.samplesPerUpdate == nil && shown.hasErrors)
            #expect(!RunConfigurationMapping.differences([shown, StudioRunSettings()]).isEmpty)
            let checks = await LocalPreflight(helper: { folder.url }).check(shown, library: folder.url)
            #expect(checks.contains { $0.id == "settings" && $0.outcome == .fail })
            #expect(!checks.contains { $0.id == "memory" })
            #expect(!RunConfigurationMapping.isEditableDraft(in: folder.url))
            #expect(throws: BipedError.self) { try RunConfigurationMapping.prepareDraft(in: folder.url) }
            #expect(try Data(contentsOf: file) == data)
        }
    }

    @Test("Legacy drafts migrate, and native drafts retain all advanced fields")
    func drafts() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let file = RunLayout.url(RunLayout.configuration, in: folder.url)
        let legacy = RunConfigurationMapping.Document(character: "canonical-humanoid", seed: 97,
                                                       settings: StudioRunSettings(), createdBy: "old Studio")
        try FormatsJSON.write(legacy, to: file)
        try RunConfigurationMapping.prepareDraft(in: folder.url)
        #expect(try RunConfiguration.read(from: file).seed == 97)
        #expect(RunConfigurationMapping.isEditableDraft(in: folder.url))
        var native = try RunConfiguration.read(from: file)
        native.threadCount = 3
        native.checkpoints.everyUpdates = 7
        native.ppo.network.actorHidden = [128, 64]
        try native.write(to: file)
        #expect(!RunConfigurationMapping.isEditableDraft(in: folder.url))
        let original = try Data(contentsOf: file)
        try RunConfigurationMapping.prepareDraft(in: folder.url)
        #expect(try Data(contentsOf: file) == original)
        #expect(RunConfigurationMapping.read(from: folder.url)?.seed == 97)
        try Data("{}".utf8).write(to: RunLayout.url(RunLayout.status, in: folder.url))
        #expect(throws: (any Error).self) { try RunConfigurationMapping.prepareDraft(in: folder.url) }
        #expect(try Data(contentsOf: file) == original)
    }

    @Test("Draft startup and checkpoint resume have different command lines")
    func invocations() {
        let run = URL(fileURLWithPath: "/tmp/run with spaces")
        #expect(HelperInvocation.train(run: run).arguments == ["train", "--run", run.path, "--draft"])
        #expect(HelperInvocation.train(run: run, resume: true).arguments == ["train", "--run", run.path, "--resume"])
        let stopped = RunCommandContext(selection: .run(state: .stopped, helperReachable: false, hasCheckpoint: true))
        #expect(stopped.availability(.resume).isEnabled)
        let missing = RunCommandContext(selection: .run(state: .stopped, helperReachable: false, hasCheckpoint: false))
        #expect(!missing.availability(.resume).isEnabled)
    }

    @Test("Unsupported settings cannot silently start native training")
    func unsupportedSettings() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var settings = StudioRunSettings()
        settings.task.terrain = .rough
        let rough = try RunConfigurationMapping.configuration(settings)
        let check = TrainingRun.preflight(rough, evaluatorAvailable: true, options: .init(runUpdate: false))
        #expect(check.outcome != .fail, "\(check.summary)")
        let task = try BipedTrainingTask(configuration: rough, relativeTo: nil)
        #expect(task.xml.contains("<hfield"))
        let character = try rough.character.load(relativeTo: nil)
        let evaluation = try EvaluationCharacter(character, environment: rough.environment)
        #expect(EvaluationSuite.locomotion(for: evaluation).scenarios.count == 17)
        #expect(try BipedTrainingTask(configuration: rough, relativeTo: nil).xml == task.xml)
        settings.task.terrainRoughness = 0
        #expect(settings.hasErrors)
        #expect(throws: (any Error).self) { try RunConfigurationMapping.write(settings, to: folder.url) }
        settings.task.terrain = .flat
        settings.curriculum.advanceOnCompetence = false
        #expect(settings.hasErrors)
        settings.curriculum.advanceOnCompetence = true
        settings.optimizer.entropyCoefficient = 0.02
        #expect(!settings.hasErrors)
        #expect(try RunConfigurationMapping.configuration(settings).ppo.entropyCoefficient == 0.02)
    }
}
