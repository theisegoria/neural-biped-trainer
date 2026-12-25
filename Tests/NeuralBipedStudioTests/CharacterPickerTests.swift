import Foundation
@testable import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

@Suite("Character picker")
struct CharacterPickerTests {
    @Test("Switching a draft's character keeps its settings, and later edits and duplicates keep the character")
    func switchingADraftsCharacter() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var settings = StudioRunSettings()
        settings.seed = 11
        let run = try RunFolders.createRun(in: folder.url, settings: settings)
        #expect(RunConfigurationMapping.character(in: run) == RunConfigurationMapping.defaultCharacter)

        try RunConfigurationMapping.write(settings, to: run, replacingCharacterWith: "humanoid-fingered")
        #expect(RunConfigurationMapping.character(in: run) == "humanoid-fingered")
        #expect(RunConfigurationMapping.read(from: run) == settings)
        #expect(RunConfigurationMapping.isEditableDraft(in: run))

        settings.seed = 12
        try RunConfigurationMapping.write(settings, to: run)
        #expect(RunConfigurationMapping.character(in: run) == "humanoid-fingered")
        #expect(RunConfigurationMapping.read(from: run)?.seed == 12)

        #expect(throws: BipedError.self) { try RunConfigurationMapping.write(settings, to: run, replacingCharacterWith: "missing") }
        #expect(RunConfigurationMapping.character(in: run) == "humanoid-fingered")

        let copy = try RunFolders.createRun(in: folder.url, settings: settings, character: RunConfigurationMapping.character(in: run))
        #expect(RunConfigurationMapping.character(in: copy) == "humanoid-fingered")
    }

    @Test("Setup saves the character for a project's next runs and for a draft, and refuses stride matching on another body")
    @MainActor func studioSavesThePickedCharacter() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let project = folder.url.appendingPathComponent("Walking", isDirectory: true)
        try ProjectDocument(name: "Walking").write(to: project)
        let draft = try RunFolders.createRun(in: project, settings: StudioRunSettings())
        let source = try MotionExample.write(in: folder.url)
        let stride = try ReferenceStride(from: source)
        let studio = StudioModel(library: RunLibrary(root: folder.url, watch: false), settings: AppSettings(defaults: scratchDefaults()),
                                 queue: TrainingQueue(), helper: HelperClient(executable: { nil }, launcher: FakeLauncher()),
                                 viewerTransport: { _ in FakeViewerTransport([]) })
        await studio.library.rescan()

        studio.selection = [.project("Walking")]
        #expect(await eventually { if case .project = studio.editable?.target { true } else { false } })
        #expect(studio.editable?.character == nil)
        #expect(studio.editable?.shownCharacter == RunConfigurationMapping.defaultCharacter)
        studio.setCharacter("humanoid-heavy")
        #expect(studio.editable?.character == "humanoid-heavy")
        #expect(await eventually { (try? ProjectDocument.read(from: project))?.character == "humanoid-heavy" })

        let run = try #require(studio.library.runs.first { LibraryScanner.canonical($0.url) == LibraryScanner.canonical(draft) })
        studio.selection = [.run(run.id)]
        #expect(await eventually { if case .draftRun = studio.editable?.target { true } else { false } })
        #expect(studio.editable?.character == RunConfigurationMapping.defaultCharacter)

        studio.updateSettings { $0.referenceStride = stride }
        #expect(await eventually { RunConfigurationMapping.read(from: draft)?.referenceStride == stride })
        studio.setCharacter("humanoid-minimal")
        #expect(await eventually { RunConfigurationMapping.character(in: draft) == "humanoid-minimal" })
        #expect(RunConfigurationMapping.read(from: draft)?.referenceStride == stride)
        studio.setCharacter("reference-humanoid")
        #expect(studio.editable?.character == "humanoid-minimal")
        studio.updateSettings { $0.referenceStride = nil }
        #expect(await eventually { RunConfigurationMapping.read(from: draft)?.referenceStride == nil })
        #expect(RunConfigurationMapping.isEditableDraft(in: draft))
        #expect(studio.errors.count == 1)
        studio.selection = []
    }

    /// NBU-16: Studio's memory check is the same for every character, so check what it stands for against the kit's
    /// estimate for the two largest bodies at 1,024 environments.
    @Test("The largest characters fit the memory checks at 1,024 environments",
          arguments: ["humanoid", "humanoid-heavy", "humanoid-fingered"])
    func largestCharactersFitTheMemoryChecks(character: String) async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var settings = StudioRunSettings()
        settings.budget.environmentCount = 1024
        let configuration = try RunConfigurationMapping.configuration(settings, character: character, threadCount: 8)
        let task = try BipedTrainingTask(configuration: configuration, relativeTo: nil)
        let sizes = try TrainingRun.sizes(configuration, task: task, mirror: task.mirror != nil)
        let network = configuration.ppo.network
        let studioBytesPerSample = LocalPreflight.bytesPerSample
        let kitRolloutBytesPerSample = Double(4 * (network.observationCount + 2 * network.actionCount + 10) * (task.mirror != nil ? 2 : 1))
        print("NBU-16 \(character): observations \(network.observationCount), actions \(network.actionCount), "
              + "samples per update \(sizes.samplesPerUpdate), kit estimate \(sizes.estimatedMemoryBytes / 1_000_000) MB "
              + "of a \(sizes.memoryBudgetBytes / 1_000_000) MB budget, rollout bytes per sample: kit "
              + "\(Int(kitRolloutBytesPerSample)), Studio \(Int(studioBytesPerSample))")
        #expect(sizes.environmentCount == 1024)
        #expect(sizes.estimatedMemoryBytes <= sizes.memoryBudgetBytes)
        let checks = await LocalPreflight(helper: { nil }, physicalMemory: 24 << 30).check(settings, library: folder.url)
        #expect(checks.first { $0.id == "memory" }?.outcome == .pass)
    }
}

@MainActor
@Suite("Project safeguards")
struct ProjectSafetyTests {
    private func studio(_ root: URL, launcher: FakeLauncher, storage: URL? = nil) -> StudioModel {
        let helper = HelperClient(executable: { root.appendingPathComponent("fake-helper") }, launcher: launcher)
        return StudioModel(library: RunLibrary(root: root, watch: false), settings: AppSettings(defaults: scratchDefaults()),
                           queue: TrainingQueue(storage: storage), helper: helper, viewerTransport: { _ in FakeViewerTransport([]) })
    }

    @Test("A delayed draft edit cannot replace changed run settings, recreate them or edit a started run",
          arguments: ["replaced", "deleted", "started"])
    func draftChangesDuringSave(_ change: String) async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let project = try RunFolders.createProject(named: "Walking", in: folder.url)
        let run = try RunFolders.createRun(in: project, settings: StudioRunSettings())
        let file = RunLayout.url(RunLayout.configuration, in: run)
        let original = try Data(contentsOf: file)
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher)
        defer { model.selection = []; launcher.launches.forEach { $0.process.finish(0) } }
        await model.library.rescan()
        let row = try #require(model.library.runs.first)
        model.selection = [.run(row.id)]
        try #require(await eventually { model.editable?.target == .draftRun(row.url) })
        model.updateSettings { $0.seed = 85 }
        model.train()
        let plan = try #require(model.preflight?.plan)
        // No suspension before the external edit. The save task has not started yet.
        switch change {
        case "replaced":
            var advanced = try RunConfiguration.read(from: file)
            advanced.checkpoints.everyUpdates = 7
            try advanced.write(to: file)
        case "deleted":
            try FileManager.default.removeItem(at: file)
        default:
            try FileManager.default.createDirectory(at: RunLayout.url(RunLayout.checkpoints, in: run),
                                                    withIntermediateDirectories: false)
        }
        let expected = try? Data(contentsOf: file)
        await model.settingsSave?.value
        #expect((try? Data(contentsOf: file)) == expected)
        #expect(model.session?.draftSaveIssue != nil)
        #expect(!model.availability(.train).isEnabled)
        // Even restoring the prior bytes cannot turn a failed edit into an approved start.
        if change == "replaced" { try original.write(to: file, options: .atomic) }
        let started = await model.execute(plan)
        #expect(started == nil && launcher.launches.isEmpty)
    }

    @Test("Draft confirmation follows the saved revision and preserves newer external settings")
    func draftPreflightRevision() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let project = try RunFolders.createProject(named: "Walking", in: folder.url)
        let run = try RunFolders.createRun(in: project, settings: StudioRunSettings())
        let file = RunLayout.url(RunLayout.configuration, in: run)
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher)
        defer { model.selection = []; launcher.launches.forEach { $0.process.finish(0) } }
        await model.library.rescan()
        let row = try #require(model.library.runs.first)
        model.selection = [.run(row.id)]
        try #require(await eventually { model.editable?.target == .draftRun(row.url) })
        model.updateSettings { $0.seed = 42 }
        await model.settingsSave?.value
        #expect(try RunConfiguration.read(from: file).seed == 42)
        model.train()
        let old = try #require(model.preflight?.plan)
        model.cancelPreflight()
        model.updateSettings { $0.seed = 85 }
        let stale = await model.execute(old)
        #expect(stale == nil && launcher.launches.isEmpty)
        #expect(try RunConfiguration.read(from: file).seed == 85)
        model.train()
        let current = try #require(model.preflight?.plan)
        var advanced = try RunConfiguration.read(from: file)
        advanced.checkpoints.everyUpdates = 7
        try advanced.write(to: file)
        let replacement = try Data(contentsOf: file)
        let changed = await model.execute(current)
        #expect(changed == nil && launcher.launches.isEmpty)
        #expect(try Data(contentsOf: file) == replacement)

        // Reselecting a valid advanced draft explicitly accepts its read-only configuration.
        model.selection = []
        model.selection = [.run(row.id)]
        try #require(await eventually { model.editable?.target == .nativeDraft(row.url) })
        model.train()
        let reviewed = try #require(model.preflight?.plan)
        let started = await model.execute(reviewed)
        #expect(started == row.url && launcher.launches.count == 1)
        #expect(try Data(contentsOf: file) == replacement)
    }

    @Test("Project files with unknown fields or unsupported versions survive editing and launch attempts")
    func unsupportedProjectFiles() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let project = try RunFolders.createProject(named: "Walking", in: folder.url)
        let file = ProjectDocument.url(in: project)
        let original = try Data(contentsOf: file)
        let fields = try #require(JSONSerialization.jsonObject(with: original) as? [String: Any])
        var settings = try #require(fields["settings"] as? [String: Any])
        var task = try #require(settings["task"] as? [String: Any])
        task["newSensor"] = ["count": 9]
        settings["task"] = task
        func adding(_ key: String, _ value: Any) throws -> Data {
            var copy = fields
            copy[key] = value
            return try JSONSerialization.data(withJSONObject: copy)
        }
        let cases = try [Data("{".utf8), adding("schema", "neural-biped-studio-project/2"),
                         adding("character", "unknown-future-body"), adding("author", "User notes"), adding("settings", settings)]
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher)
        defer { model.selection = []; launcher.launches.forEach { $0.process.finish(0) } }
        await model.library.rescan()
        for data in cases {
            try data.write(to: file, options: .atomic)
            model.selection = [.project("Walking")]
            #expect(await eventually { model.projectIssue != nil || model.editable != nil })
            #expect(model.projectIssue != nil && model.editable == nil)
            #expect(!model.availability(.train).isEnabled && !model.canCreateRun)
            model.updateSettings { $0.seed = 88 }
            model.setCharacter("humanoid-heavy")
            model.train()
            model.newRun()
            model.enqueueCurrentProject()
            await model.settingsSave?.value
            #expect(model.preflight == nil && model.queue.jobs.isEmpty)
            #expect(throws: BipedError.self) { try RunFolders.createRun(in: project, settings: StudioRunSettings()) }
            #expect(throws: BipedError.self) { try ProjectDocument(name: "Walking").write(to: project) }
            #expect(try Data(contentsOf: file) == data)
            #expect(try FileManager.default.contentsOfDirectory(atPath: project.path) == ["project.json"])
            model.selection = []
        }
        #expect(launcher.launches.isEmpty)
        // A duplicate or motion draft with a specified character consumes no project defaults.
        let before = try Data(contentsOf: file)
        let run = try RunFolders.createRun(in: project, settings: StudioRunSettings(), character: "humanoid-heavy")
        #expect(RunConfigurationMapping.character(in: run) == "humanoid-heavy")
        #expect(try Data(contentsOf: file) == before)
    }

    @Test("Changed metadata blocks the pending write and an earlier training plan")
    func projectChangesAfterSelection() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let project = try RunFolders.createProject(named: "Walking", in: folder.url)
        let original = try ProjectDocument.read(from: project)
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher)
        defer { model.selection = []; launcher.launches.forEach { $0.process.finish(0) } }
        await model.library.rescan()
        model.selection = [.project("Walking")]
        try #require(await eventually { model.canCreateRun })
        let file = ProjectDocument.url(in: project)
        model.updateSettings { $0.seed = 85 }
        // Main-actor synchronous replacement precedes the save task's first opportunity to run.
        let replacement = Data(#"{"schema":"neural-biped-studio-project/2","notes":"keep"}"#.utf8)
        try replacement.write(to: file, options: .atomic)
        await model.settingsSave?.value
        #expect(model.projectIssue != nil && !model.availability(.train).isEnabled)
        #expect(try Data(contentsOf: file) == replacement)
        var changed = original
        changed.settings.seed = 17
        try FormatsJSON.write(changed, to: file)
        let started = await model.execute(.newRun(project: project, settings: original.settings, expected: original))
        #expect(started == nil && launcher.launches.isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: project.path) == ["project.json"])
        #expect(try ProjectDocument.read(from: project) == changed)
    }

    @Test("Legacy jobs missing project.json stay on hold while the next valid project uses its own character")
    func legacyQueueMissingDocument() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let storage = folder.url.appendingPathComponent("queue.json")
        let first = try RunFolders.createProject(named: "Lost settings", in: folder.url)
        let second = try RunFolders.createProject(named: "Heavy", in: folder.url)
        var saved = try ProjectDocument.read(from: second)
        saved.character = "humanoid-heavy"
        try FormatsJSON.write(saved, to: ProjectDocument.url(in: second))
        let jobs = [QueueJob(project: first, overrides: JobOverrides(seed: 42), state: .running),
                    QueueJob(project: second, overrides: JobOverrides(seed: 87))]
        let data = try JSONEncoder().encode(jobs)
        #expect(!String(decoding: data, as: UTF8.self).contains("requiresProjectFile"))
        try data.write(to: storage)
        try FileManager.default.removeItem(at: ProjectDocument.url(in: first))
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher, storage: storage)
        defer { launcher.launches.forEach { $0.process.finish(0) } }
        await model.queue.load()
        model.queue.isProcessing = true
        await model.advanceQueue()
        #expect(model.queue.jobs.map(\.state) == [.waiting, .running])
        #expect(try FileManager.default.contentsOfDirectory(atPath: first.path).isEmpty)
        #expect(model.queue.jobs.first?.overrides.seed == 42)
        #expect(model.queue.running?.requiresProjectFile == true)
        let run = try #require(model.queue.running?.run)
        #expect(launcher.launches.count == 1)
        #expect(RunConfigurationMapping.character(in: run) == "humanoid-heavy")
        #expect(RunConfigurationMapping.read(from: run)?.seed == 87)
        await model.queue.waitForPendingSave()
        let reopened = TrainingQueue(storage: storage)
        await reopened.load()
        #expect(reopened.jobs.map(\.needsProjectReview) == [true, false])
        #expect(reopened.next?.id == jobs[1].id)
    }

    @Test("Reviewing a legacy queue keeps job overrides and never starts a run on its own")
    func legacyReview() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let storage = folder.url.appendingPathComponent("queue.json")
        let project = try RunFolders.createProject(named: "Loose", in: folder.url)
        let file = ProjectDocument.url(in: project)
        let stored = try Data(contentsOf: file)
        try FileManager.default.removeItem(at: file)
        let jobs = [QueueJob(project: project, overrides: JobOverrides(seed: 49)),
                    QueueJob(project: project, overrides: JobOverrides(seed: 79))]
        try JSONEncoder().encode(jobs).write(to: storage)
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher, storage: storage)
        defer { launcher.launches.forEach { $0.process.finish(0) } }
        await model.queue.load()
        model.queue.isProcessing = true
        model.queue.resolveProject(jobs[0].id, requireFile: false)
        await model.advanceQueue()
        #expect(!model.queue.isProcessing && model.queue.next == nil)
        model.queue.clearCompleted()
        #expect(model.queue.jobs == jobs)
        model.queue.resolveProject(jobs[0].id, requireFile: true)
        model.queue.resolveProject(jobs[0].id, requireFile: false)
        model.queue.resolveProject(jobs[1].id, requireFile: false)
        await model.queue.waitForPendingSave()
        let resumed = studio(folder.url, launcher: launcher, storage: storage)
        await resumed.queue.load()
        #expect(resumed.queue.jobs.map(\.id) == jobs.map(\.id))
        #expect(resumed.queue.jobs.map(\.requiresProjectFile) == [true, false])
        #expect(launcher.launches.isEmpty)
        resumed.queue.isProcessing = true
        await resumed.advanceQueue()
        await resumed.queue.waitForPendingSave()
        #expect(resumed.queue.jobs.map(\.state) == [.failed, .running])
        let run = try #require(resumed.queue.running?.run)
        #expect(launcher.launches.count == 1)
        #expect(RunConfigurationMapping.read(from: run)?.seed == 79)
        #expect(!FileManager.default.fileExists(atPath: file.path))
        try stored.write(to: file)
        let reopened = TrainingQueue(storage: storage)
        await reopened.load()
        #expect(reopened.next?.requiresProjectFile == true)
    }

    @Test("Legacy jobs pin a project seen when loading and reject a later deletion")
    func legacyPinning() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let storage = folder.url.appendingPathComponent("queue.json")
        let project = try RunFolders.createProject(named: "Original", in: folder.url)
        try JSONEncoder().encode([QueueJob(project: project)]).write(to: storage)
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher, storage: storage)
        defer { launcher.launches.forEach { $0.process.finish(0) } }
        await model.queue.load()
        #expect(model.queue.next?.requiresProjectFile == true)
        try FileManager.default.removeItem(at: ProjectDocument.url(in: project))
        model.queue.isProcessing = true
        await model.advanceQueue()
        await model.queue.waitForPendingSave()
        #expect(model.queue.jobs.map(\.state) == [.failed])
        #expect(launcher.launches.isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: project.path).isEmpty)
    }

    @Test("Missing queued projects fail in order and the next job uses the newly saved character")
    func queuedProjectSafety() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher)
        defer { model.selection = []; launcher.launches.forEach { $0.process.finish(0) } }
        let missing = try RunFolders.createProject(named: "Moved", in: folder.url)
        let stripped = try RunFolders.createProject(named: "No Settings", in: folder.url)
        let corrupt = try RunFolders.createProject(named: "Broken", in: folder.url)
        let good = try RunFolders.createProject(named: "Walking", in: folder.url)
        for url in [missing, stripped, corrupt] { model.queue.add(project: url) }
        let fm = FileManager.default
        try fm.moveItem(at: missing, to: folder.url.appendingPathComponent("Renamed"))
        try fm.removeItem(at: ProjectDocument.url(in: stripped))
        try Data("{".utf8).write(to: ProjectDocument.url(in: corrupt))
        await model.library.rescan()
        model.selection = [.project("Walking")]
        try #require(await eventually { model.canCreateRun })
        model.updateSettings { $0.seed = 33 }
        model.setCharacter("humanoid-heavy")
        model.enqueueCurrentProject(overrides: JobOverrides(seed: 77))
        model.queue.isProcessing = true
        await model.advanceQueue()
        #expect(model.queue.jobs.map(\.state) == [.failed, .failed, .failed, .running])
        #expect(!fm.fileExists(atPath: missing.path))
        #expect(try fm.contentsOfDirectory(atPath: stripped.path).isEmpty)
        #expect(try fm.contentsOfDirectory(atPath: corrupt.path) == ["project.json"])
        #expect(try Data(contentsOf: ProjectDocument.url(in: corrupt)) == Data("{".utf8))
        #expect(try ProjectDocument.read(from: good).settings.seed == 33)
        let run = try #require(model.queue.running?.run)
        #expect(launcher.launches.count == 1)
        #expect(RunConfigurationMapping.character(in: run) == "humanoid-heavy")
        #expect(RunConfigurationMapping.read(from: run)?.seed == 77)
    }

    @Test("Removing a default project file cannot turn its preflight or queued job into a loose run")
    func removedAfterSelection() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let launcher = FakeLauncher(), model = studio(folder.url, launcher: launcher)
        defer { model.selection = []; launcher.launches.forEach { $0.process.finish(0) } }
        let project = try RunFolders.createProject(named: "Walking", in: folder.url)
        await model.library.rescan()
        model.selection = [.project("Walking")]
        try #require(await eventually { model.canCreateRun })
        let before = try ProjectDocument.read(from: project)
        try FileManager.default.removeItem(at: ProjectDocument.url(in: project))
        model.enqueueCurrentProject()
        #expect(model.queue.next?.requiresProjectFile == true)
        model.queue.isProcessing = true
        await model.advanceQueue()
        #expect(model.queue.jobs.map(\.state) == [.failed])
        let started = await model.execute(.newRun(project: project, settings: before.settings, expected: before))
        #expect(started == nil && launcher.launches.isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: project.path).isEmpty)
    }

    @Test("A saved NaN can be corrected without losing external edits to notes")
    func repairNonfiniteProject() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var project = ProjectDocument(name: "Walk", notes: "Caf\u{00e9}")
        project.settings.task.targetSpeed = .nan
        try project.write(to: folder.url)
        let editor = try ProjectEditor(project: folder.url)
        var corrected = editor.initial.settings
        corrected.task.targetSpeed = 1
        try await editor.save(corrected, character: nil)
        var external = try ProjectDocument.read(from: folder.url)
        #expect(external.settings.task.targetSpeed == 1)
        external.notes = "Cafe\u{0301}"
        let file = ProjectDocument.url(in: folder.url)
        try FormatsJSON.write(external, to: file)
        let updated = try Data(contentsOf: file)
        await #expect(throws: BipedError.self) { try await editor.save(corrected, character: nil) }
        #expect(try Data(contentsOf: file) == updated)
    }

    @Test("Existing loose folders and explicit null project options remain editable")
    func looseAndNullableProjects() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let file = ProjectDocument.url(in: folder.url)
        let editor = try ProjectEditor(project: folder.url)
        #expect(!FileManager.default.fileExists(atPath: file.path))
        try await editor.save(StudioRunSettings(), character: nil)
        let original = try Data(contentsOf: file)
        var fields = try #require(JSONSerialization.jsonObject(with: original) as? [String: Any])
        var settings = try #require(fields["settings"] as? [String: Any])
        var task = try #require(settings["task"] as? [String: Any])
        var curriculum = try #require(settings["curriculum"] as? [String: Any])
        fields["notes"] = "歩行"
        fields["character"] = NSNull()
        settings["gaitClock"] = NSNull()
        settings["referenceStride"] = NSNull()
        task["senseTerrain"] = NSNull()
        task["layoutSeed"] = NSNull()
        curriculum["restoreStageBest"] = NSNull()
        settings["task"] = task
        settings["curriculum"] = curriculum
        fields["settings"] = settings
        try JSONSerialization.data(withJSONObject: fields).write(to: file, options: .atomic)
        let reopened = try ProjectEditor(project: folder.url)
        var edited = reopened.initial.settings
        edited.seed = 99
        try await reopened.save(edited, character: "humanoid-heavy")
        let saved = try ProjectDocument.read(from: folder.url)
        #expect(saved.notes == "歩行" && saved.character == "humanoid-heavy" && saved.settings == edited)
    }
}
