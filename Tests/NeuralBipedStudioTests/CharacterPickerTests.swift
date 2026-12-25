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
        #expect(await eventually { ProjectDocument.read(from: project).character == "humanoid-heavy" })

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
