import CryptoKit
import Foundation
import Testing
@testable import NeuralBipedKit
@testable import NeuralBipedStudio

@Suite @MainActor struct QueuedExportTests {
    @Test func snapshotSurvivesCheckpointReplacementRelaunchAndCancellation() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let run = root.appendingPathComponent("project/run")
        let store = CheckpointStore(run: run, healthyWindow: 0)
        try fm.createDirectory(at: store.folder, withIntermediateDirectories: true)
        var config = try RunConfigurationMapping.configuration(StudioRunSettings())
        let character = try config.character.load(relativeTo: run)
        try FormatsJSON.write(character, to: run.appendingPathComponent("custom.json"))
        config.character = .file(path: "custom.json")
        try config.write(to: RunLayout.url(RunLayout.configuration, in: run))
        var generator = SeededGenerator(seed: 4)
        let trainer = PPOTrainerState(configuration: config.ppo, parameters: .initial(config.ppo.network, generator: &generator),
                                     optimizer: .init(names: [], tensors: []),
                                     observationNormalizer: .init(dimension: config.ppo.network.observationCount),
                                     returnNormalizer: .init(dimension: 1), generator: generator, learningRate: 0.001,
                                     updateCount: 5, environmentSteps: 320)
        var checkpoint = Checkpoint(trainer: trainer, progress: .init(curriculum: .init(assist: 0)))
        checkpoint.progress.updatesPerformed = 5
        try checkpoint.write(to: store.latestURL)
        let original = try Data(contentsOf: store.latestURL)
        let storage = root.appendingPathComponent(".queued-exports")
        let job = try QueuedExport.snapshot(run: run, destination: run.appendingPathComponent("export"),
                                            options: .init(useBestCheckpoint: false), in: storage)
        checkpoint.progress.updatesPerformed = 6
        try checkpoint.write(to: store.latestURL)
        try fm.removeItem(at: run.appendingPathComponent("custom.json"))
        let frozen = job.folder(in: storage)
        let loaded = try PolicyLoader.load(frozen)
        #expect(loaded.checkpointUpdate == 5)
        #expect(job.digest == SHA256.hash(data: original).map { String(format: "%02x", $0) }.joined())
        #expect(loaded.checkpointSHA256 == job.digest)
        #expect(try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: frozen)).character.load(relativeTo: frozen) == character)
        #expect(try QueuedExport.load(in: storage) == [job])

        let launcher = FakeLauncher()
        let helper = HelperClient(executable: { URL(fileURLWithPath: "/bin/true") }, launcher: launcher)
        try await helper.start(.train(run: run))
        let studio = StudioModel(library: RunLibrary(root: root, watch: false), settings: AppSettings(),
                                 queue: TrainingQueue(storage: nil), helper: helper)
        await studio.library.rescan()
        studio.loadExports()
        #expect(studio.exports.first?.state == .waiting)
        #expect(await helper.computeIsIdle(checking: [run]) == false)
        studio.removeExport(job)
        #expect(try QueuedExport.load(in: storage).isEmpty)
        #expect(launcher.launches.count == 1)
        launcher.launches.first?.process.finish(0)
        #expect(try Checkpoint.read(from: store.latestURL).progress.updatesPerformed == 6)
    }
}
