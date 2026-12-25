import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct TrainingCheckpointTests {
    /// A learner state with every field away from its default, built without the GPU.
    static func checkpoint(update: Int, healthy: Bool = true, seed: UInt64 = 5) -> Checkpoint {
        let configuration = TrainingFixtures.cueConfiguration(updates: 4).ppo
        var generator = SeededGenerator(seed: seed)
        let parameters = ActorCriticParameters.initial(configuration.network, generator: &generator)
        var observations = RunningNormalizer(dimension: 2)
        observations.update(batch: [1, 0.1, -1, 0.3, 1, 0.7], rows: 3)
        var returns = RunningNormalizer(dimension: 1)
        returns.update(batch: [0.25, -3.5], rows: 2)
        let optimizer = OptimizerState(names: ["m.actor.0", "v.actor.0", "powers"],
                                       tensors: [[0.1, -0.2, 1e-9], [1e-12, 3, 0], [0.9, 0.999]])
        let trainer = PPOTrainerState(configuration: configuration, parameters: parameters, optimizer: optimizer,
                                      observationNormalizer: observations, returnNormalizer: returns, generator: generator,
                                      learningRate: 2.5e-4, updateCount: update, environmentSteps: update * 256)
        var progress = RunProgress(curriculum: CurriculumState(assist: 0.35))
        progress.updatesPerformed = update
        progress.discardedSamples = 512
        progress.elapsedSeconds = 12.5
        progress.bestEvaluationScore = 0.75
        progress.bestEvaluationRank = 1.75
        progress.recentReturns = [-1.5, -0.25]
        progress.evaluations = 3
        progress.healthy = healthy
        return Checkpoint(trainer: trainer, progress: progress)
    }

    @Test func stageBestSurvivesPruningAndRequiresAnEligibleScore() throws {
        let folder = TrainingFixtures.folder("stage-best-store")
        let store = CheckpointStore(run: folder, healthyWindow: 0)
        var checkpoint = Self.checkpoint(update: 12)
        try store.save(checkpoint)
        checkpoint.progress.latestEvaluationScore = 0.5
        try checkpoint.write(to: store.stageBestURL(0))
        try store.prune()
        var progress = checkpoint.progress
        #expect(try store.stageBest(for: 0, progress: progress) == nil)
        progress.stageBestScores = [0: 0.5]
        #expect(try store.stageBest(for: 0, progress: progress)?.trainer == checkpoint.trainer)
        progress.updatesPerformed = 11
        #expect(try store.stageBest(for: 0, progress: progress) == nil)
        let legacy = Data(#"{"scoreBelow":0.25,"consecutiveEvaluations":3}"#.utf8)
        #expect(try FormatsJSON.decoder().decode(DemotionRule.self, from: legacy).restoreStageBest == nil)
    }

    @Test func archiveRoundTripIsExact() throws {
        let original = Self.checkpoint(update: 7)
        let url = TrainingFixtures.folder("checkpoint").appendingPathComponent("c.nbcheckpoint")
        try original.write(to: url)
        let restored = try Checkpoint.read(from: url)
        #expect(restored == original)
        #expect(restored.trainer.environmentSeed == original.trainer.environmentSeed)
        // The random generator continues where it was.
        var a = original.trainer.generator, b = restored.trainer.generator
        #expect((0..<4).map { _ in a.next() } == (0..<4).map { _ in b.next() })
    }

    @Test func storeKeepsAWindowOfHealthyCheckpointsAndLatest() throws {
        let run = TrainingFixtures.folder("store")
        let store = CheckpointStore(run: run, healthyWindow: 3)
        for update in 1...6 { try store.save(Self.checkpoint(update: update, healthy: update != 5)) }
        #expect(store.healthyCheckpoints().map(\.update) == [3, 4, 6])
        #expect(try Checkpoint.read(from: store.latestURL).progress.updatesPerformed == 6)
        #expect(store.newestHealthy()?.checkpoint.progress.updatesPerformed == 6)
        #expect(store.newestHealthy(notAfter: 5)?.checkpoint.progress.updatesPerformed == 4)
        try store.saveBest(Self.checkpoint(update: 4))
        #expect(try Checkpoint.read(from: store.bestURL).progress.updatesPerformed == 4)
    }

    @Test func rotationPreservesFoldersLinksBackupsAndDamagedFiles() throws {
        let fm = FileManager.default, run = TrainingFixtures.folder("rotation")
        defer { try? fm.removeItem(at: run) }
        let store = CheckpointStore(run: run, healthyWindow: 1)
        try store.save(Self.checkpoint(update: 2))
        let directory = store.healthyURL(update: 1)
        try fm.createDirectory(at: directory, withIntermediateDirectories: false)
        let note = directory.appendingPathComponent("notes.txt")
        let text = Data("Keep my notes".utf8)
        try text.write(to: note)
        let backup = store.folder.appendingPathComponent("update-3.nbcheckpoint")
        try Self.checkpoint(update: 3).write(to: backup)
        let external = run.appendingPathComponent("original.nbcheckpoint")
        try Self.checkpoint(update: 5).write(to: external)
        let link = store.healthyURL(update: 5)
        try fm.createSymbolicLink(at: link, withDestinationURL: external)
        let hardLink = store.healthyURL(update: 6)
        try fm.linkItem(at: external, to: hardLink)
        let damaged = store.healthyURL(update: 9)
        try text.write(to: damaged)
        try store.save(Self.checkpoint(update: 4))
        try store.prune()
        #expect(store.healthyCheckpoints().map(\.update) == [4])
        #expect(!fm.fileExists(atPath: store.healthyURL(update: 2).path))
        // A zero-size window remains valid and must remove only the real snapshot.
        try CheckpointStore(run: run, healthyWindow: 0).prune()
        #expect(!fm.fileExists(atPath: store.healthyURL(update: 4).path))
        #expect(try Data(contentsOf: note) == text)
        #expect(try Data(contentsOf: damaged) == text)
        #expect(try Checkpoint.read(from: backup).progress.updatesPerformed == 3)
        #expect(try fm.destinationOfSymbolicLink(atPath: link.path) == external.path)
        #expect(try Data(contentsOf: hardLink) == Data(contentsOf: external))
        #expect(try Checkpoint.read(from: store.latestURL).progress.updatesPerformed == 4)
    }

    @Test func rotationChecksLogicalSizeBeforeReadingASparseArchive() throws {
        let run = TrainingFixtures.folder("sparse")
        defer { try? FileManager.default.removeItem(at: run) }
        let store = CheckpointStore(run: run, healthyWindow: 1)
        try store.save(Self.checkpoint(update: 2))
        let source = try Data(contentsOf: store.latestURL)
        let prefix = Array(source.prefix(TensorArchive.prefixBytes))
        _ = try TensorArchive.layout(prefix, fileBytes: source.count)
        #expect(throws: TensorArchive.Errors.trailingBytes) {
            try TensorArchive.layout(prefix, fileBytes: 8 << 30)
        }
        // Exercise the actual on-disk skip with a small sparse stand-in.
        let sparse = store.healthyURL(update: 9)
        try Data(prefix).write(to: sparse)
        let file = try FileHandle(forWritingTo: sparse)
        try file.truncate(atOffset: 1 << 20)
        try file.close()
        try store.prune()
        #expect(store.healthyCheckpoints().map(\.update) == [2])
        #expect(store.newestHealthy()?.checkpoint.progress.updatesPerformed == 2)
        #expect(FileManager.default.fileExists(atPath: sparse.path))
    }

    @Test func rotationSkipsOverflowingTensorMetadata() throws {
        let run = TrainingFixtures.folder("invalid-shapes")
        defer { try? FileManager.default.removeItem(at: run) }
        let store = CheckpointStore(run: run, healthyWindow: 1)
        try store.save(Self.checkpoint(update: 2))
        // The first tensor occupies 16 bytes. The next tensor's element
        // count, byte count or end position cannot be represented.
        let cases: [([Int], Int, String)] = [
            ([Int.max, 2], 0, "second's shape is too large"),
            ([Int.max], 0, "second's byte count disagrees with its shape"),
            ([Int.max / 4], (Int.max / 4) * 4, "second is not where the layout puts it")
        ]
        for (index, value) in cases.enumerated() {
            let (shape, bytes, reason) = value
            let table = try FormatsJSON.compactEncoder().encode(TensorArchive.Table(attributes: [:], tensors: [
                .init(name: "first", type: .float32, shape: [4], offset: 0, bytes: 16),
                .init(name: "second", type: .float32, shape: shape, offset: 16, bytes: bytes)
            ]))
            var data = Data(TensorArchive.magic)
            func append<T: FixedWidthInteger>(_ value: T) {
                withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
            }
            append(TensorArchive.version)
            append(UInt64(table.count))
            append(UInt64(2))
            append(UInt64(16))
            data.append(table)
            data.append(contentsOf: "{}".utf8)
            data.append(Data(count: TensorArchive.padding(data.count) + 16))
            append(TensorArchive.checksum(data))
            #expect(throws: TensorArchive.Errors.malformedTable(reason)) { try TensorArchive(data: data) }
            try data.write(to: store.healthyURL(update: index + 3))
        }
        try store.prune()
        #expect(store.healthyCheckpoints().map(\.update) == [2])
        #expect(store.newestHealthy()?.checkpoint.progress.updatesPerformed == 2)
    }

    @Test func rotationRejectsLinkedFoldersAndNegativeWindows() throws {
        let fm = FileManager.default, run = TrainingFixtures.folder("linked-window")
        defer { try? fm.removeItem(at: run) }
        let other = run.appendingPathComponent("other-run")
        let external = CheckpointStore(run: other, healthyWindow: 1)
        try external.save(Self.checkpoint(update: 2))
        let invalid = CheckpointStore(run: other, healthyWindow: -1)
        #expect(throws: BipedError.self) { try invalid.prune() }
        #expect(throws: BipedError.self) { try invalid.save(Self.checkpoint(update: 3)) }
        let linked = CheckpointStore(run: run, healthyWindow: 0)
        try fm.createSymbolicLink(at: linked.folder, withDestinationURL: external.folder)
        #expect(throws: BipedError.self) { try linked.prune() }
        #expect(throws: (any Error).self) { try linked.save(Self.checkpoint(update: 4)) }
        #expect(throws: (any Error).self) { try linked.saveBest(Self.checkpoint(update: 4)) }
        #expect(linked.healthyCheckpoints().isEmpty && linked.newestHealthy() == nil)
        #expect(throws: BipedError.self) { try linked.checkpointForResume() }
        let local = CheckpointStore(run: run.appendingPathComponent("local-run"), healthyWindow: 1)
        try local.save(Self.checkpoint(update: 3))
        try fm.removeItem(at: local.latestURL)
        try fm.createSymbolicLink(at: local.latestURL, withDestinationURL: external.latestURL)
        try fm.createSymbolicLink(at: local.bestURL, withDestinationURL: external.latestURL)
        #expect(throws: BipedError.self) { try local.checkpointForResume() }
        let safe = try #require(local.rollbackTarget(preferBest: true, stage: 0, notAfter: 5))
        #expect(safe.name == "update-000003.nbcheckpoint")
        #expect(external.healthyCheckpoints().map(\.update) == [2])
        #expect(try Checkpoint.read(from: external.latestURL).progress.updatesPerformed == 2)
        #expect(!fm.fileExists(atPath: external.bestURL.path))
    }

    @Test func fallbackRechecksTheArchiveAfterReplacingAWarmedCheckpoint() throws {
        let run = TrainingFixtures.folder("verified-window")
        defer { try? FileManager.default.removeItem(at: run) }
        let store = CheckpointStore(run: run, healthyWindow: 2)
        try store.save(Self.checkpoint(update: 2))
        try store.save(Self.checkpoint(update: 4))
        #expect(store.healthyCheckpoints().map(\.update) == [2, 4])
        // A mislabeled copy must not bypass the rollback limit. An unhealthy
        // latest copied to a numbered file must not become a recovery point.
        try Self.checkpoint(update: 20).write(to: store.healthyURL(update: 4))
        try Self.checkpoint(update: 6, healthy: false).write(to: store.healthyURL(update: 6))
        #expect(store.newestHealthy(notAfter: 4)?.checkpoint.progress.updatesPerformed == 2)
        try store.save(Self.checkpoint(update: 8))
        #expect(store.healthyCheckpoints().map(\.update) == [2, 8])
        try Data().write(to: store.latestURL)
        try Data().write(to: store.healthyURL(update: 8))
        let resumed = try store.checkpointForResume()
        #expect(resumed.checkpoint.progress.updatesPerformed == 2)
        #expect(resumed.fallback?.contains("update-000002") == true)
        #expect(try Checkpoint.read(from: store.healthyURL(update: 4)).progress.updatesPerformed == 20)
        #expect(try !Checkpoint.read(from: store.healthyURL(update: 6)).progress.healthy)
    }

    @Test func rollbackCannotJumpIntoAFutureCheckpointAfterResume() throws {
        let run = TrainingFixtures.folder("rewind")
        defer { try? FileManager.default.removeItem(at: run) }
        let store = CheckpointStore(run: run, healthyWindow: 1)
        try store.save(Self.checkpoint(update: 12))
        try store.saveBest(Self.checkpoint(update: 12))
        try store.save(Self.checkpoint(update: 4))
        #expect(store.healthyCheckpoints().map(\.update) == [4, 12])
        for preferBest in [false, true] {
            let target = try #require(store.rollbackTarget(preferBest: preferBest, stage: 0, notAfter: 5))
            #expect(target.checkpoint.progress.updatesPerformed == 4 && target.name == "update-000004.nbcheckpoint")
            #expect(store.rollbackTarget(preferBest: preferBest, stage: 0, notAfter: 3) == nil)
        }
        // A new evaluation best can coincide with a supervisor warning.
        // The health flag gates rolling snapshots only.
        try store.saveBest(Self.checkpoint(update: 3, healthy: false))
        #expect(store.rollbackTarget(preferBest: true, stage: 0, notAfter: 5)?.name == "best.nbcheckpoint")
        #expect(store.rollbackTarget(preferBest: true, stage: 1, notAfter: 5)?.name == "update-000004.nbcheckpoint")
    }

    @Test func checkpointNamesUseTheFullUpdateCountWithoutAliases() throws {
        let run = TrainingFixtures.folder("wide-update")
        defer { try? FileManager.default.removeItem(at: run) }
        let store = CheckpointStore(run: run, healthyWindow: 2)
        for update in [1_000_000, 4_294_967_297] {
            try store.save(Self.checkpoint(update: update))
            let selected = try store.selectedURL(stem: "update-\(update)")
            #expect(selected.lastPathComponent == "update-\(update).nbcheckpoint")
        }
        #expect(store.healthyCheckpoints().map(\.update) == [1_000_000, 4_294_967_297])
        for stem in ["update-01000000", "update-+000001", "update-1", "update--00001"] {
            try Data().write(to: store.folder.appendingPathComponent(stem + ".nbcheckpoint"))
            #expect(throws: BipedError.self) { try store.selectedURL(stem: stem) }
        }
    }

    @Test func resumeFallsBackWhenLatestIsUnreadable() throws {
        let run = TrainingFixtures.folder("fallback")
        let store = CheckpointStore(run: run, healthyWindow: 5)
        for update in [2, 4] { try store.save(Self.checkpoint(update: update)) }
        #expect(try store.checkpointForResume().fallback == nil)

        // Truncate latest and corrupt the newest healthy checkpoint: resume uses the one before.
        let latest = try Data(contentsOf: store.latestURL)
        try latest.prefix(latest.count / 2).write(to: store.latestURL)
        try Data("garbage".utf8).write(to: store.healthyURL(update: 4))
        let (checkpoint, fallback) = try store.checkpointForResume()
        #expect(checkpoint.progress.updatesPerformed == 2)
        #expect(fallback?.contains("latest.nbcheckpoint could not be read") == true)
        #expect(fallback?.contains("update-000002") == true)

        try FileManager.default.removeItem(at: store.healthyURL(update: 2))
        #expect(throws: BipedError.self) { _ = try store.checkpointForResume() }
    }

    @Test func verifiedPromotionIsBoundToResumeTimelineAndStage() throws {
        let store = CheckpointStore(run: TrainingFixtures.folder("verified"), healthyWindow: 1)
        let checkpoint = Self.checkpoint(update: 4)
        try store.save(checkpoint)
        try checkpoint.write(to: store.verifiedURL(stage: 0, update: 4))
        var progress = checkpoint.progress
        #expect(try store.verified(for: 0, progress: progress) == nil)
        progress.verifiedPromotionUpdates = [0: 4]
        #expect(try store.verified(for: 0, progress: progress) == checkpoint)
        progress.updatesPerformed = 3
        #expect(try store.verified(for: 0, progress: progress) == nil)
        progress.updatesPerformed = 8
        try Self.checkpoint(update: 5).write(to: store.verifiedURL(stage: 0, update: 4))
        #expect(throws: BipedError.self) { _ = try store.verified(for: 0, progress: progress) }
    }

    @Test func nonFiniteParametersAreDetected() {
        var c = Self.checkpoint(update: 1)
        #expect(c.trainer.parameters.allFinite)
        c.trainer.parameters.actor.layers[0].weights[3] = .nan
        #expect(!c.trainer.parameters.allFinite)
    }
}

@Suite struct TrainingRunFileTests {
    /// Readers polling `status.json` and `metrics.jsonl` while a writer replaces and appends always see valid files.
    @Test func statusAndMetricsStayReadableDuringWrites() async throws {
        let run = TrainingFixtures.folder("files")
        let statusURL = RunLayout.url(RunLayout.status, in: run)
        let metricsURL = RunLayout.url(RunLayout.metrics, in: run)
        let log = try MetricsLog<MetricsRecord>(url: metricsURL)
        let writes = 200

        let writer = Task.detached {
            for i in 1...writes {
                try FormatsJSON.write(RunStatus(state: .training, progress: Double(i) / Double(writes), totalSteps: i * 100,
                                                updateIndex: i, elapsedSeconds: Double(i), samplesPerSecond: 1000,
                                                message: String(repeating: "x", count: i * 50)), to: statusURL)
                try log.append(MetricsRecord(updateIndex: i, totalSteps: i * 100, wallTimeSeconds: Double(i), meanReturn: 1,
                                             meanEpisodeLength: 10, policyLoss: 0, valueLoss: 1, approximateKL: 0.01,
                                             clipFraction: 0.1, entropy: 1, learningRate: 3e-4, gradientNorm: 1,
                                             rewardTerms: ["tracking": -0.5], collectSamplesPerSecond: 1000,
                                             updateSamplesPerSecond: 1000))
            }
        }
        var reads = 0, lastCount = 0
        let deadline = Date().addingTimeInterval(30)
        while lastCount < writes, Date() < deadline {
            if FileManager.default.fileExists(atPath: statusURL.path) {
                let status = try FormatsJSON.read(RunStatus.self, from: statusURL)
                #expect(status.message?.count == status.updateIndex * 50)
                let records = try MetricsLog<MetricsRecord>.read(metricsURL)
                #expect(records.count >= lastCount)
                lastCount = records.count
                reads += 1
            }
            await Task.yield()
        }
        try await writer.value
        #expect(reads > 0)
        #expect(try MetricsLog<MetricsRecord>.read(metricsURL).map(\.updateIndex) == Array(1...writes))
    }
}
