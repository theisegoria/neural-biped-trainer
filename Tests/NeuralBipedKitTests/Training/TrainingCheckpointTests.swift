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
