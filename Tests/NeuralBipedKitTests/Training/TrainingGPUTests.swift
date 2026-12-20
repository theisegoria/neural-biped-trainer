import Foundation
import Testing
@testable import NeuralBipedKit

/// Whole runs on the GPU: the toy task end to end, fault injection, exact resume and a humanoid smoke run.
@Suite("Training (GPU)", .serialized, .enabled(if: gpuTestsEnabled, "set NBS_GPU_TESTS=1 to run GPU tests"),
       .timeLimit(.minutes(3)))
struct TrainingGPUTests {
    typealias F = TrainingFixtures

    /// Runs to the end without serving, with `faults` injected first.
    static func run(_ folder: URL, _ configuration: RunConfiguration, task: CueTask = CueTask(),
                    evaluator: (any PolicyEvaluating)? = nil, faults: [InjectedFault] = []) throws -> RunOutcome {
        let run = try TrainingRun(creating: folder, configuration: configuration, task: task, evaluator: evaluator)
        for fault in faults { run.inject(fault) }
        try run.start(serve: false)
        return run.wait()
    }

    static func resume(_ folder: URL, task: CueTask = CueTask()) throws -> RunOutcome {
        let run = try TrainingRun.resume(from: folder, task: task)
        try run.start(serve: false)
        return run.wait()
    }

    static func isFinished(_ outcome: RunOutcome) -> Bool {
        if case .finished = outcome { return true }
        return false
    }

    static func latest(_ folder: URL) throws -> Checkpoint {
        try Checkpoint.read(from: CheckpointStore(run: folder, healthyWindow: 5).latestURL)
    }

    @Test func toyRunPassesEvaluationAndStopsWhileServing() throws {
        let folder = F.folder("toy")
        var configuration = F.cueConfiguration(updates: 300)
        configuration.evaluation = EvaluationCadence(everyUpdates: 2)
        // Passing needs |action| ≥ 0.4 towards a target of ±0.5, which takes some training.
        let run = try TrainingRun(creating: folder, configuration: configuration, task: CueTask(), evaluator: CueEvaluator(margin: 0.4))
        try run.start(serve: true)

        let control = try SocketClient(RunLayout.controlSocket(for: folder))
        #expect(try control.command(.view(environment: 3)).accepted)
        #expect(try !control.command(.view(environment: 99)).accepted)
        let viewer = try SocketClient(RunLayout.viewerSocket(for: folder))
        let packets = viewer.packets(upTo: 3, quiet: 3)
        #expect(packets.first.map { FramePacketKind.of($0) } == .header)
        #expect(packets.count >= 2)

        // status.json and metrics.jsonl stay valid while the run writes them.
        var statusReads = 0
        while run.outcome == nil {
            if let status = try? FormatsJSON.read(RunStatus.self, from: RunLayout.url(RunLayout.status, in: folder)) {
                #expect(status.updateIndex >= 0)
                statusReads += 1
            }
            _ = try F.metrics(folder)
            Thread.sleep(forTimeInterval: 0.02)
        }
        let outcome = run.wait()
        #expect(outcome == .passed)
        let metrics = try F.metrics(folder)
        print("Toy run passed after \(metrics.count) updates (\(statusReads) status reads while running).")
        #expect(metrics.count < 300)
        #expect(metrics.map(\.updateIndex) == Array(1...metrics.count))
        let status = try FormatsJSON.read(RunStatus.self, from: RunLayout.url(RunLayout.status, in: folder))
        #expect(status.state == .finished)
        let evaluations = RunLayout.url(RunLayout.evaluations, in: folder)
        #expect(try FormatsJSON.read(EvaluationReport.self, from: evaluations.appendingPathComponent("latest.json")).passed)
        let store = CheckpointStore(run: folder, healthyWindow: 5)
        #expect(FileManager.default.fileExists(atPath: store.bestURL.path))
        #expect(try Self.latest(folder).progress.updatesPerformed == metrics.count)
        // The run has ended: its sockets are closed and removed.
        #expect(throws: (any Error).self) { _ = try control.command(.pause) }
        #expect(!FileManager.default.fileExists(atPath: RunLayout.controlSocket(for: folder).path))
        #expect(!FileManager.default.fileExists(atPath: RunLayout.viewerSocket(for: folder).path))
    }

    /// A paused run keeps rewriting its status, so the app does not take it for a helper that died.
    @Test func pausedRunKeepsItsStatusFresh() throws {
        let folder = F.folder("paused")
        let run = try TrainingRun(creating: folder, configuration: F.cueConfiguration(updates: 100_000), task: CueTask())
        try run.start(serve: false)
        run.control.pause()
        let url = RunLayout.url(RunLayout.status, in: folder)
        func modified() -> Date? { (try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date }
        var first: Date?
        for _ in 0..<200 where first == nil {
            if (try? FormatsJSON.read(RunStatus.self, from: url))?.state == .paused { first = modified() }
            Thread.sleep(forTimeInterval: 0.02)
        }
        let whenPaused = try #require(first, "the run never reported paused")
        Thread.sleep(forTimeInterval: 2.5)
        let later = try #require(modified())
        #expect(later > whenPaused, "the status was not rewritten while paused")
        #expect(try FormatsJSON.read(RunStatus.self, from: url).state == .paused)
        run.control.stop()
        #expect(run.wait() == .stopped)
    }

    /// A character whose untrained policy already manages the first stage unaided trains without the assist; one
    /// that does not keeps it.
    @Test func assistIsLeftOffWhenTheUntrainedPolicyDoesNotNeedIt() throws {
        struct FirstStage: PolicyEvaluating {
            var managesUnaided: Bool
            var suiteName: String { "first-stage" }
            func evaluate(_ policy: PolicySnapshot, stage: String?) throws -> EvaluationReport {
                // Never passes, so the run stays in its first stage; the survival metric is what the check reads.
                EvaluationReport(suite: suiteName, scenarios: [
                    .init(name: "stand", passed: false, metrics: ["survivalFraction": managesUnaided ? 0.9 : 0.1])])
            }
        }
        let stages = [CurriculumStage(name: "aided", assist: AssistSchedule(start: 1, end: 0.3)), CurriculumStage(name: "final")]
        for managesUnaided in [true, false] {
            let folder = F.folder("assist-\(managesUnaided)")
            let outcome = try Self.run(folder, F.cueConfiguration(updates: 4, curriculum: stages),
                                       evaluator: FirstStage(managesUnaided: managesUnaided))
            #expect(Self.isFinished(outcome), "\(outcome)")
            let curriculum = Curriculum(stages: stages, state: try Self.latest(folder).progress.curriculum)
            #expect(curriculum.stage.name == "aided")
            #expect(curriculum.assistStrength == (managesUnaided ? 0 : 1))
            let noted = try F.interventions(folder).contains { $0.signal == "assist-not-needed" }
            #expect(noted == managesUnaided)
        }
    }

    /// (a) NaN weights roll back to a healthy checkpoint and the run carries on.
    @Test func nonFiniteWeightsRollBack() throws {
        let folder = F.folder("nan")
        let outcome = try Self.run(folder, F.cueConfiguration(updates: 10), faults: [.nonFiniteParameters(afterUpdate: 3)])
        #expect(Self.isFinished(outcome), "\(outcome)")
        let interventions = try F.interventions(folder)
        print("NaN weights:", interventions.map { "\($0.updateIndex) \($0.signal) → \($0.action)" })
        #expect(interventions.contains { $0.action == "rollback" && $0.updateIndex >= 3 })
        let latest = try Self.latest(folder)
        #expect(latest.trainer.parameters.allFinite)
        #expect(latest.progress.discardedSamples > 0)
        // A rollback lowers the rate, but never below the configured minimum, and it leaves that minimum alone.
        let minimum = F.cueConfiguration(updates: 10).ppo.minimumLearningRate
        #expect(latest.trainer.configuration.minimumLearningRate == minimum)
        #expect(latest.trainer.learningRate >= minimum && latest.trainer.configuration.maximumLearningRate >= minimum)
    }

    /// A stage is promoted on a perfect score of its own scenarios. The first whole-suite scores of the next stage
    /// are low, and must not be read as a regression from that perfect score.
    @Test func lowFirstScoresInTheFinalStageAreNotARegression() throws {
        struct StagedEvaluator: PolicyEvaluating {
            var suiteName: String { "staged" }
            func evaluate(_ policy: PolicySnapshot, stage: String?) throws -> EvaluationReport {
                report(passed: stage == nil ? 0 : 4, of: 4)
            }
        }
        let folder = F.folder("final-stage")
        let stages = [CurriculumStage(name: "first"), CurriculumStage(name: "second")]
        let outcome = try Self.run(folder, F.cueConfiguration(updates: 24, curriculum: stages), evaluator: StagedEvaluator())
        #expect(Self.isFinished(outcome), "\(outcome)")
        let interventions = try F.interventions(folder)
        print("Final stage:", interventions.map { "\($0.updateIndex) \($0.signal) → \($0.action)" })
        #expect(!interventions.contains { $0.action == "rollback" || $0.signal == "evaluation-regression" })
        let latest = try Self.latest(folder)
        #expect(latest.progress.curriculum.stageIndex == 1, "the run should have stayed in the final stage")
        #expect(latest.progress.bestWholeSuiteScore == 0)
    }

    @Test(arguments: [false, true]) func sustainedDemotionRestoresTheVerifiedLearnerWithoutRewindingTheRun(stageBest: Bool) throws {
        struct Judge: PolicyEvaluating {
            var suiteName: String { "restore-fixture" }
            func evaluate(_ policy: PolicySnapshot, stage: String?) throws -> EvaluationReport {
                EvaluationReport(suite: suiteName, scenarios: [.init(name: "stand", passed: stage == "first", metrics: [:])])
            }
        }
        let stages = [
            CurriculumStage(name: "first", assist: .init(start: 1, end: 0), promotion: .init(consecutivePasses: 1)),
            CurriculumStage(name: "second", demotion: .init(consecutiveEvaluations: 2))
        ]
        let folder = F.folder("stage-recovery-\(stageBest)")
        var config = F.cueConfiguration(updates: 6, curriculum: stages)
        config.checkpoints.recoverVerifiedPromotions = !stageBest
        config.curriculum[1].demotion?.restoreStageBest = stageBest
        let outcome = try Self.run(folder, config, evaluator: Judge())
        #expect(Self.isFinished(outcome))
        let latest = try Self.latest(folder)
        let store = CheckpointStore(run: folder, healthyWindow: 1)
        try store.prune()
        let proved = try #require(try stageBest ? store.stageBest(for: 0, progress: latest.progress) : store.verified(for: 0, progress: latest.progress))
        #expect(proved.progress.updatesPerformed == 2)
        #expect(latest.progress.updatesPerformed == 6)
        #expect(latest.trainer.environmentSteps == 6 * 256)
        #expect(latest.progress.elapsedSeconds >= proved.progress.elapsedSeconds)
        #expect(latest.trainer.generator != proved.trainer.generator)
        #expect(latest.progress.curriculum.assistDisabled == true)
        #expect(latest.trainer.parameters == proved.trainer.parameters)
        #expect(latest.trainer.observationNormalizer == proved.trainer.observationNormalizer)
        #expect(latest.trainer.returnNormalizer == proved.trainer.returnNormalizer)
        for (name, value) in zip(latest.trainer.optimizer.names, latest.trainer.optimizer.tensors) {
            if name == "adam.beta1Power" { #expect(value == [config.ppo.network.adamBeta1]) }
            else if name == "adam.beta2Power" { #expect(value == [config.ppo.network.adamBeta2]) }
            else { #expect(value.allSatisfy { $0 == 0 }) }
        }
        #expect(try F.interventions(folder).filter { $0.action == (stageBest ? "restore-stage-best" : "restore-verified-stage") }.count == 1)
    }

    /// (b) An absurd learning rate is lowered or rolled back.
    @Test func absurdLearningRateIsCorrected() throws {
        let folder = F.folder("lr")
        let outcome = try Self.run(folder, F.cueConfiguration(updates: 14), faults: [.learningRate(50, afterUpdate: 3)])
        #expect(Self.isFinished(outcome), "\(outcome)")
        let interventions = try F.interventions(folder)
        print("Absurd learning rate:", interventions.map { "\($0.updateIndex) \($0.signal) → \($0.action)" })
        #expect(interventions.contains { ["rollback", "lower-learning-rate"].contains($0.action) && $0.updateIndex >= 3 })
        let latest = try Self.latest(folder)
        #expect(latest.trainer.parameters.allFinite)
        #expect(latest.trainer.learningRate < 50)
    }

    /// (b2) A lowered learning-rate ceiling comes back once the run is healthy with the rate held against it, and
    /// never passes the configured ceiling.
    @Test func loweredCeilingRecoversWhenHealthy() throws {
        let folder = F.folder("ceiling")
        var configuration = F.cueConfiguration(updates: 30)
        configuration.supervisor.learningRateRecoveryUpdates = 3
        let configured = configuration.ppo.maximumLearningRate
        let outcome = try Self.run(folder, configuration, faults: [.learningRateCeiling(1e-4, afterUpdate: 2)])
        #expect(Self.isFinished(outcome), "\(outcome)")
        let raises = try F.interventions(folder).filter { $0.action == "raise-learning-rate" }
        print("Ceiling recovery:", raises.map { "\($0.updateIndex) \($0.detail)" })
        #expect(!raises.isEmpty && raises.allSatisfy { $0.updateIndex > 2 && $0.signal == "learning-rate-at-ceiling" })
        let ceiling = try Self.latest(folder).trainer.configuration.maximumLearningRate
        #expect(ceiling > 1e-4 && ceiling <= configured, "ceiling \(ceiling)")
    }

    /// (c) Abandoned mid-update, then resumed: the learner state at the last checkpoint matches an uninterrupted run
    /// bit for bit, update indices never repeat, and resuming twice from one checkpoint gives identical runs.
    /// (d) An unreadable `latest` falls back to the newest healthy checkpoint, with an intervention.
    @Test func abandonedRunsResumeExactlyAndCorruptCheckpointsFallBack() throws {
        let configuration = F.cueConfiguration(updates: 8, checkpointEvery: 2)
        let a = F.folder("resume-a"), b = F.folder("resume-b"), c = F.folder("resume-c")
        #expect(Self.isFinished(try Self.run(a, configuration)))

        let abandoned = try Self.run(b, configuration, faults: [.abandon(afterUpdate: 4)])
        guard case let .failed(message) = abandoned else {
            Issue.record("expected the abandoned run to fail, got \(abandoned)")
            return
        }
        #expect(message.contains("abandoned"))
        let atAbandon = try Self.latest(b)
        #expect(atAbandon.progress.updatesPerformed == 4)
        let uninterrupted = try Checkpoint.read(from: CheckpointStore(run: a, healthyWindow: 5).healthyURL(update: 4))
        #expect(atAbandon.trainer == uninterrupted.trainer) // bit-exact learner state, normalisers and generator

        // C resumes from a copy of A's update-4 checkpoint; B resumes from its own. Both run updates 5...8.
        try FileManager.default.removeItem(at: c)
        try FileManager.default.copyItem(at: a, to: c)
        let storeC = CheckpointStore(run: c, healthyWindow: 5)
        try FileManager.default.removeItem(at: storeC.latestURL)
        try FileManager.default.copyItem(at: storeC.healthyURL(update: 4), to: storeC.latestURL)
        #expect(Self.isFinished(try Self.resume(b)))
        #expect(Self.isFinished(try Self.resume(c)))
        let metricsB = try F.metrics(b), metricsC = try F.metrics(c)
        #expect(metricsB.map(\.updateIndex) == Array(1...8))
        #expect(metricsC.map(\.updateIndex) == Array(1...8))
        #expect(metricsB.map(\.policyLoss) == metricsC.map(\.policyLoss))
        #expect(try Self.latest(b).trainer == Self.latest(c).trainer)

        // (d) Corrupt C's latest and newest healthy checkpoint: it resumes from update 6 and finishes again.
        let latestData = try Data(contentsOf: storeC.latestURL)
        try latestData.prefix(100).write(to: storeC.latestURL)
        try Data().write(to: storeC.healthyURL(update: 8))
        #expect(Self.isFinished(try Self.resume(c)))
        let interventions = try F.interventions(c)
        #expect(interventions.contains { $0.signal == "checkpoint-unreadable" && $0.action == "fallback-checkpoint"
                && $0.detail.contains("update-000006") })
        #expect(try F.metrics(c).map(\.updateIndex) == Array(1...8))
        #expect(try Self.latest(c).progress.updatesPerformed == 8)
    }

    /// (e) An environment that sometimes produces NaN observations: they are sanitised, noted, and the run goes on.
    @Test func unstableEnvironmentIsSurvived() throws {
        let folder = F.folder("unstable")
        let outcome = try Self.run(folder, F.cueConfiguration(updates: 6), task: CueTask(unstable: true))
        #expect(Self.isFinished(outcome), "\(outcome)")
        let interventions = try F.interventions(folder)
        #expect(interventions.contains { $0.signal == "environment-instability" })
        #expect(try Self.latest(folder).trainer.parameters.allFinite)
        #expect(try F.metrics(folder).count == 6)
    }

    @Test func roughHumanoidCompletesATinyUpdate() throws {
        let folder = F.folder("rough-humanoid")
        var config = try RunConfiguration.defaults(character: .builtIn(name: "humanoid-heavy", options: [:]), environmentCount: 4, threadCount: 2)
        config.environment.terrain = .init(amplitude: 0.04, seed: 9)
        config.ppo.network.actorHidden = [16]
        config.ppo.network.criticHidden = [16]
        config.ppo.stepsPerRollout = 8
        config.ppo.epochs = 1
        config.budget.maximumSamples = 32
        let run = try TrainingRun(creating: folder, configuration: config)
        try run.start(serve: false)
        #expect(Self.isFinished(run.wait()))
        #expect(try Self.latest(folder).trainer.environmentSteps == 32)
    }

    /// NBU-13: a tiny run where every episode starts from a reference frame completes its update.
    @Test func referenceStartsCompleteATinyUpdate() throws {
        let folder = F.folder("rsi-humanoid")
        let reference = try ReferenceInitialisationTests.walkingReference()
        var config = try RunConfiguration.defaults(character: .builtIn(name: "humanoid-heavy", options: [:]), environmentCount: 4, threadCount: 2)
        config.environment.referenceStride = try ReferenceStride(motion: reference)
        config.environment.referenceInitialisation = try ReferenceInitialisation(probability: 1).filled(motion: reference, frameCount: 4)
        config.ppo.network.actorHidden = [16]
        config.ppo.network.criticHidden = [16]
        config.ppo.stepsPerRollout = 8
        config.ppo.epochs = 1
        config.budget.maximumSamples = 32
        let run = try TrainingRun(creating: folder, configuration: config)
        try run.start(serve: false)
        #expect(Self.isFinished(run.wait()))
        #expect(try Self.latest(folder).trainer.environmentSteps == 32)
    }

    @Test func referenceHumanoidSmoke() throws {
        let folder = F.folder("humanoid")
        var configuration = try RunConfiguration.defaults(character: .builtIn(name: "reference-humanoid", options: [:]),
                                                          environmentCount: 8, threadCount: 4, seed: 1)
        configuration.ppo.network.actorHidden = [256, 256]
        configuration.ppo.network.criticHidden = [256, 256]
        let samplesPerUpdate = configuration.environmentCount * configuration.ppo.stepsPerRollout
        configuration.budget = RunBudget(maximumSamples: 3 * samplesPerUpdate, maximumMinutes: 2)

        let report = TrainingRun.preflight(configuration, options: PreflightOptions(runUpdate: true, measurementSeconds: 0.5))
        print(report.summary)
        #expect(report.outcome != .fail)

        let run = try TrainingRun(creating: folder, configuration: configuration)
        try run.start(serve: true)
        let viewer = try SocketClient(RunLayout.viewerSocket(for: folder))
        let packets = viewer.packets(upTo: 4, quiet: 20)
        let outcome = run.wait()
        #expect(Self.isFinished(outcome), "\(outcome)")
        #expect(packets.first.map { FramePacketKind.of($0) } == .header)
        let frames = try packets.dropFirst().map { try FramePacket(decoding: $0) }
        #expect(!frames.isEmpty)
        let header = try FrameHeader(decoding: try #require(packets.first))
        #expect(frames.allSatisfy { $0.bodyCount == header.bodyNames.count })

        let metrics = try F.metrics(folder)
        #expect(metrics.map(\.updateIndex) == [1, 2, 3])
        if let last = metrics.last {
            print(String(format: "Humanoid smoke: collection %.0f samples/s, update %.0f samples/s (8 environments, 256-wide)",
                         last.collectSamplesPerSecond, last.updateSamplesPerSecond))
        }
        for name in [RunLayout.configuration, RunLayout.status, RunLayout.log, RunLayout.interventions] {
            #expect(FileManager.default.fileExists(atPath: RunLayout.url(name, in: folder).path), "\(name)")
        }

        // Resume with one more update's budget.
        configuration.budget = RunBudget(maximumSamples: 4 * samplesPerUpdate, maximumMinutes: 2)
        try configuration.write(to: RunLayout.url(RunLayout.configuration, in: folder))
        let resumed = try TrainingRun.resume(from: folder)
        try resumed.start(serve: false)
        #expect(Self.isFinished(resumed.wait()))
        #expect(try F.metrics(folder).map(\.updateIndex) == [1, 2, 3, 4])
    }
}
