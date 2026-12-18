import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct GaitClockTrainingTests {
    @Test(arguments: CharacterRegistry.names)
    func automaticTaskMirrorsTheSameLayoutAsTheSimulator(_ name: String) throws {
        let source = CharacterSource.builtIn(name: name, options: [:])
        let original = try RunConfiguration.defaults(character: source, environmentCount: 2, threadCount: 1)
        let plain = try BipedTrainingTask(configuration: original, relativeTo: nil)
        let old = try #require(plain.mirror)
        let clocked = try RunConfiguration.defaults(character: source, environmentCount: 2, threadCount: 1,
                                                    gaitClock: .init())
        let bytes = try JSONEncoder().encode(clocked)
        let task = try BipedTrainingTask(configuration: JSONDecoder().decode(RunConfiguration.self, from: bytes),
                                         relativeTo: nil)
        let mirror = try #require(task.mirror)
        let environment = Curriculum(stages: clocked.curriculum).environment(base: clocked.environment)
        let vector = try task.makeEnvironment(configuration: environment, count: 2, threads: 1)
        let env = try #require(vector as? BipedVectorEnvironment)
        let clock = env.layout.range(of: .gaitClock)
        #expect(clock.count == 2 * task.roles.footBodies.count)
        #expect(env.observationCount == plain.observationCount + clock.count)
        #expect(clocked.ppo.network.observationCount == env.observationCount)
        #expect(task.observationCount == env.observationCount)
        #expect(mirror.action == old.action)
        try #require(mirror.observation.count == task.observationCount)
        #expect(mirror.observation.indices.prefix(plain.observationCount).elementsEqual(old.observation.indices))
        #expect(mirror.observation.signs.prefix(plain.observationCount).elementsEqual(old.observation.signs))

        let buffers = StepBuffers(environmentCount: 2, observationCount: env.observationCount)
        env.reset(seed: 41, into: buffers)
        let a = env.instance(0), b = env.instance(1)
        a.motion.phase = 0.2
        b.motion.phase = 0.7
        a.footInContact = [true, false]
        b.footInContact = [false, true]
        var x = [Float](repeating: 0, count: env.observationCount), y = x
        a.writeObservation(&x, root: a.rootKinematics())
        b.writeObservation(&y, root: b.rootKinematics())
        let mirrored = MirrorProbe.apply(mirror.observation, x)
        for index in Array(env.layout.range(of: .footContacts)) + Array(clock) {
            #expect(abs(mirrored[index] - y[index]) < 1e-6)
        }
        #expect(MirrorProbe.apply(mirror.observation, mirrored) == x)
    }

    @Test func preflightAcceptsTheClockAndCatchesStaleNetworkWidths() throws {
        var run = try RunConfiguration.defaults(character: .builtIn(name: "humanoid", options: [:]),
                                                 environmentCount: 4, threadCount: 1, gaitClock: .init())
        let report = TrainingRun.preflight(run, evaluatorAvailable: true, options: .init(runUpdate: false))
        #expect(report.outcome != .fail, "\(report.summary)")
        #expect(report.sizes?.observationCount == 130)
        #expect(report.sizes?.mirrorSymmetry == true)
        run.ppo.network.observationCount = 126
        let stale = TrainingRun.preflight(run, evaluatorAvailable: true, options: .init(runUpdate: false))
        #expect(stale.checks.contains { $0.name == "network" && $0.outcome == .fail })
    }

    @Test(.enabled(if: gpuTestsEnabled, "set NBS_GPU_TESTS=1 to train and read the checkpoint"))
    func mirroredClockReachesTheFirstPPOUpdate() throws {
        var configuration = try RunConfiguration.defaults(character: .builtIn(name: "humanoid", options: [:]),
                                                           environmentCount: 8, threadCount: 2, gaitClock: .init())
        configuration.ppo.network.actorHidden = [32, 32]
        configuration.ppo.network.criticHidden = [32, 32]
        let samples = configuration.environmentCount * configuration.ppo.stepsPerRollout
        configuration.budget = RunBudget(maximumSamples: samples, maximumMinutes: 1)
        let folder = TrainingFixtures.folder("clocked")
        defer { try? FileManager.default.removeItem(at: folder) }
        let run = try TrainingRun(creating: folder, configuration: configuration)
        try run.start(serve: false)
        let outcome = run.wait()
        try #require(TrainingGPUTests.isFinished(outcome), "\(outcome)")
        let checkpoint = try TrainingGPUTests.latest(folder)
        #expect(checkpoint.progress.updatesPerformed == 1)
        #expect(checkpoint.trainer.configuration.mirror?.observation.count == 130)
        #expect(checkpoint.trainer.configuration.network.observationCount == 130)
    }
}
