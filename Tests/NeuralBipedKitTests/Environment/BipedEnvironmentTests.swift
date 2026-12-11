import Foundation
import simd
import Testing
@testable import NeuralBipedKit

@Suite struct BipedEnvironmentTests {
    @Test func sameSeedGivesIdenticalBuffersAndDifferentSeedsDiffer() throws {
        let a = Humanoid.trace(try Humanoid.environment(), seed: 11, steps: 300)
        let b = Humanoid.trace(try Humanoid.environment(), seed: 11, steps: 300)
        let c = Humanoid.trace(try Humanoid.environment(), seed: 12, steps: 300)
        #expect(a == b)
        #expect(a != c)
    }

    @Test func lockedJointsValidateAndReleaseByStage() throws {
        var stage = StageOverrides()
        stage.lockedJoints = ["missing-joint"]
        #expect(throws: BipedError.self) { try Humanoid.environment(stage.applied(to: Humanoid.quiet, assist: 0)) }
        var config = try RunConfiguration.defaults(character: .builtIn(name: "humanoid-heavy", options: [:]))
        let joint = try #require(try config.character.load(relativeTo: nil).actuators.first?.joint)
        stage.lockedJoints = [joint]
        config.environment = stage.applied(to: config.environment, assist: 0)
        #expect(config.environment.lockedJoints == [joint])
        let description = try config.character.load(relativeTo: nil)
        let task = try BipedTrainingTask(character: description, simulation: config.simulation)
        let index = try #require(description.actuators.firstIndex { $0.joint == joint })
        for locked in [true, false] {
            stage.lockedJoints = locked ? [joint] : []
            let world = stage.applied(to: config.environment.withoutPerturbations(), assist: 0)
            let env = try #require(try task.makeEnvironment(configuration: world, count: 1, threads: 1) as? BipedVectorEnvironment)
            let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
            env.reset(seed: 1, into: buffers)
            env.step(actions: Array(repeating: 1, count: env.actionCount), into: buffers)
            let actor = env.instance(0)
            #expect((actor.data.ctrl[index] == actor.topology.actuatedJoints[index].defaultPosition) == locked)
        }
    }

    @Test func outsidePushMovesOnlyTheSelectedRoot() throws {
        let run = try Humanoid.environment(Humanoid.quiet, count: 2, threads: 1)
        let reference = try Humanoid.environment(Humanoid.quiet, count: 2, threads: 1)
        let buffers = StepBuffers(environmentCount: 2, observationCount: run.observationCount)
        run.reset(seed: 12, into: buffers)
        reference.reset(seed: 12, into: buffers)
        run.push(environment: 0, force: SIMD3(150, 0, 0))
        let zero = [Float](repeating: 0, count: 2 * run.actionCount)
        for _ in 0..<3 { run.step(actions: zero, into: buffers); reference.step(actions: zero, into: buffers) }
        #expect(run.physicsState(environment: 0).qvel[0] > reference.physicsState(environment: 0).qvel[0])
        #expect(run.physicsState(environment: 1).qvel == reference.physicsState(environment: 1).qvel)
        let actor = run.instance(0)
        let root = actor.topology.rootBody * 6
        for _ in 3..<Int((0.2 / run.controlTimestep).rounded()) {
            run.step(actions: zero, into: buffers)
            #expect(actor.data.xfrcApplied[root] == 150)
        }
        run.step(actions: zero, into: buffers)
        #expect(actor.data.xfrcApplied[root] == 0)
    }

    @Test func resultsDoNotDependOnThreadCount() throws {
        let one = Humanoid.trace(try Humanoid.environment(count: 8, threads: 1), seed: 5, steps: 200)
        let four = Humanoid.trace(try Humanoid.environment(count: 8, threads: 4), seed: 5, steps: 200)
        #expect(one == four)
    }

    @Test func fallTerminatesOnceAndStartsAFreshEpisode() throws {
        let env = try Humanoid.environment(Humanoid.quiet, count: 2, threads: 2)
        let buffers = StepBuffers(environmentCount: 2, observationCount: env.observationCount)
        env.reset(seed: 3, into: buffers)
        // Tipped 90° about x at standing height: the legs are horizontal, clear of the ground.
        var tipped = env.physicsState(environment: 0)
        tipped.qpos[2] = Humanoid.roles.nominalHeight
        (tipped.qpos[3], tipped.qpos[4], tipped.qpos[5], tipped.qpos[6]) = (0.5.squareRoot(), 0.5.squareRoot(), 0, 0)
        try env.reset(environment: 0, to: tipped, into: buffers)
        let zero = [Float](repeating: 0, count: 2 * env.actionCount)
        env.step(actions: zero, into: buffers)

        let gravityZ = env.layout.range(of: .projectedGravity).lowerBound + 2
        let height = env.layout.range(of: .rootHeight).lowerBound
        let n = env.observationCount
        #expect(buffers.terminated[0] && !buffers.truncated[0])
        #expect(!buffers.terminated[1] && !buffers.truncated[1])
        #expect(abs(buffers.finalObservations[gravityZ]) < 0.3) // the tipped root sees gravity sideways
        #expect(buffers.observations[gravityZ] < -0.95) // a fresh, upright episode
        #expect(abs(buffers.observations[height]) < 0.05)
        let previousAction = env.layout.range(of: .previousAction)
        #expect(buffers.observations[previousAction].allSatisfy { $0 == 0 })
        #expect(buffers.finalObservations[n..<(2 * n)].allSatisfy { $0.isFinite })
        let summary = try #require(env.lastCompletedEpisode(environment: 0))
        #expect(summary.terminated && summary.length == 1)
        #expect(env.lastCompletedEpisode(environment: 1) == nil)

        env.step(actions: zero, into: buffers)
        #expect(!buffers.terminated[0] && !buffers.truncated[0])
    }

    @Test func resetToStateRejectsBadStates() throws {
        let env = try Humanoid.environment(Humanoid.quiet, count: 1, threads: 1)
        let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
        env.reset(seed: 1, into: buffers)
        #expect(throws: BipedError.self) {
            try env.reset(environment: 0, to: PhysicsState(qpos: [0], qvel: [0]), into: buffers)
        }
        var state = env.physicsState(environment: 0)
        state.qvel[0] = .infinity
        #expect(throws: BipedError.self) { try env.reset(environment: 0, to: state, into: buffers) }
    }

    @Test func timeLimitTruncatesInsteadOfTerminating() throws {
        var configuration = Humanoid.quiet
        configuration.episodeSeconds = 0.25
        let env = try Humanoid.environment(configuration, count: 2, threads: 2)
        let steps = Int((0.25 / env.controlTimestep).rounded())
        let buffers = StepBuffers(environmentCount: 2, observationCount: env.observationCount)
        env.reset(seed: 8, into: buffers)
        let zero = [Float](repeating: 0, count: 2 * env.actionCount)
        for step in 1...steps {
            env.step(actions: zero, into: buffers)
            #expect(!buffers.terminated.contains(true))
            #expect(buffers.truncated == [step == steps, step == steps])
        }
        let summary = try #require(env.lastCompletedEpisode(environment: 1))
        #expect(!summary.terminated && summary.length == steps)
        #expect(buffers.finalObservations.allSatisfy { $0.isFinite })
    }

    @Test func randomActionsKeepEverythingFinite() throws {
        let env = try Humanoid.environment(count: 4, threads: 4)
        let buffers = StepBuffers(environmentCount: 4, observationCount: env.observationCount)
        env.reset(seed: 21, into: buffers)
        var generator = SeededGenerator(seed: 4)
        var finite = true, episodes = 0
        for _ in 0..<2000 {
            env.step(actions: Humanoid.randomActions(4 * env.actionCount, using: &generator), into: buffers)
            finite = finite && buffers.observations.allSatisfy { $0.isFinite } && buffers.rewards.allSatisfy { $0.isFinite }
            for e in 0..<4 where buffers.terminated[e] || buffers.truncated[e] {
                episodes += 1
                let row = (e * env.observationCount)..<((e + 1) * env.observationCount)
                finite = finite && buffers.finalObservations[row].allSatisfy { $0.isFinite }
            }
        }
        #expect(finite)
        #expect(episodes > 0)
        print("random actions: \(episodes) episodes in 4 × 2,000 steps, \(env.instabilityCount) instability resets")
    }

    @Test func zeroAssistAppliesNoExternalForce() throws {
        let env = try Humanoid.environment(Humanoid.quiet, count: 2, threads: 2)
        let buffers = StepBuffers(environmentCount: 2, observationCount: env.observationCount)
        env.reset(seed: 2, into: buffers)
        var generator = SeededGenerator(seed: 1)
        for _ in 0..<60 {
            env.step(actions: Humanoid.randomActions(2 * env.actionCount, using: &generator), into: buffers)
            #expect(env.instance(0).data.xfrcApplied.allSatisfy { $0 == 0 && $0.sign == .plus })
        }
        env.assistStrength = 0.5
        env.step(actions: Humanoid.randomActions(2 * env.actionCount, using: &generator), into: buffers)
        #expect(env.instance(0).data.xfrcApplied.contains { $0 != 0 })
        env.assistStrength = 0
        env.step(actions: Humanoid.randomActions(2 * env.actionCount, using: &generator), into: buffers)
        #expect(env.instance(0).data.xfrcApplied.allSatisfy { $0 == 0 })
    }

    @Test func zeroActionHoldsTheDefaultPose() throws {
        func standingSeconds(assist: Double) throws -> Double {
            var configuration = Humanoid.quiet
            configuration.resetNoise.jointPosition = 0
            configuration.resetNoise.jointVelocity = 0
            configuration.episodeSeconds = 10
            configuration.assistStrength = assist
            let env = try Humanoid.environment(configuration, count: 1, threads: 1)
            let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
            env.reset(seed: 1, into: buffers)
            let zero = [Float](repeating: 0, count: env.actionCount)
            var steps = 0
            repeat {
                env.step(actions: zero, into: buffers)
                steps += 1
            } while !buffers.terminated[0] && !buffers.truncated[0]
            return Double(steps) * env.controlTimestep
        }
        let unassisted = try standingSeconds(assist: 0)
        let assisted = try standingSeconds(assist: 1)
        print("zero action: stood \(String(format: "%.2f", unassisted)) s with assist off, "
              + "\(String(format: "%.2f", assisted)) s with assist 1 (episode limit 10 s)")
        #expect(unassisted >= 1)
        #expect(assisted > unassisted)
    }

    @Test func unknownRewardNameIsAnErrorListingValidNames() throws {
        var configuration = BipedEnvironmentConfiguration()
        configuration.rewardWeights["forwardProgress"] = 1
        #expect {
            try Humanoid.environment(configuration)
        } throws: { error in
            guard let error = error as? BipedError else { return false }
            return error.message.contains("forwardProgress") && error.recovery?.contains("feetAirTime") == true
        }
    }

    @Test func layoutTilesTheObservationExactly() throws {
        let env = try Humanoid.environment(count: 1, threads: 1)
        var next = 0
        for entry in env.layout.entries {
            #expect(entry.range.lowerBound == next)
            next = entry.range.upperBound
        }
        #expect(next == env.observationCount)
        #expect(env.layout.entries.map(\.field) == ObservationLayout.Field.allCases)
        #expect(env.layout.range(of: .jointPositions).count == 97)
        #expect(env.layout.range(of: .previousAction).count == env.actionCount)
        #expect(env.layout.range(of: .footContacts).count == 2)
        #expect(env.observationCount == 306 && env.actionCount == 97)
    }

    @Test func mirrorPairsMapToActionIndices() throws {
        let env = try Humanoid.environment(count: 1, threads: 1)
        #expect(env.mirroredActionPairs.count == 2)
        #expect(env.mirroredActionPairs.allSatisfy { $0.left != $0.right && $0.right < env.actionCount })
    }

    @Test func domainRandomisationChangesEachModelDeterministically() throws {
        func masses(_ env: BipedVectorEnvironment) -> [[Double]] {
            (0..<env.environmentCount).map { e in
                let model = env.instance(e).model
                return (0..<model.bodyCount).map { model.pointer.pointee.body_mass[$0] }
            }
        }
        let original = try MuJoCoModel(contentsOf: Humanoid.url)
        let originalMasses = (0..<original.bodyCount).map { original.pointer.pointee.body_mass[$0] }
        let a = try Humanoid.environment(count: 3, threads: 2), b = try Humanoid.environment(count: 3, threads: 2)
        let buffers = StepBuffers(environmentCount: 3, observationCount: a.observationCount)
        a.reset(seed: 4, into: buffers)
        b.reset(seed: 4, into: buffers)
        let massesA = masses(a)
        #expect(massesA == masses(b))
        #expect(massesA.allSatisfy { $0 != originalMasses })
        #expect(massesA[0] != massesA[1])
        let firstFriction = a.instance(0).model.pointer.pointee.geom_friction[0]
        let secondFriction = a.instance(1).model.pointer.pointee.geom_friction[0]
        #expect(firstFriction != secondFriction)

        let quiet = try Humanoid.environment(Humanoid.quiet, count: 2, threads: 1)
        quiet.reset(seed: 4, into: StepBuffers(environmentCount: 2, observationCount: quiet.observationCount))
        #expect(masses(quiet).allSatisfy { $0 == originalMasses })
    }

    @Test func stabilityGuardRecoversFromNaNWithoutPoisoningTheBatch() throws {
        let injected = try Humanoid.environment(count: 3, threads: 3)
        let clean = try Humanoid.environment(count: 3, threads: 3)
        let n = injected.observationCount
        let bufferA = StepBuffers(environmentCount: 3, observationCount: n)
        let bufferB = StepBuffers(environmentCount: 3, observationCount: n)
        injected.reset(seed: 9, into: bufferA)
        clean.reset(seed: 9, into: bufferB)
        var generator = SeededGenerator(seed: 2)
        for _ in 0..<10 {
            let actions = Humanoid.randomActions(3 * injected.actionCount, using: &generator)
            injected.step(actions: actions, into: bufferA)
            clean.step(actions: actions, into: bufferB)
        }
        let lastObservation = Array(bufferA.observations[0..<n])
        injected.instance(0).data.qvel[7] = .nan
        let actions = Humanoid.randomActions(3 * injected.actionCount, using: &generator)
        injected.step(actions: actions, into: bufferA)
        clean.step(actions: actions, into: bufferB)

        #expect(bufferA.truncated[0] && !bufferA.terminated[0] && bufferA.rewards[0] == 0)
        #expect(injected.instabilityCount == 1 && clean.instabilityCount == 0)
        #expect(Array(bufferA.finalObservations[0..<n]) == lastObservation)
        #expect(bufferA.observations.allSatisfy { $0.isFinite })
        #expect(injected.rewardTerms(environment: 0).allSatisfy { $0 == 0 })
        #expect(bufferA.observations[n...] == bufferB.observations[n...])
        #expect(bufferA.rewards[1...] == bufferB.rewards[1...])

        injected.step(actions: actions, into: bufferA)
        #expect(!bufferA.truncated[0] && bufferA.observations.allSatisfy { $0.isFinite })
    }

    @Test func rewardTermsAreReportedSeparatelyAndSumToTheReward() throws {
        let env = try Humanoid.environment(count: 2, threads: 2)
        let buffers = StepBuffers(environmentCount: 2, observationCount: env.observationCount)
        env.reset(seed: 6, into: buffers)
        var generator = SeededGenerator(seed: 6)
        var sums = [Double](repeating: 0, count: RewardTerm.allCases.count)
        for _ in 0..<20 {
            env.step(actions: Humanoid.randomActions(2 * env.actionCount, using: &generator), into: buffers)
            let terms = env.rewardTerms(environment: 1)
            #expect(terms.count == RewardTerm.allCases.count)
            #expect(abs(Float(terms.reduce(0, +)) - buffers.rewards[1]) < 1e-4)
            if !buffers.terminated[1] && !buffers.truncated[1] { for t in sums.indices { sums[t] += terms[t] } }
        }
        let running = env.episodeRewardTermSums(environment: 1)
        if env.lastCompletedEpisode(environment: 1) == nil {
            #expect(zip(running, sums).allSatisfy { abs($0 - $1) < 1e-9 })
        }
        let alive = RewardTerm.allCases.firstIndex(of: .alive) ?? 0
        #expect(running[alive] > 0)
    }

    @Test func viewerFrameCopiesTheScene() throws {
        let env = try Humanoid.environment(Humanoid.quiet, count: 2, threads: 1)
        let buffers = StepBuffers(environmentCount: 2, observationCount: env.observationCount)
        env.reset(seed: 1, into: buffers)
        for _ in 0..<10 { env.step(actions: [Float](repeating: 0, count: 2 * env.actionCount), into: buffers) }
        let frame = env.viewerFrame(environment: 1)
        let model = env.instance(1).model
        #expect(frame.bodyPositions.count == model.bodyCount && frame.bodyOrientations.count == model.bodyCount)
        #expect(!frame.contactPoints.isEmpty)
        #expect(frame.centerOfMass.z > 0.5 && frame.centerOfMass.z < 1.3)
        #expect(SIMD3<Double>(frame.command) == SIMD3<Double>(SIMD3<Float>(env.command(environment: 1))))
        #expect(frame.bodyOrientations.allSatisfy { abs(simd_length_squared($0) - 1) < 1e-4 })
    }
}
