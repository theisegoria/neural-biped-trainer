import Foundation
import Testing
@testable import NeuralBipedKit

/// The gait clock (timing, freeze, reset, mirroring) and the muscle-like actuation inside real environments.
@Suite struct GaitClockAndActuationTests {
    static func clocked(walking: Bool = true, randomize: Bool = false, count: Int = 1) throws -> BipedVectorEnvironment {
        var configuration = TinyBiped.configuration(walking: walking)
        configuration.gaitClock = .init()
        configuration.gaitClock?.randomizePhaseAtReset = randomize
        return try TinyBiped.environment(configuration, count: count)
    }

    @Test func clockAdvancesAtTheFroudeStrideFrequency() throws {
        let env = try Self.clocked()
        let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
        env.reset(seed: 1, into: buffers)
        #expect(env.gaitPhase(environment: 0) == 0)
        // v = 1 m/s, L = 0.5 m: Fr = 0.2039, λ = 2.3 · 0.5 · Fr^0.3 = 0.7137 m, f = 1.4012 Hz.
        let instance = env.instance(0)
        #expect(abs(instance.motion.strideFrequency - 1.4012) < 1e-3)
        for _ in 0..<5 { env.step(actions: [0, 0], into: buffers) }
        #expect(!buffers.terminated[0] && !buffers.truncated[0])
        let expected = 5 * instance.motion.strideFrequency * 0.01
        #expect(abs((env.gaitPhase(environment: 0) ?? -1) - expected) < 1e-12)
        // The observation carries sin and cos of each foot's phase, the second half a cycle on.
        let clock = env.layout.range(of: .gaitClock)
        #expect(clock.count == 4 && env.observationCount == env.layout.range(of: .footContacts).upperBound + 4)
        let angle = 2 * Double.pi * expected
        let observed = Array(buffers.observations[clock])
        let wanted = [sin(angle), cos(angle), sin(angle + .pi), cos(angle + .pi)].map(Float.init)
        #expect(zip(observed, wanted).allSatisfy { abs($0 - $1) < 1e-6 })
        // A faster command advances the clock faster (no per-instance state needed: same rule).
        #expect(MotionMath.strideFrequency(speed: 1.5, legLength: 0.5, gravity: 9.81, clock: .init())
                > instance.motion.strideFrequency)
    }

    @Test func standCommandFreezesTheClockWithBothFeetInStance() throws {
        let env = try Self.clocked(walking: false, randomize: true)
        let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
        env.reset(seed: 3, into: buffers)
        let phase = env.gaitPhase(environment: 0)
        let clock = env.layout.range(of: .gaitClock)
        let first = Array(buffers.observations[clock])
        for _ in 0..<5 { env.step(actions: [0, 0], into: buffers) }
        #expect(env.gaitPhase(environment: 0) == phase)
        #expect(Array(buffers.observations[clock]) == first)
        let instance = env.instance(0)
        #expect(instance.motion.standing && instance.footStanceWeight(0) == 1 && instance.footStanceWeight(1) == 1)
    }

    @Test func phaseResetsWithTheEpisodeAndIsRandomisedBySeed() throws {
        let a = try Self.clocked(randomize: true, count: 4), b = try Self.clocked(randomize: true, count: 4)
        let buffers = StepBuffers(environmentCount: 4, observationCount: a.observationCount)
        a.reset(seed: 7, into: buffers)
        b.reset(seed: 7, into: buffers)
        let phases = (0..<4).map { a.gaitPhase(environment: $0) ?? -1 }
        #expect(phases == (0..<4).map { b.gaitPhase(environment: $0) ?? -2 })
        #expect(Set(phases).count == 4 && phases.allSatisfy { (0..<1).contains($0) })
        // A new episode draws a new phase.
        a.instance(0).beginEpisode(from: nil)
        #expect(a.gaitPhase(environment: 0) != phases[0])
        // Without randomisation every episode starts at 0.
        let fixed = try Self.clocked(randomize: false, count: 2)
        fixed.reset(seed: 7, into: StepBuffers(environmentCount: 2, observationCount: fixed.observationCount))
        #expect(fixed.gaitPhase(environment: 1) == 0)
        // No clock, no phase.
        let plain = try TinyBiped.environment(TinyBiped.configuration())
        #expect(plain.gaitPhase(environment: 0) == nil)
    }

    @Test func mirroringSwapsTheFeetsClockAndContactEntries() throws {
        var configuration = Humanoid.quiet
        configuration.gaitClock = .init()
        let env = try Humanoid.environment(configuration, count: 2, threads: 1)
        let n = env.observationCount
        #expect(n == 306 + 4)
        let buffers = StepBuffers(environmentCount: 2, observationCount: n)
        env.reset(seed: 2, into: buffers)
        let contacts = env.layout.range(of: .footContacts), clock = env.layout.range(of: .gaitClock)
        #expect(env.layout.footMirrorPairs == [
            MirroredObservationPair(left: contacts.lowerBound, right: contacts.lowerBound + 1),
            MirroredObservationPair(left: clock.lowerBound, right: clock.lowerBound + 2),
            MirroredObservationPair(left: clock.lowerBound + 1, right: clock.lowerBound + 3),
        ])
        // Mirroring twice is the identity.
        let observation = Array(buffers.observations[0..<n])
        #expect(env.layout.mirroringFeet(env.layout.mirroringFeet(observation)) == observation)
        #expect(env.layout.mirroringFeet(observation) != observation)
        // A state and its mirror: left foot down at phase φ against right foot down at phase φ + ½.
        let a = env.instance(0), b = env.instance(1)
        a.motion.phase = 0.2
        a.footInContact = [true, false]
        b.motion.phase = 0.7
        b.footInContact = [false, true]
        var rows = [Float](repeating: 0, count: 2 * n)
        rows.withUnsafeMutableBufferPointer { rows in
            guard let base = rows.baseAddress else { return }
            a.writeObservation(base, root: a.rootKinematics())
            b.writeObservation(base + n, root: b.rootKinematics())
        }
        let mirroredA = env.layout.mirroringFeet(Array(rows[0..<n]))
        for index in Array(contacts) + Array(clock) {
            #expect(abs(mirroredA[index] - rows[n + index]) < 1e-6)
        }
    }

    @Test func standingFeetCarryTheBodyWeightAndEarnThePhaseContactReward() throws {
        var configuration = Humanoid.quiet
        configuration.gaitClock = .init()
        configuration.commands.standingProbability = 1
        configuration.rewardWeights[RewardTerm.gaitPhaseContact.rawValue] = 1
        let env = try Humanoid.environment(configuration, count: 1, threads: 1)
        let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
        env.reset(seed: 4, into: buffers)
        for _ in 0..<30 { env.step(actions: [Float](repeating: 0, count: env.actionCount), into: buffers) }
        let instance = env.instance(0)
        let load = instance.motion.footLoad.reduce(0, +), weight = instance.settings.natural.weight
        #expect(abs(load - weight) < 0.25 * weight, "feet carry \(load) N of \(weight) N")
        let index = RewardTerm.allCases.firstIndex(of: .gaitPhaseContact) ?? 0
        #expect(instance.rawTerms[index] > 0.5 && instance.rawTerms[index] <= 1)
    }

    @Test func torqueSpeedLimitGivesZeroForceAlongTheMotionAtMaximumSpeed() throws {
        var configuration = TinyBiped.configuration()
        configuration.muscleActuation = .init()
        configuration.muscleActuation?.lowPassCutoffHertz = nil
        let env = try TinyBiped.environment(configuration)
        env.reset(seed: 1, into: StepBuffers(environmentCount: 1, observationCount: env.observationCount))
        let instance = env.instance(0)
        let natural = instance.settings.natural
        // Default rule: 4 √(g / ℓ) with ℓ = 0.4 m from the hip to the foot.
        let maximum = 4 * (9.81 / 0.4).squareRoot()
        #expect(abs(natural.maximumSpeed[0] - maximum) < 1e-12 && natural.peakPositive[0] == 20)
        func force(speed: Double, target: Double) -> Double {
            instance.data.qvel[6] = speed
            instance.data.forward()
            instance.motion.targets[0] = target
            instance.applyMuscleControl()
            let d = instance.data.pointer.pointee
            return 50 * (d.ctrl[0] - d.actuator_length[0]) - 2 * d.actuator_velocity[0]
        }
        #expect(abs(force(speed: maximum, target: 0.9)) < 1e-9) // along the motion: none left
        #expect(abs(force(speed: maximum, target: -0.9) + 20) < 1e-9) // against it: the full peak
        #expect(abs(force(speed: -maximum, target: -0.9)) < 1e-9)
        #expect(abs(force(speed: -maximum, target: 0.9) - 20) < 1e-9)
        #expect(abs(force(speed: maximum / 2, target: 0.9) - 10) < 1e-9) // halfway: half the peak
    }

    @Test func lowPassFilterHasAFirstOrderStepResponse() throws {
        var configuration = TinyBiped.configuration()
        configuration.muscleActuation = .init()
        configuration.muscleActuation?.torqueSpeedLimit = false
        let env = try TinyBiped.environment(configuration)
        let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
        env.reset(seed: 1, into: buffers)
        let instance = env.instance(0)
        let alpha = 1 - exp(-2 * Double.pi * 8 * 0.01)
        for k in 1...5 {
            env.step(actions: [1, -1], into: buffers)
            let response = 1 - pow(1 - alpha, Double(k))
            #expect(abs(instance.motion.filteredActions[0] - response) < 1e-12)
            #expect(abs(instance.motion.filteredActions[1] + response) < 1e-12)
            // towardLimits with actionScale 0.5 from home 0 toward the limit ±1.
            #expect(abs(instance.data.ctrl[0] - 0.5 * response) < 1e-12)
        }
        // The previousAction observation still shows the raw action.
        #expect(Array(buffers.observations[env.layout.range(of: .previousAction)]) == [1, -1])
    }

    @Test func rangeOfMotionMappingScalesByTheWholeRange() throws {
        var configuration = TinyBiped.configuration()
        configuration.muscleActuation = .init()
        configuration.muscleActuation?.torqueSpeedLimit = false
        configuration.muscleActuation?.lowPassCutoffHertz = nil
        configuration.muscleActuation?.actionMapping = .rangeOfMotion
        let env = try TinyBiped.environment(configuration)
        let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
        env.reset(seed: 1, into: buffers)
        env.step(actions: [0.4, -1], into: buffers)
        // home 0, range [-1, 1]: 0 + 0.5 · a · 1 (a is the Float 0.4).
        #expect(abs(env.instance(0).data.ctrl[0] - 0.5 * Double(Float(0.4))) < 1e-12 && abs(env.instance(0).data.ctrl[1] + 0.5) < 1e-12)
    }
}
