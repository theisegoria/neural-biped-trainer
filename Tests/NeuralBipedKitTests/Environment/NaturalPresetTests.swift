import Foundation
import Testing
@testable import NeuralBipedKit

/// The `natural()` preset on real characters, compatibility of the configuration format, and the per-term magnitudes
/// the preset weights were chosen from.
@Suite struct NaturalPresetTests {
    /// Steps `steps` times with seeded random actions (or zero actions) and checks that everything stays finite.
    static func run(_ env: BipedVectorEnvironment, steps: Int, random: Bool = true) -> Bool {
        let buffers = StepBuffers(environmentCount: env.environmentCount, observationCount: env.observationCount)
        env.reset(seed: 5, into: buffers)
        var generator = SeededGenerator(seed: 5)
        var finite = true
        let zero = [Float](repeating: 0, count: env.environmentCount * env.actionCount)
        for _ in 0..<steps {
            env.step(actions: random ? Humanoid.randomActions(zero.count, using: &generator) : zero, into: buffers)
            finite = finite && buffers.observations.allSatisfy(\.isFinite) && buffers.rewards.allSatisfy(\.isFinite)
                && (0..<env.environmentCount).allSatisfy { env.rewardTerms(environment: $0).allSatisfy(\.isFinite) }
        }
        return finite
    }

    @Test func naturalPresetRunsOnTheHumanoid() throws {
        let env = try DescribedCharacter.environment(try CharacterDescription.humanoid(),
                                                     configuration: .natural(), count: 8, threads: 4)
        #expect(env.layout.range(of: .gaitClock).count == 4)
        #expect(Self.run(env, steps: 200))
        #expect(env.instabilityCount == 0)
    }

    @Test func naturalPresetRunsOnTheDigitigradeCharacter() throws {
        let env = try DescribedCharacter.environment(try DigitigradeCharacter.description(),
                                                     configuration: .natural(), count: 8, threads: 4)
        #expect(env.actionCount == 20)
        #expect(Self.run(env, steps: 200))
        #expect(env.instabilityCount == 0)
    }

    @Test func defaultConfigurationKeepsItsShapeAndFormat() throws {
        let env = try Humanoid.environment(count: 1, threads: 1)
        #expect(env.observationCount == 306)
        #expect(env.layout.range(of: .gaitClock).isEmpty)
        #expect(env.layout.footMirrorPairs.count == 1)
        // The new options are absent from the encoded default and optional when decoding older files.
        let encoded = try JSONEncoder().encode(BipedEnvironmentConfiguration())
        let text = String(decoding: encoded, as: UTF8.self)
        #expect(!text.contains("gaitClock") && !text.contains("muscleActuation") && !text.contains("motionShaping"))
        let decoded = try JSONDecoder().decode(BipedEnvironmentConfiguration.self, from: encoded)
        #expect(decoded == BipedEnvironmentConfiguration())
        let natural = BipedEnvironmentConfiguration.natural()
        let roundTrip = try JSONDecoder().decode(BipedEnvironmentConfiguration.self, from: JSONEncoder().encode(natural))
        #expect(roundTrip == natural)
        let roles = try JSONDecoder().decode(CharacterRoles.self, from: JSONEncoder().encode(Humanoid.roles))
        #expect(roles == Humanoid.roles && roles.upReferenceBody == nil)
        // Default weights leave every new term at zero.
        #expect(RewardTerm.allCases.dropFirst(RewardTerm.legacyCount).allSatisfy { RewardTerm.defaultWeights[$0.rawValue] == nil })
    }

    @Test func invalidNaturalSettingsAreRejected() throws {
        var configuration = BipedEnvironmentConfiguration.natural()
        configuration.gaitClock?.minimumStanceFraction = 0.9
        #expect(throws: BipedError.self) { try configuration.validate() }
        configuration = .natural()
        configuration.muscleActuation?.lowPassCutoffHertz = 0
        #expect(throws: BipedError.self) { try configuration.validate() }
        configuration = .natural()
        configuration.muscleActuation?.maximumSpeeds = ["no_such_joint": 10]
        #expect(throws: BipedError.self) { try TinyBiped.environment(configuration) }
        try BipedEnvironmentConfiguration.natural().validate()
    }

    /// Prints the mean raw and weighted value of every reward term under random and zero actions on the humanoid with
    /// the preset on, over steps that did not end an episode. Asserts that no new term exceeds about a tenth of the task reward.
    @Test func printsPerTermMagnitudes() throws {
        let description = try CharacterDescription.humanoid()
        let configuration = BipedEnvironmentConfiguration.natural()
        let count = 8, steps = 150
        var table: [String: [Double]] = [:]
        for random in [true, false] {
            let env = try DescribedCharacter.environment(description, configuration: configuration, count: count, threads: 4)
            let buffers = StepBuffers(environmentCount: count, observationCount: env.observationCount)
            env.reset(seed: 21, into: buffers)
            var generator = SeededGenerator(seed: 21)
            let terms = RewardTerm.allCases.count
            var raw = [Double](repeating: 0, count: terms), samples = 0
            let weights = RewardTerm.allCases.map { configuration.rewardWeights[$0.rawValue] ?? 0 }
            let zero = [Float](repeating: 0, count: count * env.actionCount)
            for _ in 0..<steps {
                env.step(actions: random ? Humanoid.randomActions(zero.count, using: &generator) : zero, into: buffers)
                for e in 0..<count where !buffers.terminated[e] && !buffers.truncated[e] {
                    for t in 0..<terms { raw[t] += env.instance(e).rawTerms[t] }
                    samples += 1
                }
            }
            for t in 0..<terms {
                let mean = raw[t] / Double(max(samples, 1))
                table[RewardTerm.allCases[t].rawValue, default: []] += [mean, weights[t] * mean]
            }
        }
        print("magnitudes: term | random raw | random weighted | zero raw | zero weighted")
        var task = 0.0, largestNew = 0.0
        for (index, term) in RewardTerm.allCases.enumerated() {
            let row = table[term.rawValue] ?? []
            print("magnitudes: \(term.rawValue) | " + row.map { String(format: "%.4g", $0) }.joined(separator: " | "))
            if [.linearVelocityTracking, .yawRateTracking, .uprightness, .height, .alive].contains(term) {
                task += row.count > 1 ? row[1] : 0
            }
            if index >= RewardTerm.legacyCount { largestNew = max(largestNew, abs(row.count > 1 ? row[1] : 0)) }
        }
        print("magnitudes: task reward (random) \(String(format: "%.4g", task)), largest new term \(String(format: "%.4g", largestNew))")
        #expect(largestNew < 0.12 * task)
    }
}
