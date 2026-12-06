import Foundation
@testable import NeuralBipedKit

/// The reference humanoid with hand-written roles, and helpers shared by the environment tests.
enum Humanoid {
    static let roles = CharacterRoles(
        rootBody: "pelvis", footBodies: ["left_foot", "right_foot"],
        mirrorPairs: [.init(left: "l_upper_leg_flexion", right: "r_upper_leg_flexion"),
                      .init(left: "l_lower_leg_flexion", right: "r_lower_leg_flexion")],
        nominalHeight: 0.9523)

    static var url: URL { Fixtures.url("canonical_humanoid.reference.xml") }

    /// The task with nothing random but the reset noise.
    static var quiet: BipedEnvironmentConfiguration { BipedEnvironmentConfiguration().withoutPerturbations() }

    static func environment(_ configuration: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration(),
                            count: Int = 4, threads: Int = 2) throws -> BipedVectorEnvironment {
        try BipedVectorEnvironment(contentsOf: url, roles: roles, configuration: configuration,
                                   environmentCount: count, threadCount: threads)
    }

    /// Deterministic pseudo-random actions in [-1, 1].
    static func randomActions(_ count: Int, using generator: inout SeededGenerator) -> [Float] {
        (0..<count).map { _ in Float.random(in: -1...1, using: &generator) }
    }

    /// Steps `steps` times with seeded random actions and returns every buffer concatenated.
    static func trace(_ env: BipedVectorEnvironment, seed: UInt64, steps: Int) -> [Float] {
        let buffers = StepBuffers(environmentCount: env.environmentCount, observationCount: env.observationCount)
        env.reset(seed: seed, into: buffers)
        var generator = SeededGenerator(seed: 99)
        var trace = buffers.observations
        for _ in 0..<steps {
            env.step(actions: randomActions(env.environmentCount * env.actionCount, using: &generator), into: buffers)
            trace += buffers.observations + buffers.rewards
            trace += buffers.terminated.map { $0 ? 1 : 0 } + buffers.truncated.map { $0 ? 1 : 0 }
        }
        return trace
    }
}
