import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct EnvironmentStaggerTests {
    /// Steps a box that never falls and records the steps at which each environment reached its time limit.
    static func timeLimits(staggered: Bool, count: Int, steps: Int) throws -> (episode: Int, limits: [[Int]]) {
        let character = try StableBox.character()
        var configuration = character.environment
        configuration.assistStrength = 0
        configuration.episodeSeconds = 1
        let env = try BipedVectorEnvironment(model: character.makeModel(), roles: character.roles, configuration: configuration,
                                             environmentCount: count, threadCount: 1)
        env.staggersFirstEpisodes = staggered
        let buffers = StepBuffers(environmentCount: count, observationCount: env.observationCount)
        env.reset(seed: 3, into: buffers)
        let actions = [Float](repeating: 0, count: count * env.actionCount)
        var limits = [[Int]](repeating: [], count: count)
        for step in 1...steps {
            env.step(actions: actions, into: buffers)
            for e in 0..<count where buffers.truncated[e] { limits[e].append(step) }
            #expect(!buffers.terminated.contains(true), "the box should not fall")
        }
        return (env.instance(0).settings.episodeSteps, limits)
    }

    @Test func firstEpisodesEndAtSpreadTimesAndLaterOnesRunWhole() throws {
        let count = 4
        let plain = try Self.timeLimits(staggered: false, count: count, steps: 1)
        let episode = plain.episode
        try #require(episode >= 8)
        let run = try Self.timeLimits(staggered: true, count: count, steps: 2 * episode)
        for e in 0..<count {
            let first = episode - e * episode / count
            // The first episode is cut short by its lead; the next runs the whole time limit.
            #expect(run.limits[e].prefix(2) == [first, first + episode], "environment \(e): \(run.limits[e])")
        }
        // Off by default: every environment reaches its limit on the same step.
        let synchronous = try Self.timeLimits(staggered: false, count: count, steps: episode)
        #expect(synchronous.limits.allSatisfy { $0 == [episode] })
    }
}
