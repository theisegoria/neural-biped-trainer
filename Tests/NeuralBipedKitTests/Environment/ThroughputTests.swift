import Foundation
import Testing
@testable import NeuralBipedKit

/// Prints control steps per second; asserts nothing about speed (the machine is shared).
@Suite(.serialized) struct EnvironmentThroughputTests {
    @Test func printsControlStepsPerSecond() throws {
        let cores = ProcessorInfo.performanceCoreCount
        // Random actions make episodes short, so resets (and their domain randomisation) are part of the cost; the
        // last line shows the same load without randomisation, noise or pushes.
        let runs = [(1, 1, true), (cores, 32, true), (cores, 64, true), (cores, 64, false)]
        for (threads, count, randomised) in runs {
            let env = try Humanoid.environment(randomised ? BipedEnvironmentConfiguration() : Humanoid.quiet,
                                               count: count, threads: threads)
            let buffers = StepBuffers(environmentCount: count, observationCount: env.observationCount)
            env.reset(seed: 1, into: buffers)
            var generator = SeededGenerator(seed: 1)
            let actions = Humanoid.randomActions(count * env.actionCount, using: &generator)
            for _ in 0..<5 { env.step(actions: actions, into: buffers) }
            let clock = ContinuousClock()
            var steps = 0
            let start = clock.now
            while clock.now - start < .seconds(1.5) {
                env.step(actions: actions, into: buffers)
                steps += count
            }
            let elapsed = (clock.now - start) / .seconds(1)
            print("throughput: \(threads) thread(s) × \(count) env(s): \(Int(Double(steps) / elapsed)) control steps/s "
                  + "(\(env.configuration.controlDecimation) physics steps each\(randomised ? "" : ", no randomisation"))")
            #expect(steps > 0)
        }
    }
}
