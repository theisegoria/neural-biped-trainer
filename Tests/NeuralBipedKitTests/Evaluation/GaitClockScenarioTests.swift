import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct GaitClockScenarioTests {
    /// A passive policy. Inspect exactly what the evaluator supplied at each step.
    private final class Probe: EvaluationPolicy {
        let observationCount: Int
        let actionCount: Int
        var steps: [[Float]] = []

        init(_ env: BipedVectorEnvironment) {
            observationCount = env.observationCount
            actionCount = env.actionCount
        }

        func actions(observations: [Float], rows: Int, into actions: inout [Float]) {
            steps.append(observations)
            actions = Array(repeating: 0, count: rows * actionCount)
        }
    }

    @Test func phaseTracksEveryCommandChangeAndHoldsWhenStopped() throws {
        var environment = BipedEnvironmentConfiguration()
        var clock = BipedEnvironmentConfiguration.GaitClock()
        clock.randomizePhaseAtReset = false
        environment.gaitClock = clock
        let character = try StableBox.character(environment: environment)
        let dt = character.simulation.timestep * Double(environment.controlDecimation)
        var scenario = EvaluationTesting.scenario(seconds: 18 * dt, episodes: 2)
        scenario.commands = [
            CommandSegment(),
            CommandSegment(startSeconds: (3 * dt).nextUp, forward: 0.45),
            CommandSegment(startSeconds: 8 * dt, lateral: -0.2),
            CommandSegment(startSeconds: 11 * dt, yawRate: 0.4),
            CommandSegment(startSeconds: 14 * dt),
        ]
        let runner = ScenarioRunner(character: character, threadCount: 1)
        #expect(scenario.command(at: 3 * dt).forward == 0.45)
        let env = try runner.makeEnvironment(scenario, push: nil)
        let phase = env.layout.range(of: .gaitClock).lowerBound
        let command = env.layout.range(of: .command).lowerBound
        let probe = Probe(env)
        _ = try runner.run(scenario, policy: probe, recorder: nil)
        try #require(probe.steps.count == 18)
        var expected = 0.0
        for (step, observation) in probe.steps.enumerated() {
            let value = scenario.command(at: Double(step) * dt).vector
            for episode in 0..<scenario.episodes {
                let start = episode * env.observationCount
                for axis in 0..<3 {
                    #expect(observation[start + command + axis] == Float(value[axis]))
                }
                for foot in 0..<2 {
                    let index = start + phase + 2 * foot
                    let angle = 2 * Double.pi * (expected + 0.5 * Double(foot))
                    #expect(abs(Double(observation[index]) - sin(angle)) < 1e-6)
                    #expect(abs(Double(observation[index + 1]) - cos(angle)) < 1e-6)
                }
            }
            if value != .zero {
                let hz = MotionMath.strideFrequency(speed: hypot(value.x, value.y), legLength: character.nominalHeight,
                                                    gravity: character.gravity, clock: clock)
                expected += hz * dt
            }
        }
    }
}
