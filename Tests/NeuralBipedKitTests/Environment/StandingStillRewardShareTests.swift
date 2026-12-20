import Foundation
import Testing
@testable import NeuralBipedKit

/// How much of a perfectly tracked step the built-in humanoid earns by holding its standing pose, under each
/// single-command scenario of the locomotion and signed-turn suites. The working hypothesis is that standing still
/// is a strong local optimum of the default reward: this measures the share rather than assuming it, with the
/// default tracking width and with half of it. The shares are printed, not asserted. The test asserts only what it
/// can know: every weighted term is finite, the humanoid stays up for the whole second, and for a character that is
/// not moving the tracking terms follow their formulas, `exp(-|command|² / σ²)`.
@Suite struct StandingStillRewardShareTests {
    /// Terms a perfectly tracking, upright, alive policy earns in full: their raw value is 1.
    static let perfectTerms: [RewardTerm] = [.linearVelocityTracking, .yawRateTracking, .uprightness, .height, .alive]

    @Test func standingStillRewardShare() throws {
        let builtIn = try #require(CharacterRegistry.named("humanoid"))
        let description = try builtIn.make([:])
        let defaults = try RunConfiguration.defaults(character: .builtIn(name: "humanoid", options: [:]))
        let task = try BipedTrainingTask(character: description, simulation: defaults.simulation)
        var base = defaults.environment.withoutPerturbations()
        base.resetNoise.jointPosition = 0
        base.resetNoise.jointVelocity = 0
        base.resetNoise.yaw = 0

        let character = try EvaluationCharacter(description, simulation: defaults.simulation, environment: defaults.environment)
        let scenarios = EvaluationSuite.locomotion(for: character, episodes: 1).scenarios
            + EvaluationSuite.signedTurns(for: character, episodes: 1).scenarios
        let commands = scenarios.filter { $0.kind == .nominal && $0.commands.count == 1 }.map { ($0.name, $0.commands[0]) }
        #expect(commands.contains { $0.0 == "walk-forward-slow" } && commands.contains { $0.0 == "turn-left" })

        let terms = RewardTerm.allCases
        let index = Dictionary(uniqueKeysWithValues: terms.enumerated().map { ($1, $0) })
        let weight = { (term: RewardTerm) in base.rewardWeights[term.rawValue] ?? 0 }
        let perfect = Self.perfectTerms.map(weight).reduce(0, +)
        var lines = ["Standing still against a perfect step (\(String(format: "%.2f", perfect)) per step before penalties):",
                     "sigma  scenario             command (fwd, lat, yaw)   tracking+posture  share   net    terms"]

        let defaultSigma = base.rewardShaping.trackingSigma
        for sigma in [defaultSigma, 0.5 * defaultSigma] {
            var configuration = base
            configuration.rewardShaping.trackingSigma = sigma
            let environment = try #require(
                try task.makeEnvironment(configuration: configuration, count: 1, threads: 1) as? BipedVectorEnvironment)
            environment.staggersFirstEpisodes = false
            let steps = Int((1 / environment.controlTimestep).rounded())
            let zero = [Float](repeating: 0, count: environment.actionCount)

            for (name, segment) in commands {
                let buffers = StepBuffers(environmentCount: 1, observationCount: environment.observationCount)
                environment.reset(seed: 7, into: buffers)
                environment.instance(0).setEvaluationCommand(segment.vector)
                var sums = [Double](repeating: 0, count: terms.count)
                var linear = 0.0, yaw = 0.0
                for _ in 0..<steps {
                    environment.step(actions: zero, into: buffers)
                    #expect(!buffers.terminated[0] && !buffers.truncated[0], "\(name): the standing humanoid fell or timed out")
                    let weighted = environment.rewardTerms(environment: 0)
                    for t in 0..<min(weighted.count, sums.count) { sums[t] += weighted[t] }
                    linear += environment.instance(0).rawTerms[index[.linearVelocityTracking]!]
                    yaw += environment.instance(0).rawTerms[index[.yawRateTracking]!]
                }
                let mean = sums.map { $0 / Double(steps) }
                let finite = mean.allSatisfy { $0.isFinite }
                #expect(finite, "\(name): a reward term is not finite")

                // A character holding still: planar speed and yaw rate are close to zero, so tracking is close to
                // exp(-|command|² / σ²). The tolerance covers the small sway of a humanoid standing unassisted.
                let planar = segment.forward * segment.forward + segment.lateral * segment.lateral
                let expectedLinear = exp(-planar / (sigma * sigma))
                let expectedYaw = exp(-segment.yawRate * segment.yawRate / (sigma * sigma))
                #expect(abs(linear / Double(steps) - expectedLinear) < 0.05,
                        "\(name): linear tracking \(linear / Double(steps)) against \(expectedLinear)")
                #expect(abs(yaw / Double(steps) - expectedYaw) < 0.05,
                        "\(name): yaw tracking \(yaw / Double(steps)) against \(expectedYaw)")

                let earned = Self.perfectTerms.map { mean[index[$0]!] }.reduce(0, +)
                let net = mean.reduce(0, +)
                let named = terms.enumerated().filter { abs(mean[$0.offset]) > 5e-4 }
                    .map { "\($0.element.rawValue) \(String(format: "%.3f", mean[$0.offset]))" }.joined(separator: ", ")
                let label = name.padding(toLength: 19, withPad: " ", startingAt: 0)
                lines.append(String(format: "%.3f  ", sigma) + label + String(
                    format: "  (%5.2f, %5.2f, %5.2f)        %.3f             %3.0f%%   %.3f  ",
                    segment.forward, segment.lateral, segment.yawRate, earned, 100 * earned / perfect, net) + named)
            }
        }
        print(lines.joined(separator: "\n"))
    }
}
