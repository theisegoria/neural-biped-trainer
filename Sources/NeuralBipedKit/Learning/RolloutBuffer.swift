import Foundation

/// Fixed-size storage for one rollout of `stepCount` steps × `environmentCount` environments.
///
/// Layout is **time-major**: the sample of environment `e` at step `t` is row `t * environmentCount + e`; vector
/// fields use `row * width + i`. Arrays are allocated once and overwritten by every rollout.
public final class RolloutBuffer {
    public let stepCount: Int
    public let environmentCount: Int
    public let observationCount: Int
    public let actionCount: Int

    /// Observations as the policy saw them (normalised with the statistics in force during collection).
    public var observations: [Float]
    /// Pre-tanh action samples `u`; the environment received `tanh(u)`.
    public var preTanhActions: [Float]
    /// Tanh-Gaussian log-probability of each action under the collecting policy.
    public var logProbabilities: [Float]
    public var rewards: [Float]
    /// Value estimates of `observations`, in return units (not normalised).
    public var values: [Float]
    public var terminated: [Bool]
    public var truncated: [Bool]
    /// Where `truncated` is set: the value of the episode's final observation, in return units. Elsewhere unused.
    public var bootstrapValues: [Float]
    /// Value of the observation after the last step, per environment (return units).
    public var lastValues: [Float]
    /// Written by `GeneralizedAdvantage.compute(_:gamma:lambda:)`.
    public var advantages: [Float]
    /// Written by `GeneralizedAdvantage.compute(_:gamma:lambda:)`: `advantages + values`.
    public var returns: [Float]

    public init(stepCount: Int, environmentCount: Int, observationCount: Int, actionCount: Int) {
        precondition(stepCount > 0 && environmentCount > 0 && observationCount > 0 && actionCount > 0, "empty rollout")
        self.stepCount = stepCount
        self.environmentCount = environmentCount
        self.observationCount = observationCount
        self.actionCount = actionCount
        let rows = stepCount * environmentCount
        observations = .init(repeating: 0, count: rows * observationCount)
        preTanhActions = .init(repeating: 0, count: rows * actionCount)
        logProbabilities = .init(repeating: 0, count: rows)
        rewards = .init(repeating: 0, count: rows)
        values = .init(repeating: 0, count: rows)
        terminated = .init(repeating: false, count: rows)
        truncated = .init(repeating: false, count: rows)
        bootstrapValues = .init(repeating: 0, count: rows)
        lastValues = .init(repeating: 0, count: environmentCount)
        advantages = .init(repeating: 0, count: rows)
        returns = .init(repeating: 0, count: rows)
    }

    /// Samples per rollout.
    public var sampleCount: Int { stepCount * environmentCount }

    /// The row of environment `environment` at step `step`.
    @inlinable public func row(step: Int, environment: Int) -> Int { step * environmentCount + environment }
}
