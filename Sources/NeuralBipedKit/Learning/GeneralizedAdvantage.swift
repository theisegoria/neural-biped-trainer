import Foundation

/// Generalised advantage estimation, GAE(λ) (Schulman et al. 2016), over a time-major rollout.
///
/// Per environment, backwards in time, with `next` the value of the state after step `t`:
/// - **terminated:** `next = 0` and the advantage does not carry over from step `t + 1` (that is a new episode);
/// - **truncated:** `next = bootstrapValue[t]`, the value of the episode's final observation, and the advantage
///   does not carry over either;
/// - otherwise `next = values[t + 1]` (or `lastValues` at the final step) and it carries over.
///
/// `δ = r + γ·next − V`, `A_t = δ + γλ·A_{t+1}·carry`, `return = A + V`. Values are in return units.
public enum GeneralizedAdvantage {
    public static func compute(rewards: [Float], values: [Float], terminated: [Bool], truncated: [Bool],
                               bootstrapValues: [Float], lastValues: [Float], stepCount: Int, environmentCount: Int,
                               gamma: Float, lambda: Float, advantages: inout [Float], returns: inout [Float]) {
        let rows = stepCount * environmentCount
        precondition(rewards.count >= rows && values.count >= rows && terminated.count >= rows
                     && truncated.count >= rows && bootstrapValues.count >= rows && lastValues.count >= environmentCount
                     && advantages.count >= rows && returns.count >= rows, "GAE buffers too small")
        for e in 0..<environmentCount {
            var carried: Float = 0
            for t in stride(from: stepCount - 1, through: 0, by: -1) {
                let i = t * environmentCount + e
                let next: Float, carry: Float
                if terminated[i] {
                    next = 0; carry = 0
                } else if truncated[i] {
                    next = bootstrapValues[i]; carry = 0
                } else {
                    next = t == stepCount - 1 ? lastValues[e] : values[i + environmentCount]; carry = 1
                }
                let delta = rewards[i] + gamma * next - values[i]
                carried = delta + gamma * lambda * carry * carried
                advantages[i] = carried
                returns[i] = carried + values[i]
            }
        }
    }

    /// GAE over a rollout buffer, writing its `advantages` and `returns`.
    public static func compute(_ buffer: RolloutBuffer, gamma: Float, lambda: Float) {
        compute(rewards: buffer.rewards, values: buffer.values, terminated: buffer.terminated, truncated: buffer.truncated,
                bootstrapValues: buffer.bootstrapValues, lastValues: buffer.lastValues, stepCount: buffer.stepCount,
                environmentCount: buffer.environmentCount, gamma: gamma, lambda: lambda,
                advantages: &buffer.advantages, returns: &buffer.returns)
    }
}
