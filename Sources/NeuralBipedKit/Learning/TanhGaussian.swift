import Foundation

/// The policy's action distribution: `u ~ N(mean, exp(logStd)²)` per dimension, action `a = tanh(u)`.
///
/// `log p(a) = Σ_j [ log N(u_j; mean_j, σ_j) − log(1 − tanh²(u_j)) ]`, with the change-of-variables term written
/// as `log(1 − tanh²u) = 2·(log 2 − u − softplus(−2u))`, which stays finite and accurate when `|u|` is large
/// (an action pinned at ±1), where `1 − tanh²u` itself rounds to zero.
public enum TanhGaussian {
    /// `log √(2π)`.
    public static let logSquareRootTwoPi: Float = 0.918_938_5

    /// `softplus(x) = log(1 + eˣ)` without overflow.
    @inlinable public static func softplus(_ x: Float) -> Float {
        max(x, 0) + log1pf(expf(-abs(x)))
    }

    /// `log(1 − tanh²u)`, the log-derivative of `tanh` at `u`.
    @inlinable public static func logTanhDerivative(_ u: Float) -> Float {
        2 * (0.693_147_2 - u - softplus(-2 * u))
    }

    /// Log-probability of one action, given its pre-tanh sample `u`, the mean and the log standard deviation.
    public static func logProbability(preTanh u: UnsafeBufferPointer<Float>, mean: UnsafeBufferPointer<Float>,
                                      logStd: UnsafeBufferPointer<Float>) -> Float {
        precondition(u.count == mean.count && u.count == logStd.count, "dimension mismatch")
        var total: Float = 0
        for j in 0..<u.count {
            let z = (u[j] - mean[j]) * expf(-logStd[j])
            total += -0.5 * z * z - logStd[j] - logSquareRootTwoPi - logTanhDerivative(u[j])
        }
        return total
    }

    /// Log-probability of one action from arrays.
    public static func logProbability(preTanh u: [Float], mean: [Float], logStd: [Float]) -> Float {
        u.withUnsafeBufferPointer { u in
            mean.withUnsafeBufferPointer { m in logStd.withUnsafeBufferPointer { logProbability(preTanh: u, mean: m, logStd: $0) } }
        }
    }

    /// Entropy of the Gaussian before the tanh, `Σ (logStd + ½·log(2πe))`. The tanh-squashed entropy has no closed
    /// form; this is the bonus PPO uses.
    public static func gaussianEntropy(logStd: [Float]) -> Float {
        logStd.reduce(0) { $0 + $1 + 0.5 + logSquareRootTwoPi }
    }
}
