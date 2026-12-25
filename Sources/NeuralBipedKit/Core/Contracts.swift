import Foundation

// Shared contracts. Physics, Environment, Learning and Formats are written against these types and do not
// import each other's internals. Change this file only in the main session: every module depends on it.

/// The library version, written into checkpoints and export bundles.
public enum NeuralBipedKit {
    public static let version = "0.1.0"
}

// MARK: - Networks as plain data

public enum Activation: String, Codable, Sendable, CaseIterable {
    case identity, tanh, relu, elu
}

/// One fully connected layer, `y = W x + b`. `weights` is row-major: `weights[o * inputCount + i]`.
public struct DenseLayer: Codable, Sendable, Equatable {
    public var inputCount: Int
    public var outputCount: Int
    public var weights: [Float]
    public var biases: [Float]

    public init(inputCount: Int, outputCount: Int, weights: [Float], biases: [Float]) {
        precondition(weights.count == inputCount * outputCount && biases.count == outputCount, "layer shape mismatch")
        self.inputCount = inputCount
        self.outputCount = outputCount
        self.weights = weights
        self.biases = biases
    }
}

/// A multilayer perceptron. `hiddenActivation` follows every layer but the last; `outputActivation` follows the last.
public struct MLPWeights: Codable, Sendable, Equatable {
    public var layers: [DenseLayer]
    public var hiddenActivation: Activation
    public var outputActivation: Activation

    public init(layers: [DenseLayer], hiddenActivation: Activation, outputActivation: Activation) {
        precondition(!layers.isEmpty, "an MLP needs a layer")
        for (a, b) in zip(layers, layers.dropFirst()) { precondition(a.outputCount == b.inputCount, "layer chain mismatch") }
        self.layers = layers
        self.hiddenActivation = hiddenActivation
        self.outputActivation = outputActivation
    }

    public var inputCount: Int { layers[0].inputCount }
    public var outputCount: Int { layers[layers.count - 1].outputCount }
}

/// Running mean and variance of a vector, applied as `clamp((x - mean) / sqrt(variance + epsilon), -clip, clip)`.
public struct NormalizerState: Codable, Sendable, Equatable {
    public static let epsilon: Float = 1e-8
    public var mean: [Float]
    public var variance: [Float]
    /// Samples seen. Zero means "identity": mean 0, variance 1.
    public var count: Double
    public var clip: Float

    public init(mean: [Float], variance: [Float], count: Double, clip: Float = 10) {
        precondition(mean.count == variance.count, "normalizer shape mismatch")
        self.mean = mean
        self.variance = variance
        self.count = count
        self.clip = clip
    }

    public static func identity(count: Int, clip: Float = 10) -> NormalizerState {
        NormalizerState(mean: .init(repeating: 0, count: count), variance: .init(repeating: 1, count: count), count: 0, clip: clip)
    }
}

/// Everything needed to run a trained policy, and nothing needed only to train it. This is what CPU inference,
/// evaluation and every exporter consume.
///
/// Semantics, the same in training, evaluation and export:
/// `mean = actor(normalize(observation))`, with the actor's `outputActivation` being `.identity`;
/// stochastic action `a = tanh(mean + exp(logStd) * noise)`; deterministic action `a = tanh(mean)`.
/// Actions are in [-1, 1] per dimension; the environment maps them to joint targets.
/// An exported graph is `observation -> normalize -> actor -> tanh`.
public struct PolicySnapshot: Codable, Sendable, Equatable {
    public var actor: MLPWeights
    public var observationNormalizer: NormalizerState
    /// State-independent log standard deviation, one per action dimension.
    public var logStd: [Float]

    public init(actor: MLPWeights, observationNormalizer: NormalizerState, logStd: [Float]) {
        precondition(actor.inputCount == observationNormalizer.mean.count, "normalizer does not match the actor's input")
        precondition(actor.outputCount == logStd.count, "logStd does not match the actor's output")
        self.actor = actor
        self.observationNormalizer = observationNormalizer
        self.logStd = logStd
    }

    public var observationCount: Int { actor.inputCount }
    public var actionCount: Int { actor.outputCount }
}

// MARK: - Environments

/// The result of stepping every environment once. Arrays are allocated once and overwritten by each step.
/// Layout is environment-major: `observations[e * observationCount + i]`.
public final class StepBuffers {
    public let environmentCount: Int
    public let observationCount: Int
    /// The observation to act on next. For an environment that just ended, this is the first observation of its
    /// next episode (environments reset themselves).
    public var observations: [Float]
    public var rewards: [Float]
    /// The episode ended because of the dynamics (a fall). The value of the next state is zero.
    public var terminated: [Bool]
    /// The episode ended because of a limit (time, or a supervisor reset). The value of the next state is not zero:
    /// bootstrap from `finalObservations`.
    public var truncated: [Bool]
    /// Where `terminated` or `truncated` is set, the last observation of the episode that ended. Elsewhere undefined.
    public var finalObservations: [Float]

    public init(environmentCount: Int, observationCount: Int) {
        self.environmentCount = environmentCount
        self.observationCount = observationCount
        observations = .init(repeating: 0, count: environmentCount * observationCount)
        finalObservations = observations
        rewards = .init(repeating: 0, count: environmentCount)
        terminated = .init(repeating: false, count: environmentCount)
        truncated = .init(repeating: false, count: environmentCount)
    }
}

/// A batch of environments stepped together. Implementations reset an environment themselves when its episode ends,
/// so a caller never sees a "done" environment. Not thread-safe: one caller at a time.
public protocol VectorEnvironment: AnyObject {
    var environmentCount: Int { get }
    var observationCount: Int { get }
    var actionCount: Int { get }

    /// Starts every environment on a new episode. The same seed gives the same episodes.
    func reset(seed: UInt64, into buffers: StepBuffers)

    /// Steps every environment with `actions` (environment-major, each value in [-1, 1]) and overwrites `buffers`.
    func step(actions: [Float], into buffers: StepBuffers)
}

// MARK: - Errors

/// Errors carry what went wrong and, where there is one, what to do about it. They are shown to the user as written.
public struct BipedError: LocalizedError, CustomStringConvertible, Sendable, Equatable {
    public var message: String
    public var recovery: String?

    public init(_ message: String, recovery: String? = nil) {
        self.message = message
        self.recovery = recovery
    }

    // The app and command-line helpers surface Foundation's localizedDescription.
    public var errorDescription: String? { description }
    public var description: String { recovery.map { "\(message) \($0)" } ?? message }
}

// MARK: - Deterministic randomness

/// SplitMix64: small, fast, and identical everywhere. Every random choice in the kit draws from one of these, seeded
/// from the run's seed, so a run is reproducible.
public struct SeededGenerator: RandomNumberGenerator, Sendable, Codable, Equatable {
    public var state: UInt64

    public init(seed: UInt64) { state = seed }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// A standard normal sample (Box–Muller).
    public mutating func nextGaussian() -> Float {
        let u1 = max(Float.random(in: 0..<1, using: &self), .leastNormalMagnitude)
        let u2 = Float.random(in: 0..<1, using: &self)
        return (-2 * Foundation.log(u1)).squareRoot() * Foundation.cos(2 * .pi * u2)
    }

    /// An independent generator for a sub-stream (an environment index, a module).
    public func split(_ stream: UInt64) -> SeededGenerator {
        var g = SeededGenerator(seed: state ^ (stream &* 0xD6E8_FEB8_6659_FD93))
        _ = g.next()
        return g
    }
}
