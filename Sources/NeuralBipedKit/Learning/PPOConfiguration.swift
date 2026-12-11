import Foundation

/// PPO settings. Defaults follow common practice for locomotion with many parallel environments.
///
/// **Learning-rate rule (once per update, on the approximate KL of its last minibatch):** an update runs at one
/// rate. The KL of a minibatch measures how far the policy has moved since the rollout was collected, so the last
/// one is the update's whole step. If it is above 2·`targetKL` the rate is divided by `learningRateFactor`; below
/// `targetKL`/2 it is multiplied by it; it is kept within [`minimumLearningRate`, `maximumLearningRate`].
/// **Early stop:** the rest of an update is skipped once a minibatch's KL exceeds
/// `earlyStopKLMultiple`·`targetKL`, which also lowers the rate.
public struct PPOConfiguration: Codable, Sendable, Equatable {
    /// A positive override for the existing Gaussian entropy term. Nil or zero preserves the saved network loss.
    public var entropyCoefficient: Double?
    var lossNetwork: ActorCriticConfiguration {
        var result = network
        if let entropyCoefficient, entropyCoefficient > 0 { result.entropyCoefficient = Float(entropyCoefficient) }
        return result
    }
    public var network: ActorCriticConfiguration
    /// Steps collected per environment per update (T).
    public var stepsPerRollout: Int
    public var epochs: Int
    /// Minibatches per epoch; `stepsPerRollout × environmentCount` must divide evenly.
    public var minibatchCount: Int
    public var gamma: Float
    public var lambda: Float
    public var clipRange: Float
    public var initialLearningRate: Float
    public var minimumLearningRate: Float
    public var maximumLearningRate: Float
    public var targetKL: Float
    public var learningRateFactor: Float
    public var earlyStopKLMultiple: Float
    /// Clip of normalised observations, in standard deviations.
    public var observationClip: Float
    /// Clip of normalised value targets, in standard deviations.
    public var returnClip: Float
    /// Mirror-symmetry augmentation; doubles each minibatch.
    public var mirror: MirrorSymmetry?
    /// Bootstrap from the final observation's value on truncation (correct). `false` treats truncation as
    /// termination; it exists only to measure what correct bootstrapping is worth.
    public var bootstrapOnTruncation: Bool
    public var seed: UInt64

    public init(network: ActorCriticConfiguration, stepsPerRollout: Int = 24, epochs: Int = 5, minibatchCount: Int = 4,
                gamma: Float = 0.99, lambda: Float = 0.95, clipRange: Float = 0.2, initialLearningRate: Float = 3e-4,
                minimumLearningRate: Float = 1e-6, maximumLearningRate: Float = 1e-2, targetKL: Float = 0.01,
                learningRateFactor: Float = 1.5, earlyStopKLMultiple: Float = 4, observationClip: Float = 10,
                returnClip: Float = 10, mirror: MirrorSymmetry? = nil, bootstrapOnTruncation: Bool = true, seed: UInt64 = 0) {
        precondition(stepsPerRollout > 0 && epochs > 0 && minibatchCount > 0, "rollout, epochs and minibatches must be positive")
        precondition(minimumLearningRate > 0 && minimumLearningRate <= initialLearningRate
                     && initialLearningRate <= maximumLearningRate, "learning rate outside its bounds")
        precondition(targetKL > 0 && learningRateFactor > 1 && earlyStopKLMultiple > 2, "KL settings out of range")
        if let mirror {
            precondition(mirror.observation.count == network.observationCount && mirror.action.count == network.actionCount,
                         "mirror maps do not match the network")
        }
        self.network = network
        self.stepsPerRollout = stepsPerRollout
        self.epochs = epochs
        self.minibatchCount = minibatchCount
        self.gamma = gamma
        self.lambda = lambda
        self.clipRange = clipRange
        self.initialLearningRate = initialLearningRate
        self.minimumLearningRate = minimumLearningRate
        self.maximumLearningRate = maximumLearningRate
        self.targetKL = targetKL
        self.learningRateFactor = learningRateFactor
        self.earlyStopKLMultiple = earlyStopKLMultiple
        self.observationClip = observationClip
        self.returnClip = returnClip
        self.mirror = mirror
        self.bootstrapOnTruncation = bootstrapOnTruncation
        self.seed = seed
    }

    /// The learning rate after an update whose last minibatch measured `kl`.
    public func adaptedLearningRate(_ rate: Float, kl: Float) -> Float {
        guard kl.isFinite else { return rate }
        if kl > 2 * targetKL { return max(rate / learningRateFactor, minimumLearningRate) }
        if kl < targetKL / 2 { return min(rate * learningRateFactor, maximumLearningRate) }
        return rate
    }
}

/// Everything one PPO update measured.
public struct UpdateReport: Codable, Sendable, Equatable {
    /// 1 for the first update.
    public var update: Int
    /// Environment steps collected so far, all environments together.
    public var environmentSteps: Int

    // Means over the minibatches that were applied (NaN if none was).
    public var policyLoss: Float
    public var valueLoss: Float
    public var entropy: Float
    public var approximateKL: Float
    public var maximumKL: Float
    public var clipFraction: Float
    public var gradientNorm: Float
    public var maximumGradientNorm: Float

    /// Minibatches run, including skipped ones.
    public var minibatches: Int
    /// Minibatches skipped because the loss or gradient was non-finite.
    public var nonFiniteMinibatches: Int
    public var epochsCompleted: Int
    public var earlyStopped: Bool
    public var learningRateAtStart: Float
    public var learningRate: Float
    public var clipRange: Float
    public var targetKL: Float

    public var meanLogStd: Float
    public var minimumLogStd: Float
    public var maximumLogStd: Float

    /// Over episodes that ended during this rollout; nil if none did.
    public var meanEpisodeReturn: Float?
    public var meanEpisodeLength: Float?
    public var completedEpisodes: Int
    public var meanReward: Float
    /// `1 − Var(return − value) / Var(return)` over the rollout, before the update.
    public var explainedVariance: Float

    public var collectionSeconds: Double
    public var updateSeconds: Double
    /// Rollout samples per second of collection.
    public var collectionSamplesPerSecond: Double
    /// Samples passed through the graph (epochs × minibatch rows, mirrored rows included) per second of update.
    public var updateSamplesPerSecond: Double
    /// Rollout samples per second of collection plus update.
    public var samplesPerSecond: Double

    /// Whether every loss, gradient and log-std figure is finite and no minibatch was skipped.
    public var isFinite: Bool {
        nonFiniteMinibatches == 0
            && [policyLoss, valueLoss, entropy, approximateKL, gradientNorm, meanLogStd, minimumLogStd, maximumLogStd].allSatisfy(\.isFinite)
    }
}
