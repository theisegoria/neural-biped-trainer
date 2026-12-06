import Foundation

/// Shape and loss settings of the actor–critic.
public struct ActorCriticConfiguration: Codable, Sendable, Equatable {
    public var observationCount: Int
    public var actionCount: Int
    public var actorHidden: [Int]
    public var criticHidden: [Int]
    /// `.tanh` or `.elu`.
    public var hiddenActivation: Activation
    /// Starting log standard deviation of every action dimension (−0.5: σ ≈ 0.61, before tanh).
    public var initialLogStd: Float
    /// Weight of the value loss (mean squared error on normalised returns) in the total loss.
    public var valueLossCoefficient: Float
    /// Weight of the Gaussian entropy bonus.
    public var entropyCoefficient: Float
    /// When set, the value loss is clipped around the collecting critic's prediction (PPO2 style), in normalised
    /// return units. Off by default: Andrychowicz et al. 2021 found value clipping does not help.
    public var valueClipRange: Float?
    /// Global-norm gradient clip over every parameter.
    public var maxGradientNorm: Float
    public var adamBeta1: Float
    public var adamBeta2: Float
    public var adamEpsilon: Float

    public init(observationCount: Int, actionCount: Int, actorHidden: [Int] = [256, 256], criticHidden: [Int] = [256, 256],
                hiddenActivation: Activation = .elu, initialLogStd: Float = -0.5, valueLossCoefficient: Float = 0.5,
                entropyCoefficient: Float = 0.001, valueClipRange: Float? = nil, maxGradientNorm: Float = 1,
                adamBeta1: Float = 0.9, adamBeta2: Float = 0.999, adamEpsilon: Float = 1e-8) {
        precondition(observationCount > 0 && actionCount > 0, "empty network")
        precondition(hiddenActivation == .tanh || hiddenActivation == .elu, "hidden activation must be tanh or elu")
        precondition((actorHidden + criticHidden).allSatisfy { $0 > 0 }, "hidden widths must be positive")
        self.observationCount = observationCount
        self.actionCount = actionCount
        self.actorHidden = actorHidden
        self.criticHidden = criticHidden
        self.hiddenActivation = hiddenActivation
        self.initialLogStd = initialLogStd
        self.valueLossCoefficient = valueLossCoefficient
        self.entropyCoefficient = entropyCoefficient
        self.valueClipRange = valueClipRange
        self.maxGradientNorm = maxGradientNorm
        self.adamBeta1 = adamBeta1
        self.adamBeta2 = adamBeta2
        self.adamEpsilon = adamEpsilon
    }
}

/// The trainable parameters of the actor–critic, as plain data. The critic predicts *normalised* returns.
public struct ActorCriticParameters: Codable, Sendable, Equatable {
    public var actor: MLPWeights
    public var logStd: [Float]
    public var critic: MLPWeights

    public init(actor: MLPWeights, logStd: [Float], critic: MLPWeights) {
        precondition(actor.outputCount == logStd.count, "logStd does not match the actor")
        precondition(critic.outputCount == 1 && critic.inputCount == actor.inputCount, "critic shape mismatch")
        self.actor = actor
        self.logStd = logStd
        self.critic = critic
    }

    /// Fresh parameters: weights `N(0, gain²/fanIn)` and zero biases, with gain √2 for elu (5/3 for tanh) in hidden
    /// layers, 0.01 on the actor's output (actions start near zero) and 1 on the critic's.
    public static func initial(_ configuration: ActorCriticConfiguration, generator: inout SeededGenerator) -> ActorCriticParameters {
        let c = configuration
        let hiddenGain: Float = c.hiddenActivation == .tanh ? 5.0 / 3.0 : Float(2).squareRoot()
        func network(_ widths: [Int], outputGain: Float) -> MLPWeights {
            var layers: [DenseLayer] = []
            for (index, (fanIn, fanOut)) in zip(widths, widths.dropFirst()).enumerated() {
                let gain = index == widths.count - 2 ? outputGain : hiddenGain
                let std = gain / Float(fanIn).squareRoot()
                let weights = (0..<(fanIn * fanOut)).map { _ in generator.nextGaussian() * std }
                layers.append(DenseLayer(inputCount: fanIn, outputCount: fanOut, weights: weights,
                                         biases: .init(repeating: 0, count: fanOut)))
            }
            return MLPWeights(layers: layers, hiddenActivation: c.hiddenActivation, outputActivation: .identity)
        }
        let actor = network([c.observationCount] + c.actorHidden + [c.actionCount], outputGain: 0.01)
        let critic = network([c.observationCount] + c.criticHidden + [1], outputGain: 1)
        return ActorCriticParameters(actor: actor, logStd: .init(repeating: c.initialLogStd, count: c.actionCount), critic: critic)
    }
}

/// Adam's state: first and second moments for every parameter tensor, plus the bias-correction powers
/// `β₁ᵗ`, `β₂ᵗ`. Tensors are named and stored in the graph's creation order.
public struct OptimizerState: Codable, Sendable, Equatable {
    public var names: [String]
    public var tensors: [[Float]]

    public init(names: [String], tensors: [[Float]]) {
        precondition(names.count == tensors.count, "names and tensors differ in count")
        self.names = names
        self.tensors = tensors
    }
}
