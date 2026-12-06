import Foundation

/// A plain scalar forward pass of a `PolicySnapshot`'s exported graph, `tanh(actor(normalize(x)))`, used to check
/// exported models against. It favours obviousness over speed: one observation at a time, Double accumulation.
enum PolicyReference {
    static func activate(_ x: Double, _ activation: Activation) -> Double {
        switch activation {
        case .identity: x
        case .tanh: Foundation.tanh(x)
        case .relu: max(0, x)
        case .elu: x > 0 ? x : Foundation.expm1(x)
        }
    }

    /// The deterministic action for one observation.
    static func action(_ policy: PolicySnapshot, observation: [Float]) -> [Float] {
        let norm = policy.observationNormalizer
        var x: [Double] = observation.indices.map { i in
            let scaled = (Double(observation[i]) - Double(norm.mean[i])) / (Double(norm.variance[i]) + Double(NormalizerState.epsilon)).squareRoot()
            return min(max(scaled, -Double(norm.clip)), Double(norm.clip))
        }
        let layers = policy.actor.layers
        for (l, layer) in layers.enumerated() {
            let activation = l == layers.count - 1 ? policy.actor.outputActivation : policy.actor.hiddenActivation
            x = (0..<layer.outputCount).map { o in
                var sum = Double(layer.biases[o])
                for i in 0..<layer.inputCount { sum += Double(layer.weights[o * layer.inputCount + i]) * x[i] }
                return activate(sum, activation)
            }
        }
        return x.map { Float(Foundation.tanh($0)) }
    }
}
