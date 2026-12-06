import Foundation
import Testing
@testable import NeuralBipedKit

/// Every Formats suite is nested here, so `swift test --filter Formats` selects them all.
@Suite enum FormatsTests {}

/// Shared helpers for the Formats tests: seeded policies, a private scalar reference forward pass, temporary folders.
enum FormatsTestSupport {
    /// A policy with seeded random weights and a non-trivial normaliser.
    static func policy(observations: Int, hidden: [Int], actions: Int, activation: Activation, seed: UInt64,
                       clip: Float = 5) -> PolicySnapshot {
        var g = SeededGenerator(seed: seed)
        let sizes = [observations] + hidden + [actions]
        var layers: [DenseLayer] = []
        for (n, m) in zip(sizes, sizes.dropFirst()) {
            let scale = 1 / Float(n).squareRoot()
            layers.append(DenseLayer(inputCount: n, outputCount: m,
                                     weights: (0..<(n * m)).map { _ in g.nextGaussian() * scale },
                                     biases: (0..<m).map { _ in g.nextGaussian() * 0.1 }))
        }
        let mean = (0..<observations).map { _ in g.nextGaussian() }
        let variance = (0..<observations).map { _ in Float.random(in: 0.05...4, using: &g) }
        return PolicySnapshot(actor: MLPWeights(layers: layers, hiddenActivation: activation, outputActivation: .identity),
                              observationNormalizer: NormalizerState(mean: mean, variance: variance, count: 1000, clip: clip),
                              logStd: (0..<actions).map { _ in -0.5 + 0.01 * g.nextGaussian() })
    }

    /// Seeded observations, row-major. `spread` scales them; a large spread drives the normaliser into its clip.
    static func observations(rows: Int, count: Int, seed: UInt64, spread: Float = 2) -> [Float] {
        var g = SeededGenerator(seed: seed)
        return (0..<(rows * count)).map { _ in g.nextGaussian() * spread }
    }

    /// The exported graph's semantics, written independently of the kit: tanh(actor(clip((x - mean) / sqrt(var + eps)))).
    static func referenceAction(_ p: PolicySnapshot, _ x: [Float]) -> [Float] {
        let n = p.observationNormalizer
        var h = x.indices.map { i -> Double in
            let z = (Double(x[i]) - Double(n.mean[i])) / (Double(n.variance[i]) + 1e-8).squareRoot()
            return Swift.min(Swift.max(z, -Double(n.clip)), Double(n.clip))
        }
        for (l, layer) in p.actor.layers.enumerated() {
            let act = l == p.actor.layers.count - 1 ? p.actor.outputActivation : p.actor.hiddenActivation
            var out = [Double](repeating: 0, count: layer.outputCount)
            for o in 0..<layer.outputCount {
                var s = Double(layer.biases[o])
                for i in 0..<layer.inputCount { s += Double(layer.weights[o * layer.inputCount + i]) * h[i] }
                switch act {
                case .identity: out[o] = s
                case .tanh: out[o] = Foundation.tanh(s)
                case .relu: out[o] = Swift.max(0, s)
                case .elu: out[o] = s > 0 ? s : Foundation.exp(s) - 1
                }
            }
            h = out
        }
        return h.map { Float(Foundation.tanh($0)) }
    }

    static func temporaryDirectory(_ label: String = #function) throws -> URL {
        let safe = label.filter { $0.isLetter || $0.isNumber }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("nbs-formats-\(safe)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    static func maxAbsDifference(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).reduce(0) { Swift.max($0, abs($1.0 - $1.1)) }
    }
}
