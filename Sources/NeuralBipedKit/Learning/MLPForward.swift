import Accelerate

/// Batched forward pass of an `MLPWeights` on the CPU: per layer one `vDSP_mmul` (`x · Wᵀ`, with `Wᵀ` kept as a
/// transposed copy) and a bias add. The classic `cblas_sgemm` is deprecated without the new-LAPACK compile flag,
/// and the package does not set it.
///
/// Every layer's output buffer is allocated once for `capacity` rows; `run` allocates nothing.
/// Not thread-safe: one caller at a time (the owner holds it).
final class MLPForward {
    let capacity: Int
    private(set) var weights: MLPWeights
    private let outputs: [UnsafeMutablePointer<Float>]
    /// Scratch for the negative branch of elu, sized for the widest layer.
    private let scratch: UnsafeMutablePointer<Float>
    /// Per layer, the weights as `[in, out]` row-major.
    private var transposedWeights: [[Float]]

    init(weights: MLPWeights, capacity: Int) {
        precondition(capacity > 0, "an inference batch needs at least one row")
        self.weights = weights
        self.capacity = capacity
        outputs = weights.layers.map { UnsafeMutablePointer<Float>.allocate(capacity: capacity * $0.outputCount) }
        transposedWeights = weights.layers.map(Self.transpose)
        scratch = .allocate(capacity: capacity * (weights.layers.map(\.outputCount).max() ?? 1))
    }

    private static func transpose(_ layer: DenseLayer) -> [Float] {
        var out = [Float](repeating: 0, count: layer.weights.count)
        for o in 0..<layer.outputCount {
            for i in 0..<layer.inputCount { out[i * layer.outputCount + o] = layer.weights[o * layer.inputCount + i] }
        }
        return out
    }

    deinit {
        outputs.forEach { $0.deallocate() }
        scratch.deallocate()
    }

    var inputCount: Int { weights.inputCount }
    var outputCount: Int { weights.outputCount }

    /// Replaces the weights. The layer shapes and activations must match the ones this forward was built for.
    func load(_ newWeights: MLPWeights) {
        precondition(newWeights.layers.count == weights.layers.count
                     && zip(newWeights.layers, weights.layers).allSatisfy {
                         $0.inputCount == $1.inputCount && $0.outputCount == $1.outputCount
                     }, "new weights do not match the network shape")
        weights = newWeights
        transposedWeights = newWeights.layers.map(Self.transpose)
    }

    /// Runs `rows` row-major input rows. The returned pointer (rows × outputCount) stays valid until the next call.
    @discardableResult
    func run(_ input: UnsafePointer<Float>, rows: Int) -> UnsafePointer<Float> {
        precondition(rows >= 0 && rows <= capacity, "batch of \(rows) exceeds capacity \(capacity)")
        var x = input
        let last = weights.layers.count - 1
        for index in weights.layers.indices {
            let layer = weights.layers[index]
            let y = outputs[index]
            let n = layer.outputCount, k = layer.inputCount
            if rows > 0 {
                transposedWeights[index].withUnsafeBufferPointer { w in
                    // y[rows×n] = x[rows×k] · Wᵀ[k×n]
                    vDSP_mmul(x, 1, w.baseAddress ?? x, 1, y, 1, vDSP_Length(rows), vDSP_Length(n), vDSP_Length(k))
                }
                layer.biases.withUnsafeBufferPointer { bias in
                    guard let b = bias.baseAddress else { return }
                    for r in 0..<rows { vDSP_vadd(y + r * n, 1, b, 1, y + r * n, 1, vDSP_Length(n)) }
                }
                Self.apply(index == last ? weights.outputActivation : weights.hiddenActivation, y, count: rows * n, scratch: scratch)
            }
            x = UnsafePointer(y)
        }
        return x
    }

    /// Applies an activation in place. `scratch` holds at least `count` values (used by elu).
    static func apply(_ activation: Activation, _ values: UnsafeMutablePointer<Float>, count: Int,
                      scratch: UnsafeMutablePointer<Float>) {
        switch activation {
        case .identity:
            return
        case .tanh:
            var n = Int32(count)
            vvtanhf(values, values, &n)
        case .relu:
            var zero: Float = 0
            vDSP_vthr(values, 1, &zero, values, 1, vDSP_Length(count))
        case .elu:
            // elu(x) = max(x, 0) + expm1(min(x, 0)), vectorised.
            var zero: Float = 0, low = -Float.greatestFiniteMagnitude
            var n = Int32(count)
            vDSP_vclip(values, 1, &low, &zero, scratch, 1, vDSP_Length(count))
            vvexpm1f(scratch, scratch, &n)
            vDSP_vthr(values, 1, &zero, values, 1, vDSP_Length(count))
            vDSP_vadd(values, 1, scratch, 1, values, 1, vDSP_Length(count))
        }
    }
}
