import Foundation

// Networks, normalisers and policies stored under a name prefix, so a checkpoint can hold several (actor, critic,
// their normalisers) side by side:
//
//   <p>.layers                     attribute, layer count
//   <p>.hiddenActivation           attribute, `Activation` raw value
//   <p>.outputActivation           attribute
//   <p>.layer<i>.weight            float32 [out, in], row-major as in `DenseLayer`
//   <p>.layer<i>.bias              float32 [out]
//
//   <p>.mean, <p>.variance         float32 [n]
//   <p>.count                      float64 [1]
//   <p>.clip                       float32 [1]
//
//   policy: <p>.actor.*, <p>.observationNormalizer.*, <p>.logStd float32 [actions]

extension TensorArchive {
    public mutating func store(_ mlp: MLPWeights, prefix p: String) throws {
        attributes["\(p).layers"] = String(mlp.layers.count)
        attributes["\(p).hiddenActivation"] = mlp.hiddenActivation.rawValue
        attributes["\(p).outputActivation"] = mlp.outputActivation.rawValue
        for (i, layer) in mlp.layers.enumerated() {
            try set("\(p).layer\(i).weight", floats: layer.weights, shape: [layer.outputCount, layer.inputCount])
            try set("\(p).layer\(i).bias", floats: layer.biases, shape: [layer.outputCount])
        }
    }

    public func loadMLP(prefix p: String) throws -> MLPWeights {
        guard let count = Int(try attribute("\(p).layers")), count > 0, count <= 4096 else {
            throw BipedError("Network \"\(p)\" has an invalid layer count.")
        }
        func activation(_ key: String) throws -> Activation {
            let raw = try attribute("\(p).\(key)")
            guard let a = Activation(rawValue: raw) else { throw BipedError("Network \"\(p)\" has unknown activation \"\(raw)\".") }
            return a
        }
        var layers: [DenseLayer] = []
        for i in 0..<count {
            let w = try tensor("\(p).layer\(i).weight")
            guard w.shape.count == 2, w.shape[0] > 0, w.shape[1] > 0 else {
                throw TensorArchive.Errors.shapeMismatch("\(p).layer\(i).weight", expected: [-1, -1], found: w.shape)
            }
            let (outputs, inputs) = (w.shape[0], w.shape[1])
            if let previous = layers.last, previous.outputCount != inputs {
                throw TensorArchive.Errors.shapeMismatch("\(p).layer\(i).weight", expected: [outputs, previous.outputCount], found: w.shape)
            }
            let weights = try floats("\(p).layer\(i).weight", shape: [outputs, inputs])
            let biases = try floats("\(p).layer\(i).bias", shape: [outputs])
            layers.append(DenseLayer(inputCount: inputs, outputCount: outputs, weights: weights, biases: biases))
        }
        return MLPWeights(layers: layers, hiddenActivation: try activation("hiddenActivation"),
                          outputActivation: try activation("outputActivation"))
    }

    public mutating func store(_ normalizer: NormalizerState, prefix p: String) throws {
        try set("\(p).mean", floats: normalizer.mean)
        try set("\(p).variance", floats: normalizer.variance)
        try set("\(p).count", doubles: [normalizer.count])
        try set("\(p).clip", floats: [normalizer.clip])
    }

    public func loadNormalizer(prefix p: String) throws -> NormalizerState {
        let mean = try tensor("\(p).mean")
        guard mean.shape.count == 1 else { throw TensorArchive.Errors.shapeMismatch("\(p).mean", expected: [-1], found: mean.shape) }
        let n = mean.shape[0]
        let count = try doubles("\(p).count", shape: [1])[0]
        let clip = try floats("\(p).clip", shape: [1])[0]
        return NormalizerState(mean: try floats("\(p).mean", shape: [n]), variance: try floats("\(p).variance", shape: [n]),
                               count: count, clip: clip)
    }

    public mutating func store(_ policy: PolicySnapshot, prefix p: String) throws {
        try store(policy.actor, prefix: "\(p).actor")
        try store(policy.observationNormalizer, prefix: "\(p).observationNormalizer")
        try set("\(p).logStd", floats: policy.logStd)
    }

    public func loadPolicy(prefix p: String) throws -> PolicySnapshot {
        let actor = try loadMLP(prefix: "\(p).actor")
        let normalizer = try loadNormalizer(prefix: "\(p).observationNormalizer")
        guard normalizer.mean.count == actor.inputCount else {
            throw TensorArchive.Errors.shapeMismatch("\(p).observationNormalizer.mean", expected: [actor.inputCount], found: [normalizer.mean.count])
        }
        let logStd = try floats("\(p).logStd", shape: [actor.outputCount])
        return PolicySnapshot(actor: actor, observationNormalizer: normalizer, logStd: logStd)
    }
}
