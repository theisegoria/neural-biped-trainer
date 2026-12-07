import Foundation
import Metal
import MetalPerformanceShadersGraph

/// What one minibatch update measured, before the update was applied.
public struct MinibatchDiagnostics: Codable, Sendable, Equatable {
    /// Clipped surrogate loss, `−mean(max(min(ρÂ, clip(ρ)Â), c·min(Â, 0)))` with per-minibatch normalised
    /// advantages `Â` and the dual-clip bound `c` (`ActorCriticGraph.dualClipRatio`).
    public var policyLoss: Float
    /// Mean squared error of the critic against normalised returns (clipped form when configured).
    public var valueLoss: Float
    /// Gaussian entropy of the policy (state-independent).
    public var entropy: Float
    /// `mean((ρ − 1) − log ρ)`, the low-variance KL(old‖new) estimator, over the on-policy rows
    /// (`Minibatch.onPolicyRows`). A mirrored row's action was not drawn from the policy at the mirrored
    /// observation, so on those rows the estimator is biased upward by the policy's asymmetry; they are left out.
    public var approximateKL: Float
    /// Fraction of on-policy samples with `|ρ − 1| > clipRange`.
    public var clipFraction: Float
    /// Global gradient norm before clipping.
    public var gradientNorm: Float
    public var totalLoss: Float
    /// The loss or gradient was non-finite; the update was skipped (parameters and Adam state unchanged).
    public var nonFinite: Bool
}

/// Actor and critic MLPs on the GPU (MPSGraph) with the PPO loss and Adam.
///
/// Separate actor and critic networks, a state-independent `logStd` variable, PPO's clipped surrogate (dual-clipped),
/// a value loss on normalised returns (optionally clipped), a Gaussian entropy bonus, global-norm gradient clipping
/// and per-minibatch advantage normalisation. One `update` call is one minibatch step. If the loss or the gradient
/// norm is non-finite, the step is skipped inside the graph: every parameter and Adam moment keeps its value.
///
/// **Single-thread rule:** an instance is not `Sendable`; create and use it on one thread (its owner, normally a
/// `PPOTrainer`). Each call blocks until the GPU finishes.
public final class ActorCriticGraph {
    public let configuration: ActorCriticConfiguration

    /// Dual-clip bound `c` (Ye et al., 2020): a sample with a negative advantage stops pulling once its ratio passes
    /// `c`. Mirrored samples need it: they are scored by the policy at the mirrored observation, which they were not
    /// drawn from, and their ratios reached 10¹⁰ in a 90-second humanoid run, each such row taking over its
    /// minibatch's (norm-clipped) step.
    public static let dualClipRatio: Float = 3

    private struct Variable {
        let name: String
        let tensor: MPSGraphTensor
        let shape: [Int]
        var count: Int { shape.reduce(1, *) }
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let graph: MPSGraph
    private let parameterVariables: [Variable]
    private let optimizerVariables: [Variable]
    private let loaders: [String: (placeholder: MPSGraphTensor, assign: MPSGraphOperation)]

    private let observations, preTanh, oldLogProbabilities, advantages, returns, oldValues, onPolicyMask: MPSGraphTensor
    /// Per-call scalars, shape `[1]`. `inverseRowCount` is `1 / rows`: MPSGraph's `mean` has no gradient.
    /// `inverseOnPolicyCount` is `1 / onPolicyRows`.
    private let learningRate, clipRange, inverseRowCount, inverseOnPolicyCount: MPSGraphTensor
    private let actorMean, value: MPSGraphTensor
    /// `[policyLoss, valueLoss, entropy, approximateKL, clipFraction, gradientNorm, finite, totalLoss]`.
    private let diagnostics: MPSGraphTensor
    /// Raw (unclipped) gradient per parameter variable, in `parameterVariables` order.
    private let gradients: [MPSGraphTensor]
    private let updates: [MPSGraphOperation]
    private let learningRateBuffer: MTLBuffer
    private let clipRangeBuffer: MTLBuffer
    private let inverseRowCountBuffer: MTLBuffer
    private let inverseOnPolicyCountBuffer: MTLBuffer

    public init(configuration c: ActorCriticConfiguration, parameters: ActorCriticParameters) throws {
        try Self.validate(parameters, against: c)
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let lrBuffer = device.makeBuffer(length: 4, options: .storageModeShared),
              let clipBuffer = device.makeBuffer(length: 4, options: .storageModeShared),
              let rowBuffer = device.makeBuffer(length: 4, options: .storageModeShared),
              let onPolicyBuffer = device.makeBuffer(length: 4, options: .storageModeShared) else {
            throw BipedError("No Metal device is available for training.", recovery: "Training needs an Apple silicon GPU.")
        }
        configuration = c
        self.device = device
        self.queue = queue
        learningRateBuffer = lrBuffer
        clipRangeBuffer = clipBuffer
        inverseRowCountBuffer = rowBuffer
        inverseOnPolicyCountBuffer = onPolicyBuffer
        let graph = MPSGraph()
        self.graph = graph

        var parameterList: [Variable] = []
        var optimizerList: [Variable] = []
        func variable(_ name: String, _ values: [Float], _ shape: [Int]) -> Variable {
            let data = values.withUnsafeBytes { Data($0) }
            return Variable(name: name, tensor: graph.variable(with: data, shape: shape.ns, dataType: .float32, name: name), shape: shape)
        }
        func scalar(_ v: Float) -> MPSGraphTensor { graph.constant(Double(v), dataType: .float32) }
        func add(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { graph.addition(a, b, name: nil) }
        func sub(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { graph.subtraction(a, b, name: nil) }
        func mul(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { graph.multiplication(a, b, name: nil) }
        func div(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { graph.division(a, b, name: nil) }
        func exp(_ a: MPSGraphTensor) -> MPSGraphTensor { graph.exponent(with: a, name: nil) }
        func log(_ a: MPSGraphTensor) -> MPSGraphTensor { graph.logarithm(with: a, name: nil) }
        func square(_ a: MPSGraphTensor) -> MPSGraphTensor { graph.square(with: a, name: nil) }
        func sumRows(_ a: MPSGraphTensor) -> MPSGraphTensor { graph.reductionSum(with: a, axes: [1], name: nil) }
        // Differentiable min, max and clamp, written as (a + b)/2 ∓ |a − b|/2. Measured against finite differences
        // (see the gradient-check test): MPSGraph's `clamp` passes no gradient to its input even inside the range,
        // and `minimum` passes none where its inputs tie (every unclipped PPO sample). This form passes the correct
        // gradient in both cases.
        func tieMinimum(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor {
            sub(mul(add(a, b), scalar(0.5)), mul(graph.absolute(with: sub(a, b), name: nil), scalar(0.5)))
        }
        func tieMaximum(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor {
            add(mul(add(a, b), scalar(0.5)), mul(graph.absolute(with: sub(a, b), name: nil), scalar(0.5)))
        }
        func clamp(_ x: MPSGraphTensor, _ low: MPSGraphTensor, _ high: MPSGraphTensor) -> MPSGraphTensor {
            tieMinimum(tieMaximum(x, low), high)
        }
        let inverseRows = graph.placeholder(shape: [1], dataType: .float32, name: "inverseRowCount")
        inverseRowCount = inverseRows
        /// Mean over a `[rows, 1]` tensor, as shape `[1]`.
        func meanAll(_ a: MPSGraphTensor) -> MPSGraphTensor {
            mul(graph.reshape(graph.reductionSum(with: a, axes: [0, 1], name: nil), shape: [1], name: nil), inverseRows)
        }
        let mask = graph.placeholder(shape: [-1, 1].ns, dataType: .float32, name: "onPolicyMask")
        onPolicyMask = mask
        let inverseOnPolicy = graph.placeholder(shape: [1], dataType: .float32, name: "inverseOnPolicyCount")
        inverseOnPolicyCount = inverseOnPolicy
        /// Mean over the on-policy rows of a `[rows, 1]` tensor, as shape `[1]`.
        func meanOnPolicy(_ a: MPSGraphTensor) -> MPSGraphTensor {
            mul(graph.reshape(graph.reductionSum(with: mul(a, mask), axes: [0, 1], name: nil), shape: [1], name: nil), inverseOnPolicy)
        }

        func mlp(_ weights: MLPWeights, prefix: String, _ input: MPSGraphTensor) -> MPSGraphTensor {
            var x = input
            for (index, layer) in weights.layers.enumerated() {
                let w = variable("\(prefix).\(index).weight", Self.transposed(layer), [layer.inputCount, layer.outputCount])
                let b = variable("\(prefix).\(index).bias", layer.biases, [layer.outputCount])
                parameterList += [w, b]
                x = add(graph.matrixMultiplication(primary: x, secondary: w.tensor, name: nil), b.tensor)
                if index < weights.layers.count - 1 {
                    switch weights.hiddenActivation {
                    case .tanh:
                        x = graph.tanh(with: x, name: nil)
                    default:
                        // elu(x) = max(x, 0) + exp(min(x, 0)) − 1, written without `select`, which has no gradient.
                        x = add(tieMaximum(x, scalar(0)), sub(exp(tieMinimum(x, scalar(0))), scalar(1)))
                    }
                }
            }
            return x
        }

        let O = c.observationCount, A = c.actionCount
        observations = graph.placeholder(shape: [-1, O].ns, dataType: .float32, name: "observations")
        preTanh = graph.placeholder(shape: [-1, A].ns, dataType: .float32, name: "preTanh")
        oldLogProbabilities = graph.placeholder(shape: [-1, 1].ns, dataType: .float32, name: "oldLogProbabilities")
        advantages = graph.placeholder(shape: [-1, 1].ns, dataType: .float32, name: "advantages")
        returns = graph.placeholder(shape: [-1, 1].ns, dataType: .float32, name: "returns")
        oldValues = graph.placeholder(shape: [-1, 1].ns, dataType: .float32, name: "oldValues")
        learningRate = graph.placeholder(shape: [1], dataType: .float32, name: "learningRate")
        clipRange = graph.placeholder(shape: [1], dataType: .float32, name: "clipRange")

        // Actor and the tanh-Gaussian log-probability of the stored pre-tanh samples.
        let mean = mlp(parameters.actor, prefix: "actor", observations)
        actorMean = mean
        let logStdVariable = variable("logStd", parameters.logStd, [A])
        parameterList.append(logStdVariable)
        let logStd = logStdVariable.tensor
        let z = div(sub(preTanh, mean), exp(logStd))
        let gaussian = sub(sub(mul(scalar(-0.5), square(z)), logStd), scalar(TanhGaussian.logSquareRootTwoPi))
        let negTwoU = mul(scalar(-2), preTanh)
        let softplus = add(graph.maximum(negTwoU, scalar(0), name: nil),
                           log(add(scalar(1), exp(graph.negative(with: graph.absolute(with: negTwoU, name: nil), name: nil)))))
        let logTanhDerivative = mul(scalar(2), sub(sub(scalar(0.693_147_2), preTanh), softplus))
        let newLogProbabilities = sumRows(sub(gaussian, logTanhDerivative))
        // Capped at e²⁰: beyond `1 + clip` (positive advantage) or the dual-clip bound (negative) a sample passes no
        // gradient anyway, and `exp` overflows past 88, which would make the whole minibatch non-finite.
        // (MPSGraph's `minimum` is exact and passes the gradient wherever its inputs differ, as they do below the cap.)
        let logRatio = graph.minimum(sub(newLogProbabilities, oldLogProbabilities), scalar(20), name: nil)
        let ratio = exp(logRatio)

        // Clipped surrogate with per-minibatch normalised advantages.
        let advantageMean = graph.mean(of: advantages, axes: [0], name: nil)
        let advantageVariance = graph.variance(of: advantages, axes: [0], name: nil)
        let normalizedAdvantages = div(sub(advantages, advantageMean),
                                       add(graph.squareRoot(with: advantageVariance, name: nil), scalar(1e-8)))
        let clipped = clamp(ratio, sub(scalar(1), clipRange), add(scalar(1), clipRange))
        let surrogate = tieMinimum(mul(ratio, normalizedAdvantages), mul(clipped, normalizedAdvantages))
        // Dual clip: with a negative advantage the clipped surrogate is `ρÂ` for any `ρ > 1 + clip`, so its gradient
        // grows without bound with the ratio. The objective is held at `c·Â` beyond `ρ = c`; with a positive
        // advantage the floor is 0, which the surrogate never goes below.
        let dualFloor = mul(scalar(Self.dualClipRatio), tieMinimum(normalizedAdvantages, scalar(0)))
        let policyLoss = graph.negative(with: meanAll(tieMaximum(surrogate, dualFloor)), name: nil)

        // Critic on normalised returns.
        let predicted = mlp(parameters.critic, prefix: "critic", observations)
        value = predicted
        let valueLoss: MPSGraphTensor
        if let range = c.valueClipRange {
            let clippedValue = add(oldValues, clamp(sub(predicted, oldValues), scalar(-range), scalar(range)))
            valueLoss = meanAll(tieMaximum(square(sub(predicted, returns)), square(sub(clippedValue, returns))))
        } else {
            valueLoss = meanAll(square(sub(predicted, returns)))
        }

        let entropy = add(graph.reshape(graph.reductionSum(with: logStd, axes: [0], name: nil), shape: [1], name: nil),
                          scalar(Float(A) * (0.5 + TanhGaussian.logSquareRootTwoPi)))
        let totalLoss = sub(add(policyLoss, mul(scalar(c.valueLossCoefficient), valueLoss)),
                            mul(scalar(c.entropyCoefficient), entropy))
        let approximateKL = meanOnPolicy(sub(sub(ratio, scalar(1)), logRatio))
        let clipFraction = meanOnPolicy(graph.cast(graph.greaterThan(graph.absolute(with: sub(ratio, scalar(1)), name: nil),
                                                                     clipRange, name: nil), to: .float32, name: "clipped"))

        // Gradients, global norm, clip, finiteness guard, Adam.
        let gradientMap = graph.gradients(of: totalLoss, with: parameterList.map(\.tensor), name: nil)
        var rawGradients: [MPSGraphTensor] = []
        for p in parameterList {
            // Every parameter reaches the loss; a missing gradient would be a construction error.
            rawGradients.append(gradientMap[p.tensor] ?? graph.constant(0, shape: p.shape.ns, dataType: .float32))
        }
        gradients = rawGradients
        var sumOfSquares = scalar(0)
        for (p, g) in zip(parameterList, rawGradients) {
            let s = graph.reductionSum(with: square(g), axes: Array(0..<p.shape.count).ns, name: nil)
            sumOfSquares = add(sumOfSquares, graph.reshape(s, shape: [1], name: nil))
        }
        let gradientNorm = graph.squareRoot(with: sumOfSquares, name: nil)
        let clipScale = graph.minimum(scalar(1), div(scalar(c.maxGradientNorm), add(gradientNorm, scalar(1e-6))), name: nil)
        let finite = graph.logicalAND(graph.isFinite(with: totalLoss, name: nil), graph.isFinite(with: gradientNorm, name: nil), name: nil)

        let beta1Power = variable("adam.beta1Power", [c.adamBeta1], [1])
        let beta2Power = variable("adam.beta2Power", [c.adamBeta2], [1])
        var operations: [MPSGraphOperation] = []
        func guarded(_ target: MPSGraphTensor, _ newValue: MPSGraphTensor) {
            operations.append(graph.assign(target, tensor: graph.select(predicate: finite, trueTensor: newValue,
                                                                       falseTensor: target, name: nil), name: nil))
        }
        for (p, g) in zip(parameterList, rawGradients) {
            let zeros = [Float](repeating: 0, count: p.count)
            let m = variable("\(p.name).adam.m", zeros, p.shape), v = variable("\(p.name).adam.v", zeros, p.shape)
            optimizerList += [m, v]
            let out = graph.adam(learningRate: learningRate, beta1: scalar(c.adamBeta1), beta2: scalar(c.adamBeta2),
                                 epsilon: scalar(c.adamEpsilon), beta1Power: beta1Power.tensor, beta2Power: beta2Power.tensor,
                                 values: p.tensor, momentum: m.tensor, velocity: v.tensor, maximumVelocity: nil,
                                 gradient: mul(g, clipScale), name: nil)
            guarded(p.tensor, out[0])
            guarded(m.tensor, out[1])
            guarded(v.tensor, out[2])
        }
        guarded(beta1Power.tensor, mul(beta1Power.tensor, scalar(c.adamBeta1)))
        guarded(beta2Power.tensor, mul(beta2Power.tensor, scalar(c.adamBeta2)))
        optimizerList += [beta1Power, beta2Power]
        updates = operations

        diagnostics = graph.concatTensors([policyLoss, valueLoss, entropy, approximateKL, clipFraction, gradientNorm,
                                           graph.cast(finite, to: .float32, name: "finite"), totalLoss],
                                          dimension: 0, name: "diagnostics")

        var loaderMap: [String: (placeholder: MPSGraphTensor, assign: MPSGraphOperation)] = [:]
        for v in parameterList + optimizerList {
            let input = graph.placeholder(shape: v.shape.ns, dataType: .float32, name: "load.\(v.name)")
            loaderMap[v.name] = (input, graph.assign(v.tensor, tensor: input, name: nil))
        }
        loaders = loaderMap
        parameterVariables = parameterList
        optimizerVariables = optimizerList
    }

    // MARK: Minibatch update

    /// A minibatch whose buffers this graph reads directly.
    public func makeMinibatch(capacity: Int) throws -> Minibatch {
        try Minibatch(device: device, capacity: capacity, observationCount: configuration.observationCount,
                      actionCount: configuration.actionCount)
    }

    private func feeds(_ batch: Minibatch, learningRate lr: Float, clipRange clip: Float) -> [MPSGraphTensor: MPSGraphTensorData] {
        precondition(batch.observationCount == configuration.observationCount && batch.actionCount == configuration.actionCount,
                     "minibatch shape does not match the graph")
        let r = batch.rows
        func data(_ buffer: MTLBuffer, _ width: Int) -> MPSGraphTensorData {
            MPSGraphTensorData(buffer, shape: [r, width].ns, dataType: .float32)
        }
        func scalar(_ buffer: MTLBuffer, _ value: Float) -> MPSGraphTensorData {
            buffer.contents().storeBytes(of: value, as: Float.self)
            return MPSGraphTensorData(buffer, shape: [1], dataType: .float32)
        }
        let onPolicyRows = min(batch.onPolicyRows ?? r, r)
        let mask = batch.onPolicyMaskBuffer.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<r { mask[i] = i < onPolicyRows ? 1 : 0 }
        return [observations: data(batch.observationBuffer, configuration.observationCount),
                preTanh: data(batch.preTanhBuffer, configuration.actionCount),
                oldLogProbabilities: data(batch.oldLogProbabilityBuffer, 1),
                advantages: data(batch.advantageBuffer, 1),
                returns: data(batch.returnBuffer, 1),
                oldValues: data(batch.oldValueBuffer, 1),
                onPolicyMask: data(batch.onPolicyMaskBuffer, 1),
                learningRate: scalar(learningRateBuffer, lr),
                clipRange: scalar(clipRangeBuffer, clip),
                inverseRowCount: scalar(inverseRowCountBuffer, 1 / Float(r)),
                inverseOnPolicyCount: scalar(inverseOnPolicyCountBuffer, 1 / Float(onPolicyRows))]
    }

    /// One PPO step on `batch`: measures the diagnostics at the current parameters, then applies one clipped-gradient
    /// Adam step with `learningRate` (skipped if anything is non-finite).
    public func update(_ batch: Minibatch, learningRate lr: Float, clipRange clip: Float) -> MinibatchDiagnostics {
        let all = feeds(batch, learningRate: lr, clipRange: clip)
        let out = graph.run(with: queue, feeds: all, targetTensors: [diagnostics], targetOperations: updates)
        return Self.decode(out[diagnostics].map(read) ?? [])
    }

    /// The diagnostics and raw gradients (by variable name) at the current parameters, without updating.
    func evaluate(_ batch: Minibatch, clipRange clip: Float) -> (MinibatchDiagnostics, [String: [Float]]) {
        let all = feeds(batch, learningRate: 0, clipRange: clip)
        let out = graph.run(with: queue, feeds: all, targetTensors: [diagnostics] + gradients, targetOperations: nil)
        var named: [String: [Float]] = [:]
        for (v, g) in zip(parameterVariables, gradients) { named[v.name] = out[g].map(read) ?? [] }
        return (Self.decode(out[diagnostics].map(read) ?? []), named)
    }

    private static func decode(_ v: [Float]) -> MinibatchDiagnostics {
        guard v.count == 8 else {
            return MinibatchDiagnostics(policyLoss: .nan, valueLoss: .nan, entropy: .nan, approximateKL: .nan,
                                        clipFraction: .nan, gradientNorm: .nan, totalLoss: .nan, nonFinite: true)
        }
        return MinibatchDiagnostics(policyLoss: v[0], valueLoss: v[1], entropy: v[2], approximateKL: v[3], clipFraction: v[4],
                                    gradientNorm: v[5], totalLoss: v[7], nonFinite: v[6] < 0.5)
    }

    // MARK: Forward passes

    /// The actor's mean for `rows` normalised observations (row-major).
    public func actorMeans(normalizedObservations: [Float], rows: Int) -> [Float] {
        forward(actorMean, normalizedObservations, rows: rows)
    }

    /// The critic's normalised value for `rows` normalised observations.
    public func values(normalizedObservations: [Float], rows: Int) -> [Float] {
        forward(value, normalizedObservations, rows: rows)
    }

    private func forward(_ target: MPSGraphTensor, _ input: [Float], rows: Int) -> [Float] {
        precondition(input.count == rows * configuration.observationCount, "observation batch has the wrong size")
        let data = MPSGraphTensorData(device: MPSGraphDevice(mtlDevice: device), data: input.withUnsafeBytes { Data($0) },
                                      shape: [rows, configuration.observationCount].ns, dataType: .float32)
        let out = graph.run(with: queue, feeds: [observations: data], targetTensors: [target], targetOperations: nil)
        return out[target].map(read) ?? []
    }

    // MARK: Parameters and optimiser state

    /// The current parameters. Weights are returned exactly (a float copy, transposed back to row-major `[out, in]`).
    public func parameters() -> ActorCriticParameters {
        let values = readVariables(parameterVariables)
        var index = 0
        func network(_ template: MLPWeights) -> MLPWeights {
            var layers: [DenseLayer] = []
            for layer in template.layers {
                let w = Self.transposedBack(values[index], inputCount: layer.inputCount, outputCount: layer.outputCount)
                layers.append(DenseLayer(inputCount: layer.inputCount, outputCount: layer.outputCount, weights: w, biases: values[index + 1]))
                index += 2
            }
            return MLPWeights(layers: layers, hiddenActivation: template.hiddenActivation, outputActivation: template.outputActivation)
        }
        let template = templateParameters
        let actor = network(template.actor)
        let logStd = values[index]
        index += 1
        let critic = network(template.critic)
        return ActorCriticParameters(actor: actor, logStd: logStd, critic: critic)
    }

    /// Writes parameters into the graph. Shapes must match the configuration. Adam state is left as it is.
    public func load(_ parameters: ActorCriticParameters) throws {
        try Self.validate(parameters, against: configuration)
        var values: [[Float]] = parameters.actor.layers.flatMap { [Self.transposed($0), $0.biases] }
        values.append(parameters.logStd)
        values += parameters.critic.layers.flatMap { [Self.transposed($0), $0.biases] }
        writeVariables(parameterVariables, values)
    }

    /// Adam's moments and bias-correction powers.
    public func optimizerState() -> OptimizerState {
        OptimizerState(names: optimizerVariables.map(\.name), tensors: readVariables(optimizerVariables))
    }

    /// Restores Adam's state saved by `optimizerState()` from a graph of the same configuration.
    public func load(_ state: OptimizerState) throws {
        guard state.names == optimizerVariables.map(\.name),
              zip(state.tensors, optimizerVariables).allSatisfy({ $0.count == $1.count }) else {
            throw BipedError("The optimiser state does not match this network.",
                             recovery: "Restore it into a trainer built with the same network configuration.")
        }
        writeVariables(optimizerVariables, state.tensors)
    }

    /// Fresh Adam state (zero moments, powers at their first-step values).
    public func resetOptimizer() {
        let c = configuration
        writeVariables(optimizerVariables, optimizerVariables.map { v in
            switch v.name {
            case "adam.beta1Power": [c.adamBeta1]
            case "adam.beta2Power": [c.adamBeta2]
            default: [Float](repeating: 0, count: v.count)
            }
        })
    }

    /// Parameter shapes and activations, for rebuilding `MLPWeights` from flat variables.
    private var templateParameters: ActorCriticParameters { Self.shapes(configuration) }

    private static func shapes(_ c: ActorCriticConfiguration) -> ActorCriticParameters {
        func network(_ widths: [Int]) -> MLPWeights {
            MLPWeights(layers: zip(widths, widths.dropFirst()).map {
                DenseLayer(inputCount: $0, outputCount: $1, weights: .init(repeating: 0, count: $0 * $1), biases: .init(repeating: 0, count: $1))
            }, hiddenActivation: c.hiddenActivation, outputActivation: .identity)
        }
        return ActorCriticParameters(actor: network([c.observationCount] + c.actorHidden + [c.actionCount]),
                                     logStd: .init(repeating: 0, count: c.actionCount),
                                     critic: network([c.observationCount] + c.criticHidden + [1]))
    }

    private func readVariables(_ variables: [Variable]) -> [[Float]] {
        let out = graph.run(with: queue, feeds: [:], targetTensors: variables.map(\.tensor), targetOperations: nil)
        return variables.map { v in out[v.tensor].map(read) ?? [] }
    }

    private func writeVariables(_ variables: [Variable], _ values: [[Float]]) {
        let graphDevice = MPSGraphDevice(mtlDevice: device)
        var feeds: [MPSGraphTensor: MPSGraphTensorData] = [:]
        var assigns: [MPSGraphOperation] = []
        for (v, data) in zip(variables, values) {
            precondition(data.count == v.count, "\(v.name) has the wrong size")
            guard let loader = loaders[v.name] else { continue }
            feeds[loader.placeholder] = MPSGraphTensorData(device: graphDevice, data: data.withUnsafeBytes { Data($0) },
                                                           shape: v.shape.ns, dataType: .float32)
            assigns.append(loader.assign)
        }
        _ = graph.run(with: queue, feeds: feeds, targetTensors: [], targetOperations: assigns)
    }

    private func read(_ data: MPSGraphTensorData) -> [Float] {
        var out = [Float](repeating: 0, count: data.shape.map(\.intValue).reduce(1, *))
        out.withUnsafeMutableBytes { bytes in
            if let base = bytes.baseAddress { data.mpsndarray().readBytes(base, strideBytes: nil) }
        }
        return out
    }

    // MARK: Layout helpers

    private static func validate(_ p: ActorCriticParameters, against c: ActorCriticConfiguration) throws {
        func matches(_ m: MLPWeights, _ widths: [Int]) -> Bool {
            m.layers.count == widths.count - 1 && m.hiddenActivation == c.hiddenActivation && m.outputActivation == .identity
                && zip(m.layers, zip(widths, widths.dropFirst())).allSatisfy { $0.inputCount == $1.0 && $0.outputCount == $1.1 }
        }
        guard matches(p.actor, [c.observationCount] + c.actorHidden + [c.actionCount]),
              matches(p.critic, [c.observationCount] + c.criticHidden + [1]), p.logStd.count == c.actionCount else {
            throw BipedError("The network parameters do not match the network configuration.",
                             recovery: "Use parameters made for this configuration (same sizes and activation).")
        }
    }

    /// `[out, in]` row-major to the graph's `[in, out]`.
    private static func transposed(_ layer: DenseLayer) -> [Float] {
        var out = [Float](repeating: 0, count: layer.weights.count)
        for o in 0..<layer.outputCount {
            for i in 0..<layer.inputCount { out[i * layer.outputCount + o] = layer.weights[o * layer.inputCount + i] }
        }
        return out
    }

    private static func transposedBack(_ values: [Float], inputCount: Int, outputCount: Int) -> [Float] {
        var out = [Float](repeating: 0, count: values.count)
        for i in 0..<inputCount {
            for o in 0..<outputCount { out[o * inputCount + i] = values[i * outputCount + o] }
        }
        return out
    }
}

extension Array where Element == Int {
    fileprivate var ns: [NSNumber] { map { NSNumber(value: $0) } }
}
