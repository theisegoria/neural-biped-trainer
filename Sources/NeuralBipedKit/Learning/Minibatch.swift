import Foundation
import Metal

/// One PPO minibatch in shared CPU/GPU memory: the trainer writes rows in place and the graph reads the same
/// buffers, so nothing is copied between them. Row `r` of a vector field is at `r * width`.
///
/// Make one with `ActorCriticGraph.makeMinibatch(capacity:)`. Not thread-safe; do not write while an update runs.
public final class Minibatch {
    public let capacity: Int
    public let observationCount: Int
    public let actionCount: Int
    /// Rows in use, at most `capacity`.
    public var rows: Int {
        didSet { precondition(rows > 0 && rows <= capacity, "minibatch rows must be in 1...capacity") }
    }
    /// How many of the first rows hold actions the collecting policy drew at those observations; `nil` means all
    /// of them. The rows after them (mirrored copies) count in the losses but not in the KL and clip fraction,
    /// whose sample estimates are only valid on the policy's own samples.
    public var onPolicyRows: Int? {
        didSet { precondition(onPolicyRows.map { $0 > 0 && $0 <= capacity } ?? true, "on-policy rows must be in 1...capacity") }
    }

    let observationBuffer: MTLBuffer
    let preTanhBuffer: MTLBuffer
    let oldLogProbabilityBuffer: MTLBuffer
    let advantageBuffer: MTLBuffer
    let returnBuffer: MTLBuffer
    let oldValueBuffer: MTLBuffer
    /// 1 for an on-policy row, 0 otherwise; written by the graph from `onPolicyRows` before each run.
    let onPolicyMaskBuffer: MTLBuffer

    init(device: MTLDevice, capacity: Int, observationCount: Int, actionCount: Int) throws {
        precondition(capacity > 0, "a minibatch needs at least one row")
        func buffer(_ count: Int) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: count * MemoryLayout<Float>.stride, options: .storageModeShared) else {
                throw BipedError("Could not allocate \(count * 4) bytes of GPU memory for a minibatch.",
                                 recovery: "Use a smaller minibatch or close other GPU-heavy apps.")
            }
            return b
        }
        self.capacity = capacity
        self.observationCount = observationCount
        self.actionCount = actionCount
        rows = capacity
        observationBuffer = try buffer(capacity * observationCount)
        preTanhBuffer = try buffer(capacity * actionCount)
        oldLogProbabilityBuffer = try buffer(capacity)
        advantageBuffer = try buffer(capacity)
        returnBuffer = try buffer(capacity)
        oldValueBuffer = try buffer(capacity)
        onPolicyMaskBuffer = try buffer(capacity)
    }

    private static func view(_ buffer: MTLBuffer, _ count: Int) -> UnsafeMutableBufferPointer<Float> {
        UnsafeMutableBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: count)
    }

    /// Normalised observations, `capacity × observationCount`.
    public var observations: UnsafeMutableBufferPointer<Float> { Self.view(observationBuffer, capacity * observationCount) }
    /// Pre-tanh action samples, `capacity × actionCount`.
    public var preTanhActions: UnsafeMutableBufferPointer<Float> { Self.view(preTanhBuffer, capacity * actionCount) }
    /// Log-probabilities under the collecting policy.
    public var oldLogProbabilities: UnsafeMutableBufferPointer<Float> { Self.view(oldLogProbabilityBuffer, capacity) }
    /// Advantages (raw; the graph normalises them per minibatch).
    public var advantages: UnsafeMutableBufferPointer<Float> { Self.view(advantageBuffer, capacity) }
    /// Value targets, normalised with the return normaliser.
    public var returns: UnsafeMutableBufferPointer<Float> { Self.view(returnBuffer, capacity) }
    /// The collecting critic's predictions, normalised like `returns` (used only by value clipping).
    public var oldValues: UnsafeMutableBufferPointer<Float> { Self.view(oldValueBuffer, capacity) }
}
