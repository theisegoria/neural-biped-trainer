import Foundation

/// Streaming mean and variance of a vector, with Double accumulators (Chan et al.'s parallel form of Welford's
/// algorithm, so a batch, a single sample and another normaliser all merge the same way).
///
/// Used for observations and, separately with dimension 1, for returns. `state(clip:)` produces the
/// `NormalizerState` that inference, training and export apply.
public struct RunningNormalizer: Codable, Sendable, Equatable {
    public let dimension: Int
    /// Samples seen.
    public private(set) var count: Double
    public private(set) var mean: [Double]
    /// Sum of squared deviations from the mean, per dimension.
    public private(set) var sumOfSquares: [Double]

    public init(dimension: Int) {
        precondition(dimension > 0, "a normaliser needs at least one dimension")
        self.dimension = dimension
        count = 0
        mean = .init(repeating: 0, count: dimension)
        sumOfSquares = .init(repeating: 0, count: dimension)
    }

    /// Population variance per dimension (zero before any sample).
    public var variance: [Double] {
        count > 0 ? sumOfSquares.map { max($0 / count, 0) } : .init(repeating: 0, count: dimension)
    }

    /// Adds `rows` samples stored row-major in `batch` (rows × dimension).
    public mutating func update(batch: UnsafeBufferPointer<Float>, rows: Int) {
        update(batch: batch, rows: rows, includingMirror: nil)
    }

    /// The signed permutation swaps whole columns. Its means change sign and
    /// its squared deviations are unchanged. Merge in the same order as two
    /// explicit batches without transposing and rescanning every observation.
    mutating func update(batch: UnsafeBufferPointer<Float>, rows: Int, includingMirror mirror: SignedPermutation?) {
        precondition(batch.count >= rows * dimension, "batch is smaller than rows × dimension")
        guard rows > 0 else { return }
        var batchMean = [Double](repeating: 0, count: dimension)
        var batchSquares = [Double](repeating: 0, count: dimension)
        for r in 0..<rows {
            let base = r * dimension
            for i in 0..<dimension { batchMean[i] += Double(batch[base + i]) }
        }
        let n = Double(rows)
        for i in 0..<dimension { batchMean[i] /= n }
        for r in 0..<rows {
            let base = r * dimension
            for i in 0..<dimension {
                let d = Double(batch[base + i]) - batchMean[i]
                batchSquares[i] += d * d
            }
        }
        combine(count: n, mean: batchMean, sumOfSquares: batchSquares)
        if let mirror {
            precondition(mirror.count == dimension)
            let total = count + n
            for i in 0..<dimension {
                let j = mirror.indices[i]
                let reflected = batchMean[j] * Double(mirror.signs[i])
                let delta = reflected - mean[i]
                mean[i] += delta * n / total
                sumOfSquares[i] += batchSquares[j] + delta * delta * count * n / total
            }
            count = total
        }
    }

    /// Adds `rows` samples from an array (rows × dimension).
    public mutating func update(batch: [Float], rows: Int) {
        batch.withUnsafeBufferPointer { update(batch: $0, rows: rows) }
    }

    /// Folds another normaliser's samples into this one. Exact up to rounding, and associative.
    public mutating func merge(_ other: RunningNormalizer) {
        precondition(other.dimension == dimension, "normaliser dimensions differ")
        combine(count: other.count, mean: other.mean, sumOfSquares: other.sumOfSquares)
    }

    private mutating func combine(count otherCount: Double, mean otherMean: [Double], sumOfSquares otherSquares: [Double]) {
        guard otherCount > 0 else { return }
        let total = count + otherCount
        for i in 0..<dimension {
            let delta = otherMean[i] - mean[i]
            mean[i] += delta * otherCount / total
            sumOfSquares[i] += otherSquares[i] + delta * delta * count * otherCount / total
        }
        count = total
    }

    /// The statistics as applied by inference and export. Before any sample this is the identity.
    public func state(clip: Float = 10) -> NormalizerState {
        guard count > 0 else { return .identity(count: dimension, clip: clip) }
        return NormalizerState(mean: mean.map { Float($0) }, variance: variance.map { Float($0) }, count: count, clip: clip)
    }
}

/// A `NormalizerState` precomputed as shift and scale: `clamp((x - shift) * scale, -clip, clip)`.
struct NormalizerTransform {
    let shift: [Float]
    let scale: [Float]
    let clip: Float

    init(_ state: NormalizerState) {
        let n = state.mean.count
        if state.count > 0 {
            shift = state.mean
            scale = state.variance.map { 1 / ($0 + NormalizerState.epsilon).squareRoot() }
        } else {
            shift = .init(repeating: 0, count: n)
            scale = .init(repeating: 1, count: n)
        }
        clip = state.clip
    }

    var dimension: Int { shift.count }

    func apply(_ input: UnsafePointer<Float>, _ output: UnsafeMutablePointer<Float>, rows: Int) {
        let d = dimension
        shift.withUnsafeBufferPointer { shift in
            scale.withUnsafeBufferPointer { scale in
                for r in 0..<rows {
                    let base = r * d
                    for i in 0..<d {
                        output[base + i] = min(max((input[base + i] - shift[i]) * scale[i], -clip), clip)
                    }
                }
            }
        }
    }

    /// Normalises one value of dimension `index`.
    func apply(_ value: Float, index: Int = 0) -> Float {
        min(max((value - shift[index]) * scale[index], -clip), clip)
    }

    /// The inverse of `apply` for values that were not clipped.
    func invert(_ value: Float, index: Int = 0) -> Float {
        value / scale[index] + shift[index]
    }
}
