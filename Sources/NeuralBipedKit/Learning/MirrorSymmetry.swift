import Foundation

/// A permutation with signs: `output[i] = signs[i] * input[indices[i]]`. Describes how a left–right mirror maps a
/// vector (swap left and right joints, negate lateral components).
public struct SignedPermutation: Codable, Sendable, Equatable {
    public var indices: [Int]
    public var signs: [Float]

    public init(indices: [Int], signs: [Float]) {
        precondition(indices.count == signs.count, "indices and signs differ in length")
        precondition(Set(indices) == Set(0..<indices.count), "not a permutation")
        precondition(signs.allSatisfy { $0 == 1 || $0 == -1 }, "signs must be ±1")
        self.indices = indices
        self.signs = signs
    }

    public static func identity(_ count: Int) -> SignedPermutation {
        SignedPermutation(indices: Array(0..<count), signs: .init(repeating: 1, count: count))
    }

    public var count: Int { indices.count }

    /// Applies the map to `rows` row-major vectors.
    func apply(_ input: UnsafePointer<Float>, _ output: UnsafeMutablePointer<Float>, rows: Int) {
        let n = count
        indices.withUnsafeBufferPointer { idx in
            signs.withUnsafeBufferPointer { sgn in
                for r in 0..<rows {
                    let base = r * n
                    for i in 0..<n { output[base + i] = sgn[i] * input[base + idx[i]] }
                }
            }
        }
    }
}

/// Mirror-symmetry augmentation: every minibatch is extended with its mirrored copy (observation and pre-tanh
/// action mapped, same advantages and returns). Because `tanh` is odd, mirroring `u` mirrors the action.
///
/// The observation map applies to raw observations; the trainer un-normalises, mirrors and re-normalises. The
/// observation normaliser absorbs the mirrored observations as well as the real ones: measured on a task seen from
/// one side only, a normaliser fitted to real data alone put the mirrored inputs several standard deviations out
/// and the policy learned the wrong sign there. Mirrored samples get the collecting policy's own log-probability of
/// the mirrored action at the mirrored observation, so their PPO ratio starts at 1 like any other sample.
public struct MirrorSymmetry: Codable, Sendable, Equatable {
    public var observation: SignedPermutation
    public var action: SignedPermutation

    public init(observation: SignedPermutation, action: SignedPermutation) {
        self.observation = observation
        self.action = action
    }
}
