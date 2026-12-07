import Darwin
import Foundation
import NeuralBipedKit
import simd
@testable import NeuralBipedStudio

/// Helpers shared by the viewport tests.
enum StageTest {
    static func close(_ a: Float, _ b: Float, _ tolerance: Float = 1e-5) -> Bool { abs(a - b) <= tolerance }

    static func close(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ tolerance: Float = 1e-5) -> Bool {
        simd_length(a - b) <= tolerance
    }

    /// Equal rotations (q and -q are the same rotation).
    static func sameRotation(_ a: simd_quatf, _ b: simd_quatf, _ tolerance: Float = 1e-5) -> Bool {
        abs(abs(simd_dot(a.vector, b.vector)) - 1) <= tolerance
    }

    /// A frame of `bodies` bodies all at `position` (MuJoCo coordinates) with identity orientation.
    static func frame(time: Double, step: UInt64, bodies: Int = 2, position: SIMD3<Float>) -> FramePacket {
        var f = FramePacket(step: step, time: time)
        f.bodyPositions = (0..<bodies).flatMap { _ in [position.x, position.y, position.z] }
        f.bodyOrientations = (0..<bodies).flatMap { _ in [Float(1), 0, 0, 0] }
        return f
    }
}

/// Counts heap allocations made on the calling thread while `body` runs, through libmalloc's `malloc_logger` hook
/// (the one stack logging uses). Returns nil when the hook is unavailable.
enum AllocationCounter {
    private typealias Logger = @convention(c) (UInt32, UInt, UInt, UInt, UInt, UInt32) -> Void
    nonisolated(unsafe) private static var count = 0
    nonisolated(unsafe) private static var thread: pthread_t?

    private static let logger: Logger = { type, _, _, _, _, _ in
        // Bit 1 (0x2) marks an allocation; frees and reallocs-as-free are other bits.
        guard type & 0x2 != 0, let t = AllocationCounter.thread, pthread_equal(pthread_self(), t) != 0 else { return }
        AllocationCounter.count += 1
    }

    static func count(_ body: () -> Void) -> Int? {
        guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "malloc_logger") else { return nil }
        let slot = symbol.assumingMemoryBound(to: Optional<Logger>.self)
        guard slot.pointee == nil else { return nil }
        count = 0
        thread = pthread_self()
        slot.pointee = logger
        body()
        slot.pointee = nil
        thread = nil
        return count
    }
}
