import Darwin
import Foundation
import Synchronization
import Testing
@testable import NeuralBipedKit

/// Counts heap allocations made on one thread, through libmalloc's `malloc_logger` hook (the one stack logging
/// uses). Other threads are ignored, so tests running in parallel do not disturb the count.
enum AllocationCounter {
    typealias Logger = @convention(c) (UInt32, UInt, UInt, UInt, UInt, UInt32) -> Void

    static let count = Atomic<Int>(0)
    static let watchedThread = Atomic<UInt64>(0)

    static let logger: Logger = { type, _, _, _, _, _ in
        // Bit 1 marks an allocation (malloc, calloc, realloc's new block).
        guard type & 2 != 0 else { return }
        var thread: UInt64 = 0
        pthread_threadid_np(nil, &thread)
        if thread == AllocationCounter.watchedThread.load(ordering: .relaxed) {
            AllocationCounter.count.add(1, ordering: .relaxed)
        }
    }

    /// Allocations made by `body` on the calling thread, or nil if the hook is unavailable.
    static func allocations(in body: () -> Void) -> Int? {
        guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "malloc_logger") else { return nil }
        let slot = symbol.assumingMemoryBound(to: Optional<Logger>.self)
        guard slot.pointee == nil else { return nil } // stack logging is on; leave it alone
        var thread: UInt64 = 0
        pthread_threadid_np(nil, &thread)
        watchedThread.store(thread, ordering: .relaxed)
        count.store(0, ordering: .relaxed)
        slot.pointee = logger
        body()
        slot.pointee = nil
        watchedThread.store(0, ordering: .relaxed)
        return count.load(ordering: .relaxed)
    }
}

/// The step path must not allocate, with or without the natural-motion options.
@Suite(.serialized) struct StepAllocationTests {
    static func allocations(_ configuration: BipedEnvironmentConfiguration) throws -> (steps: Int?, control: Int?) {
        let env = try Humanoid.environment(configuration, count: 1, threads: 1)
        let buffers = StepBuffers(environmentCount: 1, observationCount: env.observationCount)
        env.reset(seed: 3, into: buffers)
        let instance = env.instance(0)
        var generator = SeededGenerator(seed: 3)
        let actions = (0..<200).map { _ in Humanoid.randomActions(env.actionCount, using: &generator) }
        var observation = [Float](repeating: 0, count: env.observationCount), final = observation
        // Warm up (first touches, lazily initialised statics).
        for k in 0..<5 {
            actions[k].withUnsafeBufferPointer { a in
                observation.withUnsafeMutableBufferPointer { o in
                    final.withUnsafeMutableBufferPointer { f in
                        guard let a = a.baseAddress, let o = o.baseAddress, let f = f.baseAddress else { return }
                        _ = instance.step(action: a, assistStrength: 0, observation: o, finalObservation: f)
                    }
                }
            }
        }
        let steps = AllocationCounter.allocations {
            for action in actions {
                action.withUnsafeBufferPointer { a in
                    observation.withUnsafeMutableBufferPointer { o in
                        final.withUnsafeMutableBufferPointer { f in
                            guard let a = a.baseAddress, let o = o.baseAddress, let f = f.baseAddress else { return }
                            _ = instance.step(action: a, assistStrength: 0, observation: o, finalObservation: f)
                        }
                    }
                }
            }
        }
        // A control that must allocate, to prove the hook works.
        let control = AllocationCounter.allocations {
            let array = (0..<1000).map { Double($0) }
            blackHole(array)
        }
        return (steps, control)
    }

    @inline(never) static func blackHole<T>(_ value: T) { withExtendedLifetime(value) {} }

    @Test func stepPathDoesNotAllocate() throws {
        // Random actions make the humanoid fall, so the 200 steps include episode resets.
        for (name, configuration) in [("default", Humanoid.quiet), ("natural", BipedEnvironmentConfiguration.natural()
                                                                    .withoutPerturbations())] {
            let (steps, control) = try Self.allocations(configuration)
            guard let steps, let control, control > 0 else {
                print("allocations: malloc_logger hook unavailable; skipped")
                return
            }
            print("allocations: \(name): \(steps) heap allocations in 200 steps (control: \(control))")
            // Unoptimised builds allocate coroutine frames for array element accessors; the guarantee is for
            // optimised builds (`swift test -c release -Xswiftc -enable-testing`).
            #expect(steps == 0 || _isDebugAssertConfiguration())
        }
    }
}
