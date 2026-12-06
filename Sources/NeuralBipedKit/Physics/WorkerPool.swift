import Darwin
import Foundation
import Synchronization

/// Facts about this Mac's processors.
public enum ProcessorInfo {
    /// The number of performance cores (`hw.perflevel0.physicalcpu`). Falls back to the active processor count on
    /// machines without performance levels.
    public static var performanceCoreCount: Int {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        if sysctlbyname("hw.perflevel0.physicalcpu", &value, &size, nil, 0) == 0, value > 0 { return Int(value) }
        return max(1, ProcessInfo.processInfo.activeProcessorCount)
    }
}

/// Work a `WorkerPool` runs: `perform(index:)` is called once for every index of a dispatch, from any worker thread.
/// Implementations must make distinct indices touch disjoint state.
protocol ParallelJob: AnyObject, Sendable {
    func perform(index: Int)
}

/// A fixed set of worker threads that run a job over an index range and return when every index is done.
///
/// The threads live as long as the pool and sleep between dispatches. A dispatch allocates nothing: the job is an
/// existing object, indices are handed out through an atomic counter, and threads wake and report on semaphores.
/// Which thread runs which index varies; callers that need reproducible results keep each index's state separate.
final class WorkerPool {
    let threadCount: Int
    private let shared: Shared

    /// State shared with the worker threads.
    private final class Shared: Sendable {
        let start: [DispatchSemaphore]
        let done = DispatchSemaphore(value: 0)
        let next = Atomic<Int>(0)
        let count = Atomic<Int>(0)
        let stopping = Atomic<Bool>(false)
        // Written by the dispatching thread before it signals `start` and cleared after every worker has signalled
        // `done`; the semaphores order those writes before and after every worker's reads.
        nonisolated(unsafe) var job: (any ParallelJob)?

        init(threadCount: Int) {
            start = (0..<threadCount).map { _ in DispatchSemaphore(value: 0) }
        }

        func work(thread: Int) {
            while true {
                start[thread].wait()
                if stopping.load(ordering: .acquiring) { return }
                if let job {
                    let total = count.load(ordering: .relaxed)
                    while true {
                        let index = next.wrappingAdd(1, ordering: .relaxed).oldValue
                        if index >= total { break }
                        job.perform(index: index)
                    }
                }
                done.signal()
            }
        }
    }

    /// Starts `threadCount` worker threads (at least one). With one thread, jobs run on the calling thread.
    init(threadCount: Int) {
        self.threadCount = max(1, threadCount)
        shared = Shared(threadCount: self.threadCount)
        guard self.threadCount > 1 else { return }
        for index in 0..<self.threadCount {
            let shared = shared
            let thread = Thread { shared.work(thread: index) }
            thread.name = "NeuralBipedKit physics \(index)"
            thread.qualityOfService = .userInitiated
            thread.stackSize = 1 << 20
            thread.start()
        }
    }

    deinit {
        guard threadCount > 1 else { return }
        shared.stopping.store(true, ordering: .releasing)
        for semaphore in shared.start { semaphore.signal() }
    }

    /// Calls `job.perform(index:)` for every index in `0..<count` and returns when all have finished.
    func run(_ job: some ParallelJob, count: Int) {
        guard count > 0 else { return }
        if threadCount == 1 {
            for index in 0..<count { job.perform(index: index) }
            return
        }
        shared.job = job
        shared.count.store(count, ordering: .relaxed)
        shared.next.store(0, ordering: .relaxed)
        for semaphore in shared.start { semaphore.signal() }
        for _ in 0..<threadCount { shared.done.wait() }
        shared.job = nil
    }
}
