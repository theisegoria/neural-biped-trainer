import Foundation
import Synchronization

/// A launched helper process. The live one wraps `Process`; tests use a fake that writes a run folder over time.
protocol HelperProcess: AnyObject, Sendable {
    var processIdentifier: Int32 { get }
    /// Suspends until the process exits, and returns its exit status.
    func waitForExit() async -> Int32
    /// Asks the process to exit (SIGTERM).
    func terminate()
}

/// Starts helper processes.
protocol HelperLaunching: Sendable {
    /// Starts `executable` with `arguments`. Every line the process writes (stdout and stderr) goes to `output`, on a
    /// background queue.
    func launch(_ executable: URL, arguments: [String], output: @escaping @Sendable (String) -> Void) throws -> any HelperProcess
}

/// Launches the helper as a child process with `Process`. The child is not tied to any window, and keeps running if
/// the window closes; its output is drained continuously so it never blocks on a full pipe.
struct ProcessLauncher: HelperLaunching {
    func launch(_ executable: URL, arguments: [String], output: @escaping @Sendable (String) -> Void) throws -> any HelperProcess {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = FileManager.default.temporaryDirectory
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        process.standardInput = FileHandle.nullDevice
        let lines = LineSplitter(output)
        let drained = DispatchGroup()
        drained.enter()
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                lines.finish()
                drained.leave()
            } else {
                lines.feed(data)
            }
        }
        let live = LiveHelperProcess(process: process)
        process.terminationHandler = { [weak live] finished in
            let status = finished.terminationStatus
            // The last diagnostic may still be in the pipe when waitpid reports the exit.
            drained.notify(queue: .global()) { [weak live] in live?.didExit(status) }
        }
        do { try process.run() } catch {
            pipe.fileHandleForReading.readabilityHandler = nil
            throw error
        }
        return live
    }
}

/// Splits a byte stream into lines for `output`.
private final class LineSplitter: Sendable {
    private let output: @Sendable (String) -> Void
    private let buffer = Mutex(Data())

    init(_ output: @escaping @Sendable (String) -> Void) { self.output = output }

    func feed(_ data: Data) {
        let lines: [String] = buffer.withLock { buffer in
            buffer.append(data)
            guard let last = buffer.lastIndex(of: 0x0A) else { return [] }
            let complete = buffer[buffer.startIndex..<last]
            buffer = Data(buffer[buffer.index(after: last)...])
            return complete.split(separator: 0x0A, omittingEmptySubsequences: false).map { String(decoding: $0, as: UTF8.self) }
        }
        lines.forEach(output)
    }

    func finish() {
        let rest = buffer.withLock { buffer in defer { buffer.removeAll() }; return buffer }
        if !rest.isEmpty { output(String(decoding: rest, as: UTF8.self)) }
    }
}

/// `Process`, with its exit delivered to any number of waiters. `Process` is only asked for `terminate()` after launch.
final class LiveHelperProcess: HelperProcess, @unchecked Sendable {
    private let process: Process
    private let state = Mutex<(status: Int32?, waiters: [CheckedContinuation<Int32, Never>])>((nil, []))
    var processIdentifier: Int32 { process.processIdentifier }

    init(process: Process) { self.process = process }

    fileprivate func didExit(_ status: Int32) {
        let waiters = state.withLock { state in
            state.status = status
            defer { state.waiters.removeAll() }
            return state.waiters
        }
        waiters.forEach { $0.resume(returning: status) }
    }

    func waitForExit() async -> Int32 {
        await withCheckedContinuation { continuation in
            let done: Int32? = state.withLock { state in
                if let status = state.status { return status }
                state.waiters.append(continuation)
                return nil
            }
            if let done { continuation.resume(returning: done) }
        }
    }

    func terminate() { process.terminate() }
}
