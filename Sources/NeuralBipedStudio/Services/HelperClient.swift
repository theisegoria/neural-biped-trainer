import Foundation
import NeuralBipedKit
import Synchronization

/// What went wrong talking to the training helper, in words a person can act on.
enum HelperError: Error, Equatable, Sendable {
    /// No helper executable was found at any of these paths.
    case helperNotFound(searched: [String])
    case launchFailed(String)
    /// The run's control socket does not answer: the helper is not running for this run.
    case notReachable
    /// The helper refused the command, with its reason.
    case rejected(String)
    case timedOut
    /// The helper's reply could not be read.
    case badReply(String)
    /// The helper exited with a non-zero status; the last lines it wrote.
    case helperExited(status: Int32, lastOutput: [String])

    case supervisorStopped([String])
    case preflightFailed([String])

    static func exit(_ status: Int32, training: Bool, output: [String]) -> Self {
        if training && status == 2 { return .supervisorStopped(output) }
        if training && status == 3 { return .preflightFailed(output) }
        return .helperExited(status: status, lastOutput: output)
    }

    var message: String {
        switch self {
        case .supervisorStopped: String(localized: "The supervisor stopped training.")
        case .preflightFailed: String(localized: "The dry run failed. Check the settings and the preflight report.")
        case .helperNotFound: String(localized: "The training helper could not be found.")
        case .launchFailed(let reason): String(localized: "The training helper could not start: \(reason)")
        case .notReachable: String(localized: "The training helper for this run is not responding.")
        case .rejected(let reason): String(localized: "The training helper declined: \(reason)")
        case .timedOut: String(localized: "The training helper did not answer in time.")
        case .badReply(let detail): String(localized: "The training helper's reply could not be read: \(detail)")
        case .helperExited(let status, _): String(localized: "The training helper stopped unexpectedly (exit status \(status)).")
        }
    }

    var recovery: String? {
        switch self {
        case .helperNotFound(let searched):
            String(localized: "Reinstall the app, or choose the helper in Settings. Looked in: \(searched.joined(separator: ", "))")
        case .notReachable: String(localized: "Start training again to resume from the last checkpoint.")
        case .helperExited(_, let lines), .supervisorStopped(let lines), .preflightFailed(let lines): lines.isEmpty ? nil : lines.suffix(3).joined(separator: "\n")
        case .timedOut: String(localized: "It may be busy writing a checkpoint; try again in a moment.")
        default: nil
        }
    }
}

/// Things the helper client reports as they happen.
enum HelperEvent: Sendable, Equatable {
    case launched(run: URL, invocation: HelperInvocation, pid: Int32)
    case exited(run: URL, invocation: HelperInvocation, status: Int32)
}

/// Starts the `neural-biped` helper for a run and talks to it over the run's control socket. An actor: process
/// launch, socket I/O and waiting all happen off the main thread. One long-lived connection per run carries every
/// command and is re-opened if the helper restarts.
actor HelperClient {
    private let executable: @Sendable () -> URL?
    private let searched: @Sendable () -> [String]
    private let launcher: any HelperLaunching
    private let socketPath: @Sendable (URL) -> String
    private let timeout: TimeInterval
    private var processes: [String: (invocation: HelperInvocation, process: any HelperProcess)] = [:]
    private var trainingStarts = Set<String>()
    private var benchmarking = false
    private var reachability: [URL: (expires: ContinuousClock.Instant, probe: Task<Bool, Never>)] = [:]
    private let reachabilityTTL: Duration
    private var channels: [String: ControlChannel] = [:]
    private final class OutputTail: Sendable {
        let lines = Mutex<[String]>([])

        func append(_ line: String) {
            lines.withLock {
                $0.append(line)
                if $0.count > HelperClient.outputLinesKept { $0.removeFirst() }
            }
        }
    }

    private var output: [String: OutputTail] = [:]
    private let continuation: AsyncStream<HelperEvent>.Continuation
    /// Launches and exits, for the app model to follow.
    nonisolated let events: AsyncStream<HelperEvent>

    static let outputLinesKept = 200

    init(executable: @escaping @Sendable () -> URL?, searched: @escaping @Sendable () -> [String] = { [] },
         launcher: any HelperLaunching = ProcessLauncher(),
         socketPath: @escaping @Sendable (URL) -> String = { RunLayout.controlSocket(for: $0).path },
         timeout: TimeInterval = 5, reachabilityTTL: Duration = .seconds(2)) {
        self.reachabilityTTL = reachabilityTTL
        self.executable = executable
        self.searched = searched
        self.launcher = launcher
        self.socketPath = socketPath
        self.timeout = timeout
        (events, continuation) = AsyncStream.makeStream(of: HelperEvent.self)
    }

    /// Launches the helper for `invocation`. Training refuses to start a second helper for a run that has one.
    func start(_ invocation: HelperInvocation) async throws(HelperError) {
        guard !benchmarking else { throw .rejected(String(localized: "The hardware benchmark is running.")) }
        let key = invocation.run.path
        if trainingStarts.contains(key) || processes[key] != nil { throw .rejected(String(localized: "A helper is already running for this run.")) }
        if case .train = invocation, processes.values.contains(where: { if case .export = $0.invocation { true } else { false } }) {
            throw .rejected("The policy export is running.")
        }
        if case .train = invocation {
            // Reserve the run before suspending. A concurrent launch must see the reservation.
            trainingStarts.insert(key)
            defer { trainingStarts.remove(key) }
            let path = socketPath(invocation.run)
            if await Task.detached(operation: { Self.probe(path) }).value {
                throw .rejected(String(localized: "A helper is already running for this run."))
            }
        }
        guard let executable = executable() else { throw .helperNotFound(searched: searched()) }
        let process: any HelperProcess
        let tail = OutputTail()
        do {
            process = try launcher.launch(executable, arguments: invocation.arguments, output: tail.append)
        } catch {
            throw .launchFailed(error.localizedDescription)
        }
        reachability[invocation.run] = nil
        processes[key] = (invocation, process)
        output[key] = tail
        continuation.yield(.launched(run: invocation.run, invocation: invocation, pid: process.processIdentifier))
        Task { [weak self] in
            let status = await process.waitForExit()
            await self?.processExited(key: key, invocation: invocation, status: status)
        }
    }

    func computeIsIdle(checking runs: [URL]) async -> Bool {
        guard !benchmarking, trainingStarts.isEmpty, processes.isEmpty else { return false }
        let paths = Set(runs.map(socketPath))
        let occupied = await Task.detached { paths.contains(where: Self.probe) }.value
        return !occupied && !benchmarking && trainingStarts.isEmpty && processes.isEmpty
    }

    func benchmark(checking runs: [URL]) async throws -> BenchmarkReport {
        guard await computeIsIdle(checking: runs), !benchmarking, trainingStarts.isEmpty, processes.isEmpty else { throw HelperError.rejected(String(localized: "Wait for the current helper to finish.")) }
        guard let executable = executable() else { throw HelperError.helperNotFound(searched: searched()) }
        benchmarking = true
        defer { benchmarking = false }
        let lines = Mutex<[String]>([])
        let process = try launcher.launch(executable, arguments: HelperInvocation.benchmarkArguments(quick: true)) { line in
            lines.withLock { $0.append(line) }
        }
        let status = await process.waitForExit()
        let output = lines.withLock { $0 }
        guard status == 0 else { throw HelperError.helperExited(status: status, lastOutput: output) }
        return try FormatsJSON.decoder().decode(BenchmarkReport.self, from: Data(output.joined(separator: "\n").utf8))
    }

    func startExportIfIdle(_ invocation: HelperInvocation, checking runs: [URL]) async throws(HelperError) -> Bool {
        guard await computeIsIdle(checking: runs), !benchmarking, trainingStarts.isEmpty, processes.isEmpty else { return false }
        try await start(invocation)
        return true
    }

    /// Whether this client launched a helper for `run` that is still running.
    func isRunning(_ run: URL) -> Bool { processes[run.path] != nil }

    /// Sends one command to the helper running `run` and returns its reply. A reply that declines throws `.rejected`.
    @discardableResult
    func send(_ command: RunControlCommand, to run: URL) async throws(HelperError) -> RunControlReply {
        let key = run.path
        let channel = channels[key] ?? ControlChannel(path: socketPath(run), timeout: timeout)
        channels[key] = channel
        let reply: RunControlReply
        do { reply = try await channel.send(command) } catch { reachability[run] = nil; throw error }
        reachability[run] = nil
        guard reply.accepted else { throw .rejected(reply.message ?? String(localized: "No reason given.")) }
        return reply
    }

    /// Whether a helper answers on `run`'s control socket (whoever launched it).
    func isReachable(_ run: URL) async -> Bool {
        let now = ContinuousClock.now
        if let entry = reachability[run], now < entry.expires { return await entry.probe.value }
        let task = Task.detached { [socketPath] in Self.probe(socketPath(run)) }
        reachability[run] = (now.advanced(by: reachabilityTTL), task)
        return await task.value
    }

    private static func probe(_ path: String) -> Bool {
        FileManager.default.fileExists(atPath: path) && (try? UnixSocket.connect(to: path, timeout: 1)) != nil
    }

    /// The last lines the helper for `run` wrote.
    func recentOutput(for run: URL) -> [String] { output[run.path]?.lines.withLock { $0 } ?? [] }

    /// Closes the connection to `run`'s helper (the helper keeps running).
    func disconnect(_ run: URL) {
        channels[run.path]?.close()
        channels[run.path] = nil
    }

    private func processExited(key: String, invocation: HelperInvocation, status: Int32) {
        reachability[invocation.run] = nil
        processes[key] = nil
        channels[key]?.close()
        channels[key] = nil
        continuation.yield(.exited(run: invocation.run, invocation: invocation, status: status))
    }
}

/// One connection to a control socket, used from a private serial queue so blocking socket calls never run on the
/// main thread or tie up the concurrency pool. Reconnects once if the connection was closed under it.
final class ControlChannel: @unchecked Sendable {
    private let path: String
    private let timeout: TimeInterval
    private let queue = DispatchQueue(label: "io.github.theisegoria.neuralbipedstudio.control")
    /// Touched only on `queue`.
    private var socket: UnixSocket?

    init(path: String, timeout: TimeInterval) {
        self.path = path
        self.timeout = timeout
    }

    func send(_ command: RunControlCommand) async throws(HelperError) -> RunControlReply {
        let result: Result<RunControlReply, HelperError> = await withCheckedContinuation { continuation in
            queue.async { continuation.resume(returning: self.exchange(command)) }
        }
        return try result.get()
    }

    func close() { queue.async { self.socket?.close(); self.socket = nil } }

    private func exchange(_ command: RunControlCommand) -> Result<RunControlReply, HelperError> {
        let line: Data
        do {
            line = try FormatsJSON.compactEncoder().encode(command) + Data([0x0A])
        } catch {
            return .failure(.badReply(error.localizedDescription))
        }
        // An existing connection may have been closed by a helper that restarted: try once more on a fresh one.
        for attempt in 0..<2 {
            let reused = socket != nil
            do throws(SocketError) {
                let connection: UnixSocket
                if let socket { connection = socket } else {
                    connection = try UnixSocket.connect(to: path, timeout: timeout)
                    socket = connection
                }
                try connection.write(line)
                let replyLine = try connection.readLine()
                guard let reply = try? FormatsJSON.decoder().decode(RunControlReply.self, from: replyLine) else {
                    socket?.close(); socket = nil
                    return .failure(.badReply(String(decoding: replyLine.prefix(200), as: UTF8.self)))
                }
                return .success(reply)
            } catch {
                socket?.close(); socket = nil
                if error == .timedOut { return .failure(.timedOut) }
                if reused && attempt == 0 { continue }
                return .failure(.notReachable)
            }
        }
        return .failure(.notReachable)
    }
}
