import Darwin
import Foundation
import NeuralBipedKit
import Synchronization
@testable import NeuralBipedStudio

/// A fresh temporary folder, removed by `cleanUp()`. Paths are canonical (`/private/var/...`), as FSEvents reports them.
struct TemporaryFolder: Sendable {
    let url: URL

    init(_ name: String = "NBSTests") throws {
        let raw = FileManager.default.temporaryDirectory.appendingPathComponent("\(name)-\(UUID().uuidString.prefix(8))", isDirectory: true)
        try FileManager.default.createDirectory(at: raw, withIntermediateDirectories: true)
        url = LibraryScanner.canonical(raw)
    }

    func cleanUp() { try? FileManager.default.removeItem(at: url) }
}

/// A short socket path: Unix socket paths are limited to 104 bytes.
func shortSocketPath(_ name: String) -> String {
    let directory = "/tmp/nbs-t-\(UUID().uuidString.prefix(6))"
    try? FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
    return directory + "/" + name
}

/// Polls `condition` on the main actor until it holds or `timeout` passes.
@MainActor
func eventually(timeout: Duration = .seconds(30), _ condition: @MainActor () async -> Bool) async -> Bool {
    let clock = ContinuousClock()
    let deadline = clock.now + timeout
    while clock.now < deadline {
        if await condition() { return true }
        try? await Task.sleep(for: .milliseconds(20))
    }
    return await condition()
}

// MARK: Helper process

/// A helper process that exits when told to.
final class FakeHelperProcess: HelperProcess, @unchecked Sendable {
    let processIdentifier: Int32
    private let exit = Mutex<(status: Int32?, waiters: [CheckedContinuation<Int32, Never>])>((nil, []))

    init(pid: Int32) { processIdentifier = pid }

    func waitForExit() async -> Int32 {
        await withCheckedContinuation { continuation in
            let done: Int32? = exit.withLock { state in
                if let status = state.status { return status }
                state.waiters.append(continuation)
                return nil
            }
            if let done { continuation.resume(returning: done) }
        }
    }

    func terminate() { finish(15) }

    func finish(_ status: Int32) {
        let waiters = exit.withLock { state -> [CheckedContinuation<Int32, Never>] in
            guard state.status == nil else { return [] }
            state.status = status
            defer { state.waiters = [] }
            return state.waiters
        }
        waiters.forEach { $0.resume(returning: status) }
    }
}

/// Records launches and hands out `FakeHelperProcess`es; can be told to fail.
final class FakeLauncher: HelperLaunching, @unchecked Sendable {
    struct Launch: Sendable {
        var executable: URL
        var arguments: [String]
        var process: FakeHelperProcess
        var output: @Sendable (String) -> Void
    }

    private let state = Mutex<(launches: [Launch], failNext: Bool)>(([], false))

    var launches: [Launch] { state.withLock { $0.launches } }
    func failNextLaunch() { state.withLock { $0.failNext = true } }

    func launch(_ executable: URL, arguments: [String], output: @escaping @Sendable (String) -> Void) throws -> any HelperProcess {
        try state.withLock { state in
            if state.failNext {
                state.failNext = false
                throw CocoaError(.fileReadNoPermission)
            }
            let process = FakeHelperProcess(pid: Int32(1000 + state.launches.count))
            state.launches.append(Launch(executable: executable, arguments: arguments, process: process, output: output))
            return process
        }
    }
}

// MARK: Unix socket server

/// A real Unix socket server on a background thread: accepts connections and answers each line with `respond`, or
/// streams `frames` to each client. Stop it to close the listener and every connection.
final class FakeSocketServer: @unchecked Sendable {
    let path: String
    private let listener: Int32
    private let state = Mutex<(clients: [Int32], received: [Data], stopped: Bool, accepted: Int)>(([], [], false, 0))
    private let respond: (@Sendable (Data) -> Data?)?
    private let stream: (@Sendable (Int) -> [UInt8])?

    var received: [Data] { state.withLock { $0.received } }
    var acceptedCount: Int { state.withLock { $0.accepted } }

    /// A control server: each received line is passed to `respond`, whose result (if any) is written back with a
    /// newline. Returning nil leaves the client waiting (to test timeouts).
    convenience init(path: String, respond: @escaping @Sendable (Data) -> Data?) throws {
        try self.init(path: path, respond: respond, stream: nil)
    }

    /// A viewer server: each connection is sent `stream(connectionIndex)` and then held open.
    convenience init(path: String, stream: @escaping @Sendable (Int) -> [UInt8]) throws {
        try self.init(path: path, respond: nil, stream: stream)
    }

    private init(path: String, respond: (@Sendable (Data) -> Data?)?, stream: (@Sendable (Int) -> [UInt8])?) throws {
        self.path = path
        self.respond = respond
        self.stream = stream
        unlink(path)
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw POSIXError(.EIO) }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        withUnsafeMutableBytes(of: &address.sun_path) { buffer in
            for (i, b) in bytes.enumerated() where i < buffer.count - 1 { buffer[i] = b }
        }
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard bound == 0, listen(fd, 8) == 0 else { Darwin.close(fd); throw POSIXError(.EADDRINUSE) }
        listener = fd
        let thread = Thread { [self] in acceptLoop() }
        thread.start()
    }

    func stop() {
        let clients = state.withLock { state -> [Int32] in
            state.stopped = true
            defer { state.clients = [] }
            return state.clients
        }
        clients.forEach { shutdown($0, SHUT_RDWR); Darwin.close($0) }
        shutdown(listener, SHUT_RDWR)
        Darwin.close(listener)
        unlink(path)
    }

    /// Closes every open client connection but keeps listening (a helper that dropped its connections).
    func dropClients() {
        let clients = state.withLock { state -> [Int32] in
            defer { state.clients = [] }
            return state.clients
        }
        clients.forEach { shutdown($0, SHUT_RDWR); Darwin.close($0) }
    }

    private func acceptLoop() {
        while true {
            let client = accept(listener, nil, nil)
            guard client >= 0 else { return }
            var on: Int32 = 1
            setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
            let index: Int? = state.withLock { state in
                guard !state.stopped else { return nil }
                state.clients.append(client)
                state.accepted += 1
                return state.accepted - 1
            }
            guard let index else { Darwin.close(client); return }
            Thread { [self] in serve(client, index: index) }.start()
        }
    }

    private func serve(_ client: Int32, index: Int) {
        if let stream {
            let bytes = stream(index)
            _ = bytes.withUnsafeBytes { write(client, $0.baseAddress, $0.count) }
            var scratch = [UInt8](repeating: 0, count: 64)
            while read(client, &scratch, scratch.count) > 0 {}
            return
        }
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 4096)
        while true {
            let n = read(client, &chunk, chunk.count)
            guard n > 0 else { return }
            buffer.append(contentsOf: chunk[0..<n])
            while let newline = buffer.firstIndex(of: 0x0A) {
                let line = Data(buffer[buffer.startIndex..<newline])
                buffer.removeSubrange(buffer.startIndex...newline)
                state.withLock { $0.received.append(line) }
                if var reply = respond?(line) {
                    reply.append(0x0A)
                    _ = reply.withUnsafeBytes { write(client, $0.baseAddress, $0.count) }
                }
            }
        }
    }
}

/// Encodes a reply line.
func replyData(_ reply: RunControlReply) -> Data {
    (try? FormatsJSON.compactEncoder().encode(reply)) ?? Data()
}

// MARK: Viewer

/// An in-memory viewer transport: each `open()` returns the next scripted connection, or fails.
final class FakeViewerTransport: ViewerTransport, @unchecked Sendable {
    private let scripts = Mutex<(pending: [[UInt8]?], opened: Int)>(([], 0))

    /// Each element is one connection's bytes; nil means the connection attempt fails.
    init(_ connections: [[UInt8]?]) { scripts.withLock { $0.pending = connections } }

    var openCount: Int { scripts.withLock { $0.opened } }

    func open() throws -> any ViewerConnection {
        let next: [UInt8]?? = scripts.withLock { state in
            state.opened += 1
            return state.pending.isEmpty ? .some(nil) : state.pending.removeFirst()
        }
        guard let bytes = next.flatMap({ $0 }) else { throw SocketError.notListening("fake") }
        return FakeViewerConnection(bytes)
    }
}

/// Delivers its bytes in two reads, then ends (as a helper that exits does).
final class FakeViewerConnection: ViewerConnection, @unchecked Sendable {
    private let chunks = Mutex<[Data]>([])

    init(_ bytes: [UInt8]) {
        let middle = bytes.count / 2
        chunks.withLock { $0 = [Data(bytes[..<middle]), Data(bytes[middle...])] }
    }

    func read() throws -> Data {
        if let chunk = chunks.withLock({ $0.isEmpty ? nil : $0.removeFirst() }) { return chunk }
        throw SocketError.closed
    }

    func interrupt() { chunks.withLock { $0 = [] } }
}

/// A framed viewer stream: a header then `frames` frames.
func viewerStream(frames: Int, startStep: UInt64 = 0, header: Bool = true) throws -> [UInt8] {
    let recording = SampleRuns.recording(frames: frames)
    var out: [UInt8] = []
    if header { try FrameStream.append(recording.segments[0].header.encoded(), to: &out) }
    for (i, var frame) in recording.segments[0].frames.enumerated() {
        frame.step = startStep + UInt64(i)
        try FrameStream.append(frame.encoded(), to: &out)
    }
    return out
}

// MARK: Defaults

/// A throwaway `UserDefaults` suite.
func scratchDefaults() -> UserDefaults {
    let name = "NBSTests-\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: name) ?? .standard
    defaults.removePersistentDomain(forName: name)
    return defaults
}
