import Foundation
import NeuralBipedKit
import Observation
import Synchronization

/// A byte stream carrying a `FrameStream`: the run's viewer socket, or a fake in tests.
protocol ViewerTransport: Sendable {
    func open() throws -> any ViewerConnection
}

protocol ViewerConnection: AnyObject, Sendable {
    /// The next bytes, blocking. Throws at end of stream or on error.
    func read() throws -> Data
    /// Wakes a blocked `read` (it then throws) so the reader can stop.
    func interrupt()
}

/// The viewer socket of a run.
struct SocketViewerTransport: ViewerTransport {
    let path: String
    func open() throws -> any ViewerConnection { SocketViewerConnection(try UnixSocket.connect(to: path, timeout: 2)) }
}

private final class SocketViewerConnection: ViewerConnection {
    let socket: UnixSocket
    init(_ socket: UnixSocket) { self.socket = socket }
    func read() throws -> Data {
        while true {
            do { return try socket.read() } catch SocketError.timedOut { continue }
        }
    }
    func interrupt() { socket.interrupt() }
}

/// The newest header and frame from the reader thread, picked up by the main actor at display cadence. A slow
/// consumer sees the newest frame, never a backlog, and never misses a header.
private final class ViewerMailbox: Sendable {
    struct Contents {
        var headerGeneration = 0
        var header: FrameHeader?
        var frame: FramePacket?
        var connected = false
        var framesReceived = 0
        var lastError: String?
    }

    let contents = Mutex(Contents())
    let wake: AsyncStream<Void>
    private let continuation: AsyncStream<Void>.Continuation

    init() { (wake, continuation) = AsyncStream.makeStream(of: Void.self, bufferingPolicy: .bufferingNewest(1)) }

    func update(_ change: (inout Contents) -> Void) {
        contents.withLock { change(&$0) }
        continuation.yield()
    }

    func finish() { continuation.finish() }
}

/// Connects to a run's viewer socket, decodes frames on a background thread, and hands the newest `FrameHeader` and
/// `FramePacket` to a `StageModel`. Reconnects with backoff while started.
@MainActor @Observable final class ViewerClient {
    enum Status: Equatable, Sendable { case stopped, connecting, connected }

    private(set) var status: Status = .stopped
    private(set) var framesReceived = 0
    private(set) var lastError: String?

    @ObservationIgnored var layoutSeed: UInt64?
    @ObservationIgnored private var reader: ViewerReader?
    @ObservationIgnored private var consumer: Task<Void, Never>?

    init() {}

    /// Close the preview socket while it is unused. The helper checks its
    /// subscriber count before it allocates or encodes a live physics frame.
    func follow(_ transport: @autoclosure () -> any ViewerTransport, stage: StageModel, visible: Bool) {
        guard visible, !stage.isPaused else { stop(); return }
        if reader == nil { start(transport(), stage: stage) }
    }

    /// Starts feeding `stage` from `transport`. Replaces any previous connection.
    func start(_ transport: any ViewerTransport, stage: StageModel, retryDelay: TimeInterval = 0.5) {
        stop()
        let mailbox = ViewerMailbox()
        let reader = ViewerReader(transport: transport, mailbox: mailbox, retryDelay: retryDelay)
        self.reader = reader
        status = .connecting
        reader.start()
        var generation = 0
        consumer = Task { [weak self] in
            for await _ in mailbox.wake {
                guard let self, !Task.isCancelled, self.reader === reader else { return }
                let snapshot = mailbox.contents.withLock { contents in
                    defer { contents.frame = nil }
                    return contents
                }
                if snapshot.headerGeneration != generation {
                    generation = snapshot.headerGeneration
                    stage.header = snapshot.header
                }
                if let frame = snapshot.frame, !stage.isPaused { stage.showLive(frame, layoutSeed: self.layoutSeed) }
                self.status = snapshot.connected ? .connected : .connecting
                self.framesReceived = snapshot.framesReceived
                self.lastError = snapshot.lastError
            }
        }
    }

    func stop() {
        reader?.stop()
        reader = nil
        consumer?.cancel()
        consumer = nil
        status = .stopped
    }
}

/// The background reader: connect, read, decode, deliver; on any failure wait and connect again.
private final class ViewerReader: Sendable {
    private let transport: any ViewerTransport
    private let mailbox: ViewerMailbox
    private let retryDelay: TimeInterval
    private let state = Mutex<(stopped: Bool, connection: (any ViewerConnection)?)>((false, nil))

    init(transport: any ViewerTransport, mailbox: ViewerMailbox, retryDelay: TimeInterval) {
        self.transport = transport
        self.mailbox = mailbox
        self.retryDelay = retryDelay
    }

    private var isStopped: Bool { state.withLock { $0.stopped } }

    func start() {
        let thread = Thread { [self] in run() }
        thread.name = "Neural Biped Studio viewer"
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    func stop() {
        let connection = state.withLock { state in
            state.stopped = true
            return state.connection
        }
        connection?.interrupt()
        mailbox.finish()
    }

    private func run() {
        var delay = retryDelay
        while !isStopped {
            do {
                let connection = try transport.open()
                let proceed = state.withLock { state in
                    guard !state.stopped else { return false }
                    state.connection = connection
                    return true
                }
                guard proceed else { connection.interrupt(); return }
                mailbox.update { $0.connected = true; $0.lastError = nil }
                delay = retryDelay
                try pump(connection)
            } catch {
                if !isStopped { mailbox.update { $0.connected = false; $0.lastError = String(describing: error) } }
            }
            state.withLock { $0.connection = nil }
            // Back off, in slices so a stop is noticed promptly.
            let until = Date().addingTimeInterval(delay)
            while !isStopped && Date() < until { Thread.sleep(forTimeInterval: 0.05) }
            delay = min(delay * 2, 4)
        }
    }

    /// Reads until the stream ends. Each connection starts with a header; frames before one are dropped.
    private func pump(_ connection: any ViewerConnection) throws {
        var reader = FrameStreamReader()
        var packet = FramePacket()
        var haveHeader = false
        while !isStopped {
            reader.append(try connection.read())
            while let bytes = try reader.next() {
                switch FramePacketKind.of(bytes) {
                case .header:
                    let header = try FrameHeader(decoding: bytes)
                    haveHeader = true
                    mailbox.update { $0.header = header; $0.headerGeneration += 1 }
                case .frame where haveHeader:
                    try packet.decode(bytes)
                    let frame = packet
                    mailbox.update { $0.frame = frame; $0.framesReceived += 1 }
                default:
                    continue
                }
            }
        }
    }
}
