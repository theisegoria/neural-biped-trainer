import Darwin
import Foundation
import Synchronization

/// Serves `RunLayout.controlSocket(for:)`: each client sends `RunControlCommand`s as lines of JSON and reads one
/// `RunControlReply` line per command. Several clients may be connected; commands are handled in arrival order on
/// the server's own thread.
public final class ControlServer: Sendable {
    public let url: URL
    private let listener: Int32
    private let handler: @Sendable (RunControlCommand) -> RunControlReply
    private let stopping = Atomic<Bool>(false)
    private let finished = DispatchSemaphore(value: 0)
    /// The longest command line accepted; a client sending more is disconnected.
    static let maximumLineBytes = 64 << 10

    /// Listens on `url` (a stale socket file there is removed) and starts serving.
    public init(url: URL, handler: @escaping @Sendable (RunControlCommand) -> RunControlReply) throws {
        try UnixSocket.prepareDirectory(url.deletingLastPathComponent())
        self.url = url
        self.handler = handler
        listener = try UnixSocket.listen(at: url)
        let thread = Thread { [self] in serve() }
        thread.name = "nbs.control"
        thread.start()
    }

    /// Stops serving, disconnects clients and removes the socket file. Call once.
    public func stop() {
        guard !stopping.exchange(true, ordering: .acquiringAndReleasing) else { return }
        finished.wait()
        close(listener)
        unlink(url.path)
    }

    private func serve() {
        var clients: [(fd: Int32, buffer: [UInt8])] = []
        let decoder = FormatsJSON.decoder()
        let encoder = FormatsJSON.compactEncoder()
        while !stopping.load(ordering: .acquiring) {
            var fds = [pollfd(fd: listener, events: Int16(POLLIN), revents: 0)]
                + clients.map { pollfd(fd: $0.fd, events: Int16(POLLIN), revents: 0) }
            guard poll(&fds, nfds_t(fds.count), 50) > 0 else { continue }
            for index in clients.indices.reversed() where fds[index + 1].revents != 0 {
                guard let bytes = UnixSocket.readAvailable(clients[index].fd) else {
                    close(clients[index].fd)
                    clients.remove(at: index)
                    continue
                }
                clients[index].buffer += bytes
                var open = true
                while open, let newline = clients[index].buffer.firstIndex(of: 0x0A) {
                    let line = Data(clients[index].buffer[..<newline])
                    clients[index].buffer.removeSubrange(...newline)
                    let reply: RunControlReply
                    do {
                        reply = handler(try decoder.decode(RunControlCommand.self, from: line))
                    } catch {
                        reply = RunControlReply(accepted: false, message: "Not a run control command: \(error.localizedDescription)")
                    }
                    var data = (try? encoder.encode(reply)) ?? Data(#"{"accepted":false}"#.utf8)
                    data.append(0x0A)
                    open = Self.send(Array(data), to: clients[index].fd)
                }
                if !open || clients[index].buffer.count > Self.maximumLineBytes {
                    close(clients[index].fd)
                    clients.remove(at: index)
                }
            }
            if fds[0].revents != 0 {
                while let fd = UnixSocket.accept(listener) { clients.append((fd, [])) }
            }
        }
        for client in clients { close(client.fd) }
        finished.signal()
    }

    /// Sends a whole reply, waiting up to a second for a slow reader.
    private static func send(_ bytes: [UInt8], to fd: Int32) -> Bool {
        var offset = 0
        let deadline = ContinuousClock.now + .seconds(1)
        while offset < bytes.count {
            guard let next = UnixSocket.writeSome(fd, bytes, from: offset), ContinuousClock.now < deadline else { return false }
            if next == offset {
                var p = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                _ = poll(&p, 1, 50)
            }
            offset = next
        }
        return true
    }
}
