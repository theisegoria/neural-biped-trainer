import Darwin
import Foundation
import Synchronization

/// Serves `RunLayout.viewerSocket(for:)`: every client first receives the `FrameHeader`, then `FramePacket`s, each
/// length-prefixed as in `FrameStream`. Frames are offered at most `maximumRate` times a second; a client that has
/// not finished the frame it is receiving gets only the newest one after it, never a backlog.
public final class ViewerServer: Sendable {
    public let url: URL
    public let maximumRate: Double
    private let listener: Int32
    private let header: [UInt8]
    private let state = Mutex(State())
    private let stopping = Atomic<Bool>(false)
    private let finished = DispatchSemaphore(value: 0)

    private struct Client {
        var fd: Int32
        /// The packet being sent, and how much of it has gone.
        var inFlight: [UInt8]
        var offset = 0
        /// The newest packet waiting behind it.
        var queued: [UInt8]?
    }

    private struct State {
        var clients: [Client] = []
        var latest: [UInt8]?
        var lastPublished: ContinuousClock.Instant?
        var published = 0
    }

    /// Listens on `url` (a stale socket file there is removed) and starts serving `header` to every client.
    public init(url: URL, header: FrameHeader, maximumRate: Double = 60) throws {
        try UnixSocket.prepareDirectory(url.deletingLastPathComponent())
        self.url = url
        self.maximumRate = maximumRate
        self.header = try FrameStream.framed(header.encoded())
        listener = try UnixSocket.listen(at: url)
        let thread = Thread { [self] in serve() }
        thread.name = "nbs.viewer"
        thread.start()
    }

    /// Connected clients.
    public var clientCount: Int { state.withLock { $0.clients.count } }

    /// Frames published so far.
    public var publishedCount: Int { state.withLock { $0.published } }

    /// Whether a frame published now would be sent: there is a client and the rate allows it.
    public func wantsFrame(at now: ContinuousClock.Instant = .now) -> Bool {
        state.withLock { s in
            guard !s.clients.isEmpty else { return false }
            guard let last = s.lastPublished else { return true }
            return now - last >= .seconds(1 / maximumRate)
        }
    }

    /// Offers a frame to every client (newest wins).
    public func publish(_ packet: FramePacket) throws {
        let framed = try FrameStream.framed(packet.encoded())
        state.withLock { s in
            s.latest = framed
            s.lastPublished = .now
            s.published += 1
            for i in s.clients.indices {
                if s.clients[i].offset >= s.clients[i].inFlight.count {
                    s.clients[i].inFlight = framed
                    s.clients[i].offset = 0
                } else {
                    s.clients[i].queued = framed
                }
            }
        }
    }

    /// Stops serving, disconnects clients and removes the socket file. Call once.
    public func stop() {
        guard !stopping.exchange(true, ordering: .acquiringAndReleasing) else { return }
        finished.wait()
        close(listener)
        unlink(url.path)
    }

    private func serve() {
        while !stopping.load(ordering: .acquiring) {
            var fds = state.withLock { s in
                [pollfd(fd: listener, events: Int16(POLLIN), revents: 0)] + s.clients.map {
                    pollfd(fd: $0.fd, events: Int16(POLLIN) | ($0.offset < $0.inFlight.count ? Int16(POLLOUT) : 0), revents: 0)
                }
            }
            _ = poll(&fds, nfds_t(fds.count), 8)
            state.withLock { s in
                // Clients are only added and removed here, so the poll array still lines up with them.
                for i in s.clients.indices.reversed() {
                    let events = fds[i + 1].revents
                    var alive = true
                    if events & Int16(POLLIN | POLLHUP | POLLERR) != 0 {
                        // Clients send nothing; reading tells a closed connection from stray input.
                        alive = UnixSocket.readAvailable(s.clients[i].fd) != nil
                    }
                    while alive, s.clients[i].offset < s.clients[i].inFlight.count {
                        guard let next = UnixSocket.writeSome(s.clients[i].fd, s.clients[i].inFlight, from: s.clients[i].offset) else {
                            alive = false
                            break
                        }
                        if next == s.clients[i].offset { break }
                        s.clients[i].offset = next
                        if next == s.clients[i].inFlight.count, let queued = s.clients[i].queued {
                            s.clients[i].inFlight = queued
                            s.clients[i].offset = 0
                            s.clients[i].queued = nil
                        }
                    }
                    if !alive {
                        close(s.clients[i].fd)
                        s.clients.remove(at: i)
                    }
                }
                if fds[0].revents != 0 {
                    while let fd = UnixSocket.accept(listener) {
                        s.clients.append(Client(fd: fd, inFlight: header, queued: s.latest))
                    }
                }
            }
        }
        state.withLock { s in
            for client in s.clients { close(client.fd) }
            s.clients.removeAll()
        }
        finished.signal()
    }
}
