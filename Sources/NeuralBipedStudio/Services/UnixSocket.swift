import Foundation
import Synchronization

/// Why a socket operation failed.
enum SocketError: Error, Equatable, Sendable {
    /// Nothing is listening at the path (no file, or the listener is gone).
    case notListening(String)
    case pathTooLong
    case timedOut
    /// The other end closed the connection.
    case closed
    case system(String)
}

/// A connected Unix stream socket with blocking reads and writes bounded by a timeout. Call from one thread (or
/// serial queue) at a time; never from the main thread.
final class UnixSocket: @unchecked Sendable {
    private let descriptor: Int32
    private let isClosed = Mutex(false)
    private var pending = Data()

    private init(descriptor: Int32) { self.descriptor = descriptor }

    deinit { close() }

    /// Connects to the socket at `path`. `timeout` bounds every later read and write.
    static func connect(to path: String, timeout: TimeInterval = 5) throws(SocketError) -> UnixSocket {
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let capacity = MemoryLayout.size(ofValue: address.sun_path)
        let bytes = Array(path.utf8)
        guard bytes.count < capacity else { throw .pathTooLong }
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.copyBytes(from: bytes)
            raw[bytes.count] = 0
        }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw .system(String(cString: strerror(errno))) }
        var noSigPipe: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
        var tv = timeval(tv_sec: Int(timeout), tv_usec: Int32((timeout - floor(timeout)) * 1_000_000))
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        let result = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard result == 0 else {
            let code = errno
            Darwin.close(fd)
            if code == ENOENT || code == ECONNREFUSED { throw .notListening(path) }
            throw .system(String(cString: strerror(code)))
        }
        return UnixSocket(descriptor: fd)
    }

    func write(_ data: Data) throws(SocketError) {
        var sent = 0
        while sent < data.count {
            let n = data.withUnsafeBytes { raw in Darwin.write(descriptor, raw.baseAddress?.advanced(by: sent), data.count - sent) }
            if n < 0 {
                if errno == EINTR { continue }
                throw errno == EAGAIN || errno == EWOULDBLOCK ? .timedOut : (errno == EPIPE ? .closed : .system(String(cString: strerror(errno))))
            }
            sent += n
        }
    }

    /// Up to `maximum` bytes as they arrive. Throws `.closed` at end of stream.
    func read(maximum: Int = 64 * 1024) throws(SocketError) -> Data {
        if !pending.isEmpty {
            defer { pending.removeAll() }
            return pending
        }
        var buffer = [UInt8](repeating: 0, count: maximum)
        while true {
            let n = Darwin.read(descriptor, &buffer, maximum)
            if n > 0 { return Data(buffer[0..<n]) }
            if n == 0 { throw .closed }
            if errno == EINTR { continue }
            throw errno == EAGAIN || errno == EWOULDBLOCK ? .timedOut : .system(String(cString: strerror(errno)))
        }
    }

    /// The next line (without its newline).
    func readLine() throws(SocketError) -> Data {
        while true {
            if let newline = pending.firstIndex(of: 0x0A) {
                let line = pending[pending.startIndex..<newline]
                pending = Data(pending[pending.index(after: newline)...])
                return Data(line)
            }
            var buffer = [UInt8](repeating: 0, count: 4096)
            let n = Darwin.read(descriptor, &buffer, buffer.count)
            if n > 0 { pending.append(contentsOf: buffer[0..<n]); continue }
            if n == 0 { throw .closed }
            if errno == EINTR { continue }
            throw errno == EAGAIN || errno == EWOULDBLOCK ? .timedOut : .system(String(cString: strerror(errno)))
        }
    }

    /// Wakes a read blocked on another thread (it returns `.closed`) without releasing the descriptor.
    func interrupt() {
        isClosed.withLock { closed in if !closed { shutdown(descriptor, SHUT_RDWR) } }
    }

    /// Closes the socket. Safe to call more than once.
    func close() {
        isClosed.withLock { closed in
            guard !closed else { return }
            closed = true
            shutdown(descriptor, SHUT_RDWR)
            Darwin.close(descriptor)
        }
    }
}
