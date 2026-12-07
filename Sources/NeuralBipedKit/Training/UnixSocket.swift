import Darwin
import Foundation

/// Small POSIX helpers for the run's Unix stream sockets.
enum UnixSocket {
    /// Creates the socket directory with user-only permissions (tightening it if it exists).
    static func prepareDirectory(_ directory: URL) throws {
        let path = directory.path
        if mkdir(path, 0o700) != 0 && errno != EEXIST {
            throw BipedError("Could not create the socket folder \(path): \(String(cString: strerror(errno))).")
        }
        var info = stat()
        guard lstat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFDIR, info.st_uid == getuid() else {
            throw BipedError("The socket folder \(path) is not a folder owned by this user.",
                             recovery: "Remove it and start again.")
        }
        guard chmod(path, 0o700) == 0 else {
            throw BipedError("Could not restrict the socket folder \(path): \(String(cString: strerror(errno))).")
        }
    }

    /// Binds and listens on `url`, removing a stale socket file first. The descriptor is non-blocking.
    static func listen(at url: URL) throws -> Int32 {
        let path = url.path
        unlink(path)
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw BipedError("Could not create a socket: \(String(cString: strerror(errno))).") }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        let capacity = MemoryLayout.size(ofValue: address.sun_path)
        guard bytes.count < capacity else {
            close(fd)
            throw BipedError("The socket path \(path) is longer than \(capacity - 1) bytes.")
        }
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.copyBytes(from: bytes)
            raw[bytes.count] = 0
        }
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard bound == 0, Darwin.listen(fd, 16) == 0 else {
            let message = String(cString: strerror(errno))
            close(fd)
            throw BipedError("Could not listen on \(path): \(message).")
        }
        chmod(path, 0o600)
        setNonBlocking(fd)
        return fd
    }

    /// Connects to the socket at `url` (blocking descriptor). For clients and tests.
    static func connect(to url: URL) throws -> Int32 {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw BipedError("Could not create a socket: \(String(cString: strerror(errno))).") }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(url.path.utf8)
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.copyBytes(from: bytes.prefix(raw.count - 1))
            raw[min(bytes.count, raw.count - 1)] = 0
        }
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        let connected = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard connected == 0 else {
            let message = String(cString: strerror(errno))
            close(fd)
            throw BipedError("Could not connect to \(url.path): \(message).")
        }
        noSigPipe(fd)
        return fd
    }

    /// Accepts one pending client as a non-blocking descriptor that never raises SIGPIPE, or returns nil.
    static func accept(_ listener: Int32) -> Int32? {
        let fd = Darwin.accept(listener, nil, nil)
        guard fd >= 0 else { return nil }
        setNonBlocking(fd)
        noSigPipe(fd)
        return fd
    }

    static func setNonBlocking(_ fd: Int32) {
        let flags = fcntl(fd, F_GETFL)
        _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
    }

    static func noSigPipe(_ fd: Int32) {
        var on: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
    }

    /// Writes as much of `bytes[offset...]` as the descriptor takes now. Returns the new offset, or nil if the peer
    /// is gone.
    static func writeSome(_ fd: Int32, _ bytes: [UInt8], from offset: Int) -> Int? {
        guard offset < bytes.count else { return offset }
        let written = bytes.withUnsafeBytes { raw -> Int in
            guard let base = raw.baseAddress else { return 0 }
            return Darwin.write(fd, base + offset, raw.count - offset)
        }
        if written >= 0 { return offset + written }
        return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? offset : nil
    }

    /// Reads what is available. Returns nil when the peer closed or failed, an empty array when nothing is pending.
    static func readAvailable(_ fd: Int32) -> [UInt8]? {
        var buffer = [UInt8](repeating: 0, count: 4096)
        let count = buffer.withUnsafeMutableBytes { Darwin.read(fd, $0.baseAddress, $0.count) }
        if count > 0 { return Array(buffer.prefix(count)) }
        if count == 0 { return nil }
        return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? [] : nil
    }
}
