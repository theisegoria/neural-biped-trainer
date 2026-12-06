import Foundation

/// Length-prefixed framing for a byte stream (a socket or pipe): each packet travels as a little-endian `UInt32`
/// byte count followed by the packet.
public enum FrameStream {
    /// Appends `packet` with its length prefix to `out`.
    public static func append(_ packet: [UInt8], to out: inout [UInt8]) throws {
        guard packet.count <= FrameLimits.maxPacketBytes else {
            throw BipedError("A \(packet.count)-byte packet is larger than the stream limit of \(FrameLimits.maxPacketBytes) bytes.")
        }
        withUnsafeBytes(of: UInt32(packet.count).littleEndian) { out.append(contentsOf: $0) }
        out.append(contentsOf: packet)
    }

    public static func framed(_ packet: [UInt8]) throws -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(packet.count + 4)
        try append(packet, to: &out)
        return out
    }
}

/// Reassembles length-prefixed packets from reads of any size: feed it whatever the transport delivered, then take
/// complete packets until it returns nil.
public struct FrameStreamReader: Sendable {
    private var buffer: [UInt8] = []
    private var start = 0

    public init() {}

    /// Bytes received but not yet returned as a packet.
    public var bufferedByteCount: Int { buffer.count - start }

    public mutating func append(_ bytes: some Sequence<UInt8>) {
        // Drop consumed bytes before growing, so the buffer stays about one packet long.
        if start > 0, start >= buffer.count / 2 {
            buffer.removeSubrange(0..<start)
            start = 0
        }
        buffer.append(contentsOf: bytes)
    }

    /// The next complete packet, or nil if more bytes are needed. Throws if a length prefix exceeds
    /// `FrameLimits.maxPacketBytes`; the stream cannot be resynchronised after that and should be closed.
    public mutating func next() throws -> [UInt8]? {
        guard bufferedByteCount >= 4 else { return nil }
        let length = Int(UInt32(buffer[start]) | UInt32(buffer[start + 1]) << 8 | UInt32(buffer[start + 2]) << 16
                         | UInt32(buffer[start + 3]) << 24)
        guard length <= FrameLimits.maxPacketBytes else {
            throw BipedError("The frame stream announced a \(length)-byte packet, more than the limit of \(FrameLimits.maxPacketBytes).",
                             recovery: "The connection is out of step; reconnect.")
        }
        guard bufferedByteCount >= 4 + length else { return nil }
        let packet = Array(buffer[(start + 4)..<(start + 4 + length)])
        start += 4 + length
        if start == buffer.count {
            buffer.removeAll(keepingCapacity: true)
            start = 0
        }
        return packet
    }
}
