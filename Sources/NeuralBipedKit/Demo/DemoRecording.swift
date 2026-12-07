import Foundation

/// Builds `recording.nbframes` for demo runs: the scripted gait's `FrameHeader` followed by its `FramePacket`s, each
/// length-prefixed as a `FrameStream`, the way the training helper records evaluation rollouts.
public enum DemoRecording {
    /// Frames per second of a recording.
    public static let frameRate = 60.0

    /// The packets of a recording: `duration` seconds at 60 fps, with one episode reset at `resetTime` seconds. At the
    /// reset the figure is teleported back near the origin and the packet's step and time start again from zero, as
    /// a new episode's do. Parameters vary slightly with `seed`.
    public static func packets(seed: UInt64, duration: Double = 10, resetTime: Double = 6) throws -> (FrameHeader, [FramePacket]) {
        var generator = SeededGenerator(seed: seed ^ 0x6A17)
        var parameters = ScriptedGait.Parameters()
        parameters.hipSwing += Double.random(in: -0.02...0.02, using: &generator)
        parameters.armSwing += Double.random(in: -0.05...0.05, using: &generator)
        parameters.speed += Double.random(in: -0.05...0.05, using: &generator)
        let gait = try ScriptedGait(parameters: parameters)
        let frameCount = Int((duration * frameRate).rounded())
        let resetFrame = Int((resetTime * frameRate).rounded())
        var packets: [FramePacket] = []
        packets.reserveCapacity(frameCount)
        for i in 0..<frameCount {
            if i < resetFrame || resetFrame <= 0 {
                packets.append(gait.frame(time: Double(i) / frameRate, step: UInt64(i)))
            } else {
                let local = i - resetFrame
                packets.append(gait.frame(time: Double(local) / frameRate, step: UInt64(local), origin: SIMD2(0.4, 0.2)))
            }
        }
        return (gait.header, packets)
    }

    /// The encoded file: framed header, then framed packets.
    public static func encoded(header: FrameHeader, packets: [FramePacket]) throws -> Data {
        var bytes: [UInt8] = []
        try FrameStream.append(header.encoded(), to: &bytes)
        var scratch: [UInt8] = []
        for packet in packets {
            try packet.encode(into: &scratch)
            try FrameStream.append(scratch, to: &bytes)
        }
        return Data(bytes)
    }

    /// Writes a recording for `seed` to `url`, atomically. Returns the number of frames written.
    @discardableResult
    public static func write(to url: URL, seed: UInt64, duration: Double = 10) throws -> Int {
        let (header, packets) = try packets(seed: seed, duration: duration, resetTime: duration * 0.6)
        try FormatsJSON.writeAtomically(encoded(header: header, packets: packets), to: url)
        return packets.count
    }

    /// Reads a recording file back: its header and frames. Throws if the first packet is not a header or any later
    /// packet is not a frame.
    public static func read(_ url: URL) throws -> (FrameHeader, [FramePacket]) {
        let data = try Data(contentsOf: url)
        var reader = FrameStreamReader()
        reader.append(data)
        guard let first = try reader.next(), FramePacketKind.of(first) == .header else {
            throw BipedError("\(url.lastPathComponent) does not start with a frame header.")
        }
        let header = try FrameHeader(decoding: first)
        var packets: [FramePacket] = []
        while let next = try reader.next() {
            guard FramePacketKind.of(next) == .frame else { throw BipedError("\(url.lastPathComponent) has a second header.") }
            packets.append(try FramePacket(decoding: next))
        }
        guard reader.bufferedByteCount == 0 else { throw BipedError("\(url.lastPathComponent) ends with a partial packet.") }
        return (header, packets)
    }
}
