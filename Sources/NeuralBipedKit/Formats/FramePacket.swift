import Foundation

// MARK: - Viewer wire format, version 1
//
// Two packet kinds, both little-endian, both starting with a kind byte and a version byte.
//
// FrameHeader ('H'), sent once per connection and whenever the character changes:
//    0  u8  kind = 0x48            1  u8 version = 1        2  u16 reserved = 0
//    4  u32 body count B           8  u32 reward term count R
//   12  u32 command count K       16  u32 shape count S
//   20  B body names, then R reward term names: each u16 byte length + UTF-8
//       S shapes, 48 bytes each: u32 body index, u8 kind (0 capsule, 1 box, 2 sphere), 3 zero bytes,
//       f32 size xyz (capsule: radius, half length, 0; box: half extents; sphere: radius, 0, 0),
//       f32 local position xyz, f32 local orientation wxyz
//
// FramePacket ('F'), one per displayed step:
//    0  u8  kind = 0x46            1  u8 version = 1        2  u16 live course slot + 1 or zero
//    4  u32 body count B           8  u32 contact count C
//   12  u16 command count K       14  u16 reward term count R
//   16  u64 step                  24  f64 time (seconds)
//   32  f32 centre of mass xyz
//   44  B × (f32 position xyz, f32 orientation wxyz)        28 bytes each
//       C × (f32 position xyz, f32 normal force magnitude)  16 bytes each
//       K × f32 command
//       R × f32 reward term values, in the header's reward term order
//
// A packet's length is exactly what its counts imply; anything shorter or longer is rejected.

#if _endian(big)
#error("The frame wire format is little-endian and decoded by copying memory; big-endian hosts are not supported.")
#endif

/// Limits that bound a packet's size, so a corrupt count cannot make a reader allocate without end.
public enum FrameLimits {
    public static let maxBodies = 4096
    public static let maxContacts = 16384
    public static let maxCommands = 256
    public static let maxRewardTerms = 1024
    public static let maxShapes = 16384
    public static let maxNameBytes = 1024
    /// Largest packet the stream reader accepts.
    public static let maxPacketBytes = 16 << 20
}

public enum FramePacketKind: UInt8, Sendable {
    case header = 0x48
    case frame = 0x46

    /// The kind of an encoded packet, or nil if the bytes are not a known packet.
    public static func of(_ bytes: some DataProtocol) -> FramePacketKind? {
        bytes.first.flatMap(FramePacketKind.init(rawValue:))
    }
}

public enum FrameWireErrors {
    public static let truncated = BipedError("Frame packet is truncated.")
    public static let oversized = BipedError("Frame packet is longer than its counts imply.")
    public static func wrongKind(_ byte: UInt8) -> BipedError { BipedError("Not the expected frame packet kind (0x\(String(byte, radix: 16))).") }
    public static func unknownVersion(_ v: UInt8) -> BipedError {
        BipedError("Frame packet version \(v) is not supported; this build reads version \(FrameWire.version).",
                   recovery: "Update the app and the training helper together.")
    }
    public static func limit(_ what: String, _ count: Int, _ max: Int) -> BipedError {
        BipedError("Frame packet declares \(count) \(what), more than the limit of \(max).")
    }
}

public enum FrameWire {
    public static let version: UInt8 = 1
}

// MARK: - Byte cursors

/// Appends little-endian values to a byte array.
struct WireWriter {
    var bytes: [UInt8]

    init(capacity: Int) {
        bytes = []
        bytes.reserveCapacity(capacity)
    }

    mutating func u8(_ v: UInt8) { bytes.append(v) }
    mutating func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
    mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
    mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
    mutating func f32(_ v: Float) { u32(v.bitPattern) }
    mutating func f64(_ v: Double) { u64(v.bitPattern) }
    mutating func floats(_ v: [Float]) { v.withUnsafeBytes { bytes.append(contentsOf: $0) } }
    mutating func name(_ s: String) {
        let utf8 = Array(s.utf8)
        u16(UInt16(utf8.count))
        bytes.append(contentsOf: utf8)
    }
}

/// Reads little-endian values from a byte buffer with bounds checks.
struct WireReader {
    let raw: UnsafeRawBufferPointer
    var cursor = 0

    var remaining: Int { raw.count - cursor }

    mutating func need(_ n: Int) throws {
        guard n >= 0, n <= remaining else { throw FrameWireErrors.truncated }
    }

    mutating func u8() throws -> UInt8 {
        try need(1)
        defer { cursor += 1 }
        return raw[cursor]
    }

    mutating func u16() throws -> UInt16 {
        try need(2)
        defer { cursor += 2 }
        return UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: cursor, as: UInt16.self))
    }

    mutating func u32() throws -> UInt32 {
        try need(4)
        defer { cursor += 4 }
        return UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: cursor, as: UInt32.self))
    }

    mutating func u64() throws -> UInt64 {
        try need(8)
        defer { cursor += 8 }
        return UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: cursor, as: UInt64.self))
    }

    mutating func f32() throws -> Float { Float(bitPattern: try u32()) }
    mutating func f64() throws -> Double { Double(bitPattern: try u64()) }

    /// Appends `count` floats to `array`, reusing its capacity.
    mutating func floats(_ count: Int, into array: inout [Float]) throws {
        try need(count * 4)
        array.reserveCapacity(array.count + count)
        for i in 0..<count {
            array.append(Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: cursor + 4 * i, as: UInt32.self))))
        }
        cursor += count * 4
    }

    mutating func name() throws -> String {
        let n = Int(try u16())
        guard n <= FrameLimits.maxNameBytes else { throw FrameWireErrors.limit("name bytes", n, FrameLimits.maxNameBytes) }
        try need(n)
        defer { cursor += n }
        return String(decoding: UnsafeRawBufferPointer(rebasing: raw[cursor..<cursor + n]), as: UTF8.self)
    }

    func expectEnd() throws {
        guard remaining == 0 else { throw FrameWireErrors.oversized }
    }

    @discardableResult mutating func preamble(_ kind: FramePacketKind) throws -> UInt16 {
        let k = try u8()
        guard k == kind.rawValue else { throw FrameWireErrors.wrongKind(k) }
        let v = try u8()
        guard v == FrameWire.version else { throw FrameWireErrors.unknownVersion(v) }
        return try u16()
    }
}

// MARK: - FrameHeader

/// What the viewer needs once to draw frames: body names, the shapes to draw on each body, the command size and the
/// names of the reward terms whose values every frame carries.
public struct FrameHeader: Sendable, Equatable {
    public struct Shape: Sendable, Equatable {
        public enum Kind: UInt8, Sendable {
            case capsule = 0, box = 1, sphere = 2
        }

        public var bodyIndex: Int
        public var kind: Kind
        /// Capsule: radius, half length, 0. Box: half extents. Sphere: radius, 0, 0.
        public var size: SIMD3<Float>
        /// Pose in the body's frame. The capsule's axis is the local z axis.
        public var position: SIMD3<Float>
        /// Unit quaternion, w first.
        public var orientation: SIMD4<Float>

        public init(bodyIndex: Int, kind: Kind, size: SIMD3<Float>, position: SIMD3<Float> = .zero,
                    orientation: SIMD4<Float> = SIMD4(1, 0, 0, 0)) {
            self.bodyIndex = bodyIndex
            self.kind = kind
            self.size = size
            self.position = position
            self.orientation = orientation
        }
    }

    public var bodyNames: [String]
    public var rewardTermNames: [String]
    public var commandCount: Int
    public var shapes: [Shape]

    public init(bodyNames: [String], rewardTermNames: [String], commandCount: Int, shapes: [Shape]) {
        self.bodyNames = bodyNames
        self.rewardTermNames = rewardTermNames
        self.commandCount = commandCount
        self.shapes = shapes
    }

    public func encoded() throws -> [UInt8] {
        guard bodyNames.count <= FrameLimits.maxBodies else { throw FrameWireErrors.limit("bodies", bodyNames.count, FrameLimits.maxBodies) }
        guard rewardTermNames.count <= FrameLimits.maxRewardTerms else {
            throw FrameWireErrors.limit("reward terms", rewardTermNames.count, FrameLimits.maxRewardTerms)
        }
        guard (0...FrameLimits.maxCommands).contains(commandCount) else {
            throw FrameWireErrors.limit("commands", commandCount, FrameLimits.maxCommands)
        }
        guard shapes.count <= FrameLimits.maxShapes else { throw FrameWireErrors.limit("shapes", shapes.count, FrameLimits.maxShapes) }
        for name in bodyNames + rewardTermNames where name.utf8.count > FrameLimits.maxNameBytes {
            throw FrameWireErrors.limit("name bytes", name.utf8.count, FrameLimits.maxNameBytes)
        }
        for shape in shapes where !bodyNames.indices.contains(shape.bodyIndex) {
            throw BipedError("A frame header shape refers to body \(shape.bodyIndex), which does not exist.")
        }
        var w = WireWriter(capacity: 20 + 48 * shapes.count + 32 * (bodyNames.count + rewardTermNames.count))
        w.u8(FramePacketKind.header.rawValue)
        w.u8(FrameWire.version)
        w.u16(0)
        w.u32(UInt32(bodyNames.count))
        w.u32(UInt32(rewardTermNames.count))
        w.u32(UInt32(commandCount))
        w.u32(UInt32(shapes.count))
        for name in bodyNames { w.name(name) }
        for name in rewardTermNames { w.name(name) }
        for s in shapes {
            w.u32(UInt32(s.bodyIndex))
            w.u8(s.kind.rawValue)
            w.u8(0); w.u8(0); w.u8(0)
            for i in 0..<3 { w.f32(s.size[i]) }
            for i in 0..<3 { w.f32(s.position[i]) }
            for i in 0..<4 { w.f32(s.orientation[i]) }
        }
        return w.bytes
    }

    public init(decoding bytes: some ContiguousBytes) throws {
        self = try bytes.withUnsafeBytes { raw in
            var r = WireReader(raw: raw)
            try r.preamble(.header)
            let bodies = Int(try r.u32()), terms = Int(try r.u32()), commands = Int(try r.u32()), shapeCount = Int(try r.u32())
            guard bodies <= FrameLimits.maxBodies else { throw FrameWireErrors.limit("bodies", bodies, FrameLimits.maxBodies) }
            guard terms <= FrameLimits.maxRewardTerms else { throw FrameWireErrors.limit("reward terms", terms, FrameLimits.maxRewardTerms) }
            guard commands <= FrameLimits.maxCommands else { throw FrameWireErrors.limit("commands", commands, FrameLimits.maxCommands) }
            guard shapeCount <= FrameLimits.maxShapes else { throw FrameWireErrors.limit("shapes", shapeCount, FrameLimits.maxShapes) }
            // Each name takes at least its two-byte length: reject impossible counts before allocating.
            try r.need(2 * (bodies + terms) + 48 * shapeCount)
            var bodyNames: [String] = []
            bodyNames.reserveCapacity(bodies)
            for _ in 0..<bodies { bodyNames.append(try r.name()) }
            var termNames: [String] = []
            termNames.reserveCapacity(terms)
            for _ in 0..<terms { termNames.append(try r.name()) }
            var shapes: [Shape] = []
            shapes.reserveCapacity(shapeCount)
            for _ in 0..<shapeCount {
                let body = Int(try r.u32())
                let kindByte = try r.u8()
                guard let kind = Shape.Kind(rawValue: kindByte) else { throw BipedError("Unknown frame shape kind \(kindByte).") }
                _ = try r.u8(); _ = try r.u8(); _ = try r.u8()
                guard body < bodies else { throw BipedError("A frame header shape refers to body \(body), which does not exist.") }
                let size = SIMD3(try r.f32(), try r.f32(), try r.f32())
                let position = SIMD3(try r.f32(), try r.f32(), try r.f32())
                let orientation = SIMD4(try r.f32(), try r.f32(), try r.f32(), try r.f32())
                shapes.append(Shape(bodyIndex: body, kind: kind, size: size, position: position, orientation: orientation))
            }
            try r.expectEnd()
            return FrameHeader(bodyNames: bodyNames, rewardTermNames: termNames, commandCount: commands, shapes: shapes)
        }
    }
}

// MARK: - FramePacket

/// One simulation frame for the viewer. Arrays are flat: `bodyPositions[3 * b + axis]`,
/// `bodyOrientations[4 * b + (w, x, y, z)]`, `contacts[4 * c + (x, y, z, force)]`.
///
/// `decode(_:)` overwrites a packet in place and reuses its arrays' storage, so a viewer that keeps one packet and
/// decodes every frame into it does not allocate once the arrays have grown to size.
public struct FramePacket: Sendable, Equatable {
    public static let fixedBytes = 44

    /// The optional mixed-training course in the formerly reserved word. Old
    /// readers ignore this word. Single-world runs and recordings keep zero.
    public var liveCourseSlot: Int?
    public var step: UInt64
    public var time: Double
    public var centerOfMass: SIMD3<Float>
    public var bodyPositions: [Float]
    public var bodyOrientations: [Float]
    public var contacts: [Float]
    public var command: [Float]
    public var rewardTerms: [Float]

    public init(step: UInt64 = 0, time: Double = 0, centerOfMass: SIMD3<Float> = .zero, bodyPositions: [Float] = [],
                bodyOrientations: [Float] = [], contacts: [Float] = [], command: [Float] = [], rewardTerms: [Float] = []) {
        self.step = step
        self.time = time
        self.centerOfMass = centerOfMass
        self.bodyPositions = bodyPositions
        self.bodyOrientations = bodyOrientations
        self.contacts = contacts
        self.command = command
        self.rewardTerms = rewardTerms
    }

    public var bodyCount: Int { bodyPositions.count / 3 }
    public var contactCount: Int { contacts.count / 4 }

    /// The encoded size of a packet with these counts.
    public static func byteCount(bodies: Int, contacts: Int, commands: Int, rewardTerms: Int) -> Int {
        fixedBytes + 28 * bodies + 16 * contacts + 4 * (commands + rewardTerms)
    }

    public func encoded() throws -> [UInt8] {
        var out: [UInt8] = []
        try encode(into: &out)
        return out
    }

    /// Replaces the contents of `out` with this packet's bytes, reusing its storage.
    public func encode(into out: inout [UInt8]) throws {
        let bodies = bodyCount, contactsCount = contactCount
        guard bodyPositions.count == 3 * bodies, bodyOrientations.count == 4 * bodies else {
            throw BipedError("Frame body arrays disagree: \(bodyPositions.count) position and \(bodyOrientations.count) orientation values.")
        }
        guard contacts.count % 4 == 0 else { throw BipedError("Frame contacts must be four values each.") }
        guard bodies <= FrameLimits.maxBodies else { throw FrameWireErrors.limit("bodies", bodies, FrameLimits.maxBodies) }
        guard contactsCount <= FrameLimits.maxContacts else { throw FrameWireErrors.limit("contacts", contactsCount, FrameLimits.maxContacts) }
        guard command.count <= FrameLimits.maxCommands else { throw FrameWireErrors.limit("commands", command.count, FrameLimits.maxCommands) }
        guard rewardTerms.count <= FrameLimits.maxRewardTerms else {
            throw FrameWireErrors.limit("reward terms", rewardTerms.count, FrameLimits.maxRewardTerms)
        }
        var w = WireWriter(capacity: 0)
        swap(&w.bytes, &out)
        w.bytes.removeAll(keepingCapacity: true)
        w.bytes.reserveCapacity(Self.byteCount(bodies: bodies, contacts: contactsCount, commands: command.count, rewardTerms: rewardTerms.count))
        w.u8(FramePacketKind.frame.rawValue)
        w.u8(FrameWire.version)
        if let slot = liveCourseSlot {
            guard BipedEnvironmentConfiguration.Terrain.trainingOrder.indices.contains(slot) else {
                throw BipedError("Unknown preview course.")
            }
            w.u16(UInt16(slot + 1))
        } else {
            w.u16(0)
        }
        w.u32(UInt32(bodies))
        w.u32(UInt32(contactsCount))
        w.u16(UInt16(command.count))
        w.u16(UInt16(rewardTerms.count))
        w.u64(step)
        w.f64(time)
        w.f32(centerOfMass.x); w.f32(centerOfMass.y); w.f32(centerOfMass.z)
        for b in 0..<bodies {
            w.f32(bodyPositions[3 * b]); w.f32(bodyPositions[3 * b + 1]); w.f32(bodyPositions[3 * b + 2])
            w.f32(bodyOrientations[4 * b]); w.f32(bodyOrientations[4 * b + 1])
            w.f32(bodyOrientations[4 * b + 2]); w.f32(bodyOrientations[4 * b + 3])
        }
        w.floats(contacts)
        w.floats(command)
        w.floats(rewardTerms)
        swap(&w.bytes, &out)
    }

    /// Decodes a packet.
    public init(decoding bytes: some ContiguousBytes) throws {
        self.init()
        try decode(bytes)
    }

    /// Overwrites this packet with the decoded bytes, reusing array storage. On error the packet's contents are
    /// unspecified.
    public mutating func decode(_ bytes: some ContiguousBytes) throws {
        try bytes.withUnsafeBytes { raw in
            var r = WireReader(raw: raw)
            let slot = Int(try r.preamble(.frame)) - 1
            guard slot < BipedEnvironmentConfiguration.Terrain.trainingOrder.count else {
                throw BipedError("Unknown preview course.")
            }
            liveCourseSlot = slot >= 0 ? slot : nil
            let bodies = Int(try r.u32()), contactsCount = Int(try r.u32())
            let commands = Int(try r.u16()), terms = Int(try r.u16())
            guard bodies <= FrameLimits.maxBodies else { throw FrameWireErrors.limit("bodies", bodies, FrameLimits.maxBodies) }
            guard contactsCount <= FrameLimits.maxContacts else { throw FrameWireErrors.limit("contacts", contactsCount, FrameLimits.maxContacts) }
            guard commands <= FrameLimits.maxCommands else { throw FrameWireErrors.limit("commands", commands, FrameLimits.maxCommands) }
            guard terms <= FrameLimits.maxRewardTerms else { throw FrameWireErrors.limit("reward terms", terms, FrameLimits.maxRewardTerms) }
            let expected = Self.byteCount(bodies: bodies, contacts: contactsCount, commands: commands, rewardTerms: terms)
            guard raw.count >= expected else { throw FrameWireErrors.truncated }
            guard raw.count == expected else { throw FrameWireErrors.oversized }
            step = try r.u64()
            time = try r.f64()
            centerOfMass = SIMD3(try r.f32(), try r.f32(), try r.f32())
            bodyPositions.removeAll(keepingCapacity: true)
            bodyOrientations.removeAll(keepingCapacity: true)
            bodyPositions.reserveCapacity(3 * bodies)
            bodyOrientations.reserveCapacity(4 * bodies)
            for _ in 0..<bodies {
                bodyPositions.append(try r.f32()); bodyPositions.append(try r.f32()); bodyPositions.append(try r.f32())
                bodyOrientations.append(try r.f32()); bodyOrientations.append(try r.f32())
                bodyOrientations.append(try r.f32()); bodyOrientations.append(try r.f32())
            }
            contacts.removeAll(keepingCapacity: true)
            try r.floats(4 * contactsCount, into: &contacts)
            command.removeAll(keepingCapacity: true)
            try r.floats(commands, into: &command)
            rewardTerms.removeAll(keepingCapacity: true)
            try r.floats(terms, into: &rewardTerms)
            try r.expectEnd()
        }
    }
}
