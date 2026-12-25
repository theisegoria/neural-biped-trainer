import Foundation

// MARK: - .nbarchive container
//
// Byte layout, all integers little-endian:
//
//   0  "NBTA"                    magic
//   4  UInt32 version            (1)
//   8  UInt64 table bytes        T
//  16  UInt64 header bytes       H
//  24  UInt64 data bytes         D
//  32  table JSON                sorted keys: tensor names, types, shapes, offsets; string attributes
//      header JSON               the caller's Codable header, sorted keys
//      zero padding              to a multiple of 16
//      data section              each tensor starts at a multiple of 16 (relative to the file), zero padded
//      UInt64 checksum           FNV-1a 64 over every byte before it
//
// Tensors are stored in name order, so the same contents always give the same file, whatever order they were added in.

#if _endian(big)
#error("TensorArchive stores little-endian values by copying memory; big-endian hosts are not supported.")
#endif

/// A deterministic binary container for model files and checkpoints: a caller-defined JSON header, string
/// attributes, and named Float32 / Float64 / Int64 tensors with shapes. Reading is strict: a truncated, altered or
/// unknown file is rejected with a specific error, never half-read.
public struct TensorArchive: Sendable, Equatable {
    public static let magic: [UInt8] = Array("NBTA".utf8)
    public static let version: UInt32 = 1
    /// Every tensor starts on this boundary in the file, so a reader can map it in place.
    public static let alignment = 16
    static let prefixBytes = 32

    public enum DataType: String, Codable, Sendable {
        case float32, float64, int64

        var byteWidth: Int { self == .float32 ? 4 : 8 }
    }

    /// Tensor values, by element type.
    public enum Values: Sendable, Equatable {
        case float32([Float])
        case float64([Double])
        case int64([Int64])

        public var dataType: DataType {
            switch self {
            case .float32: .float32
            case .float64: .float64
            case .int64: .int64
            }
        }

        public var count: Int {
            switch self {
            case .float32(let v): v.count
            case .float64(let v): v.count
            case .int64(let v): v.count
            }
        }
    }

    public struct Tensor: Sendable, Equatable {
        public var shape: [Int]
        public var values: Values
    }

    /// The errors a read can fail with. Each is a `BipedError`, so it can be shown as written.
    public enum Errors {
        public static let notAnArchive = BipedError("This file is not a Neural Biped archive.",
                                                    recovery: "Choose a .nbpolicy or checkpoint file written by Neural Biped Studio.")
        public static let truncated = BipedError("The archive is truncated.",
                                                 recovery: "The file was cut short, perhaps by an interrupted copy; use another copy.")
        public static let badChecksum = BipedError("The archive's checksum does not match its contents.",
                                                   recovery: "The file is damaged; use another copy.")
        public static let trailingBytes = BipedError("The archive has unexpected bytes after its end.",
                                                     recovery: "The file is damaged; use another copy.")
        public static func unknownVersion(_ v: UInt32) -> BipedError {
            BipedError("The archive has format version \(v); this build reads version \(TensorArchive.version).",
                       recovery: "Open it with the version of Neural Biped Studio that wrote it.")
        }
        public static func malformedTable(_ detail: String) -> BipedError {
            BipedError("The archive's tensor table is invalid: \(detail).", recovery: "The file is damaged; use another copy.")
        }
        public static func missingTensor(_ name: String) -> BipedError {
            BipedError("The archive has no tensor named \"\(name)\".")
        }
        public static func missingAttribute(_ name: String) -> BipedError {
            BipedError("The archive has no attribute named \"\(name)\".")
        }
        public static func shapeMismatch(_ name: String, expected: [Int], found: [Int]) -> BipedError {
            BipedError("Tensor \"\(name)\" has shape \(found), expected \(expected).")
        }
        public static func typeMismatch(_ name: String, expected: DataType, found: DataType) -> BipedError {
            BipedError("Tensor \"\(name)\" holds \(found.rawValue) values, expected \(expected.rawValue).")
        }
    }

    /// The caller's header as canonical (sorted-key) JSON.
    public private(set) var headerJSON: Data
    /// Small string values stored beside the tensors (activation names, layer counts).
    public var attributes: [String: String] = [:]
    public private(set) var tensors: [String: Tensor] = [:]

    /// An archive with `header` encoded as sorted-key JSON.
    public init<Header: Encodable>(header: Header) throws {
        headerJSON = try FormatsJSON.compactEncoder().encode(header)
    }

    /// Decodes the caller's header.
    public func header<Header: Decodable>(as type: Header.Type) throws -> Header {
        do { return try FormatsJSON.decoder().decode(type, from: headerJSON) } catch {
            throw BipedError("The archive's header does not match \(type): \(error.localizedDescription)")
        }
    }

    public mutating func setHeader<Header: Encodable>(_ header: Header) throws {
        headerJSON = try FormatsJSON.compactEncoder().encode(header)
    }

    // MARK: Storing

    /// Stores a tensor, replacing any of the same name. `shape` must multiply out to the number of values; an empty
    /// shape is a scalar holding one value.
    public mutating func set(_ name: String, _ values: Values, shape: [Int]) throws {
        guard !name.isEmpty else { throw BipedError("A tensor needs a name.") }
        guard shape.allSatisfy({ $0 >= 0 }), shape.reduce(1, *) == values.count else {
            throw BipedError("Tensor \"\(name)\": shape \(shape) does not hold \(values.count) values.")
        }
        tensors[name] = Tensor(shape: shape, values: values)
    }

    public mutating func set(_ name: String, floats: [Float], shape: [Int]? = nil) throws {
        try set(name, .float32(floats), shape: shape ?? [floats.count])
    }

    public mutating func set(_ name: String, doubles: [Double], shape: [Int]? = nil) throws {
        try set(name, .float64(doubles), shape: shape ?? [doubles.count])
    }

    public mutating func set(_ name: String, ints: [Int64], shape: [Int]? = nil) throws {
        try set(name, .int64(ints), shape: shape ?? [ints.count])
    }

    // MARK: Loading

    public func tensor(_ name: String) throws -> Tensor {
        guard let t = tensors[name] else { throw Errors.missingTensor(name) }
        return t
    }

    private func checked(_ name: String, _ type: DataType, _ shape: [Int]?) throws -> Tensor {
        let t = try tensor(name)
        guard t.values.dataType == type else { throw Errors.typeMismatch(name, expected: type, found: t.values.dataType) }
        if let shape, shape != t.shape { throw Errors.shapeMismatch(name, expected: shape, found: t.shape) }
        return t
    }

    /// The Float32 values of `name`; if `shape` is given, the stored shape must equal it.
    public func floats(_ name: String, shape: [Int]? = nil) throws -> [Float] {
        guard case .float32(let v) = try checked(name, .float32, shape).values else { return [] }
        return v
    }

    public func doubles(_ name: String, shape: [Int]? = nil) throws -> [Double] {
        guard case .float64(let v) = try checked(name, .float64, shape).values else { return [] }
        return v
    }

    public func ints(_ name: String, shape: [Int]? = nil) throws -> [Int64] {
        guard case .int64(let v) = try checked(name, .int64, shape).values else { return [] }
        return v
    }

    public func attribute(_ name: String) throws -> String {
        guard let v = attributes[name] else { throw Errors.missingAttribute(name) }
        return v
    }

    // MARK: Encoding

    struct TableEntry: Codable, Equatable {
        var name: String
        var type: DataType
        var shape: [Int]
        /// Byte offset from the start of the data section.
        var offset: Int
        var bytes: Int
    }

    struct Table: Codable, Equatable {
        var attributes: [String: String]
        var tensors: [TableEntry]
    }

    static func padding(_ n: Int) -> Int { (alignment - n % alignment) % alignment }

    /// The file's bytes. The same archive always encodes to the same bytes.
    public func encoded() throws -> Data {
        var entries: [TableEntry] = []
        var dataBytes = 0
        for name in tensors.keys.sorted() {
            guard let t = tensors[name] else { continue }
            let bytes = t.values.count * t.values.dataType.byteWidth
            entries.append(TableEntry(name: name, type: t.values.dataType, shape: t.shape, offset: dataBytes, bytes: bytes))
            dataBytes += bytes + Self.padding(bytes)
        }
        let table = try FormatsJSON.compactEncoder().encode(Table(attributes: attributes, tensors: entries))
        let headerEnd = Self.prefixBytes + table.count + headerJSON.count
        let dataStart = headerEnd + Self.padding(headerEnd)

        var data = Data(capacity: dataStart + dataBytes + 8)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        data.append(contentsOf: Self.magic)
        u32(Self.version)
        u64(UInt64(table.count))
        u64(UInt64(headerJSON.count))
        u64(UInt64(dataBytes))
        data.append(table)
        data.append(headerJSON)
        data.append(Data(count: dataStart - headerEnd))
        for entry in entries {
            guard let t = tensors[entry.name] else { continue }
            switch t.values {
            case .float32(let v): v.withUnsafeBytes { data.append(contentsOf: $0) }
            case .float64(let v): v.withUnsafeBytes { data.append(contentsOf: $0) }
            case .int64(let v): v.withUnsafeBytes { data.append(contentsOf: $0) }
            }
            data.append(Data(count: Self.padding(entry.bytes)))
        }
        u64(Self.checksum(data))
        return data
    }

    /// FNV-1a, 64-bit.
    static func checksum(_ data: Data) -> UInt64 {
        data.withUnsafeBytes { raw in
            var h: UInt64 = 0xCBF2_9CE4_8422_2325
            for b in raw {
                h = (h ^ UInt64(b)) &* 0x0000_0100_0000_01B3
            }
            return h
        }
    }

    // MARK: Decoding

    /// Also usable on the fixed prefix alone, before reading a checkpoint
    /// candidate discovered in a directory. No tensor allocation or decoding.
    static func layout(_ bytes: [UInt8], fileBytes: Int) throws
        -> (tableCount: Int, headerEnd: Int, dataStart: Int, dataCount: Int) {
        guard bytes.count >= 4 else {
            throw Self.magic.starts(with: bytes) ? Errors.truncated : Errors.notAnArchive
        }
        guard Array(bytes[0..<4]) == Self.magic else { throw Errors.notAnArchive }
        guard bytes.count >= Self.prefixBytes else { throw Errors.truncated }
        func u64(_ at: Int) -> UInt64 { (0..<8).reduce(UInt64(0)) { $0 | UInt64(bytes[at + $1]) << (8 * UInt64($1)) } }
        let version = (0..<4).reduce(UInt32(0)) { $0 | UInt32(bytes[4 + $1]) << (8 * UInt32($1)) }
        guard version == Self.version else { throw Errors.unknownVersion(version) }
        let limit = UInt64(Int32.max)
        let (tableCount, headerCount, dataCount) = (u64(8), u64(16), u64(24))
        guard tableCount <= limit, headerCount <= limit, dataCount <= UInt64(Int.max / 2) else { throw Errors.truncated }
        let headerEnd = Self.prefixBytes + Int(tableCount) + Int(headerCount)
        let dataStart = headerEnd + Self.padding(headerEnd)
        let total = dataStart + Int(dataCount) + 8
        guard fileBytes >= total else { throw Errors.truncated }
        guard fileBytes == total else { throw Errors.trailingBytes }
        return (Int(tableCount), headerEnd, dataStart, Int(dataCount))
    }

    /// Reads an archive, checking magic, version, lengths, checksum and the tensor table before any value is used.
    public init(data: Data) throws {
        let total = data.count
        let (tableCount, headerEnd, dataStart, dataCount) = try Self.layout(Array(data.prefix(Self.prefixBytes)), fileBytes: total)
        let stored = data.suffix(8).withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard Self.checksum(data.prefix(total - 8)) == stored else { throw Errors.badChecksum }

        let bytes = [UInt8](data)
        let table: Table
        do {
            table = try FormatsJSON.decoder().decode(Table.self, from: Data(bytes[Self.prefixBytes..<Self.prefixBytes + Int(tableCount)]))
        } catch {
            throw Errors.malformedTable("not valid JSON")
        }
        headerJSON = Data(bytes[(Self.prefixBytes + Int(tableCount))..<headerEnd])
        attributes = table.attributes

        var expectedOffset = 0
        for entry in table.tensors {
            guard entry.shape.allSatisfy({ $0 >= 0 }) else { throw Errors.malformedTable("\(entry.name) has a negative dimension") }
            var count = 1
            for dimension in entry.shape {
                let (product, overflow) = count.multipliedReportingOverflow(by: dimension)
                guard !overflow else { throw Errors.malformedTable("\(entry.name)'s shape is too large") }
                count = product
            }
            let (byteCount, overflow) = count.multipliedReportingOverflow(by: entry.type.byteWidth)
            guard !overflow, entry.bytes == byteCount else {
                throw Errors.malformedTable("\(entry.name)'s byte count disagrees with its shape")
            }
            // Establish the end of this tensor and its padding by subtraction
            // before forming any offsets or allocating the decoded values.
            guard entry.offset >= 0, entry.offset == expectedOffset, entry.offset % Self.alignment == 0,
                  entry.offset <= dataCount, entry.bytes <= dataCount - entry.offset,
                  Self.padding(entry.bytes) <= dataCount - entry.offset - entry.bytes else {
                throw Errors.malformedTable("\(entry.name) is not where the layout puts it")
            }
            guard tensors[entry.name] == nil else { throw Errors.malformedTable("\(entry.name) appears twice") }
            expectedOffset = entry.offset + entry.bytes + Self.padding(entry.bytes)
            let start = dataStart + entry.offset
            let values: Values = bytes.withUnsafeBytes { raw in
                let src = raw.baseAddress.map { UnsafeRawPointer($0 + start) }
                func copy<T>(_ type: T.Type) -> [T] {
                    [T](unsafeUninitializedCapacity: count) { buffer, initialized in
                        if let src, let dst = buffer.baseAddress, count > 0 {
                            UnsafeMutableRawPointer(dst).copyMemory(from: src, byteCount: entry.bytes)
                        }
                        initialized = count
                    }
                }
                switch entry.type {
                case .float32: return .float32(copy(Float.self))
                case .float64: return .float64(copy(Double.self))
                case .int64: return .int64(copy(Int64.self))
                }
            }
            tensors[entry.name] = Tensor(shape: entry.shape, values: values)
        }
        guard expectedOffset == dataCount else { throw Errors.malformedTable("the data section has unaccounted bytes") }
    }

    public init(contentsOf url: URL) throws {
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw BipedError("Could not read \(url.lastPathComponent).", recovery: "Check that the file exists and is readable.")
        }
        try self.init(data: data)
    }

    /// Writes the archive atomically (temporary file, then rename), so an interrupted save never leaves a torn file.
    public func write(to url: URL) throws {
        try FormatsJSON.writeAtomically(try encoded(), to: url)
    }
}
