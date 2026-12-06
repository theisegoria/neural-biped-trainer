import Foundation

// A minimal protocol-buffer wire-format writer and reader: enough to emit the Core ML and ONNX model files for an MLP
// and to decode them again in tests. No generated code; each exporter builds its messages field by field.
//
// Wire format (proto3 / proto2 are identical on the wire): every field is a varint key `(fieldNumber << 3) | wireType`
// followed by a varint (type 0), 8 bytes (type 1), a varint length and that many bytes (type 2), or 4 bytes (type 5).

/// Builds one protobuf message. Fields are written in the order they are added; callers add them in field-number
/// order so the output is canonical and byte-deterministic.
struct ProtobufWriter {
    private(set) var data = Data()

    enum WireType: UInt64 {
        case varint = 0, fixed64 = 1, lengthDelimited = 2, fixed32 = 5
    }

    private mutating func appendVarint(_ value: UInt64) {
        var v = value
        while v >= 0x80 {
            data.append(UInt8(truncatingIfNeeded: v) | 0x80)
            v >>= 7
        }
        data.append(UInt8(v))
    }

    private mutating func key(_ field: Int, _ type: WireType) {
        appendVarint(UInt64(field) << 3 | type.rawValue)
    }

    /// An unsigned or non-negative integer, a bool, or an enum value. Negative values use ten bytes, as protobuf does
    /// for `int32`/`int64`.
    mutating func int(_ field: Int, _ value: Int64) {
        key(field, .varint)
        appendVarint(UInt64(bitPattern: value))
    }

    mutating func int(_ field: Int, _ value: Int) { int(field, Int64(value)) }

    mutating func bool(_ field: Int, _ value: Bool) { int(field, value ? 1 : 0) }

    mutating func float(_ field: Int, _ value: Float) {
        key(field, .fixed32)
        withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) }
    }

    mutating func bytes(_ field: Int, _ value: Data) {
        key(field, .lengthDelimited)
        appendVarint(UInt64(value.count))
        data.append(value)
    }

    mutating func string(_ field: Int, _ value: String) { bytes(field, Data(value.utf8)) }

    mutating func message(_ field: Int, _ value: ProtobufWriter) { bytes(field, value.data) }

    /// Builds a sub-message in place.
    mutating func message(_ field: Int, _ build: (inout ProtobufWriter) -> Void) {
        var sub = ProtobufWriter()
        build(&sub)
        message(field, sub)
    }

    /// `repeated float` with `[packed = true]` (the proto3 default). An empty list writes nothing.
    mutating func packedFloats(_ field: Int, _ values: [Float]) {
        guard !values.isEmpty else { return }
        var raw = Data(capacity: values.count * 4)
        for v in values { withUnsafeBytes(of: v.bitPattern.littleEndian) { raw.append(contentsOf: $0) } }
        bytes(field, raw)
    }

    /// `repeated int64` / `repeated int32` with `[packed = true]`. An empty list writes nothing.
    mutating func packedInts(_ field: Int, _ values: [Int64]) {
        guard !values.isEmpty else { return }
        var sub = ProtobufWriter()
        for v in values { sub.appendVarint(UInt64(bitPattern: v)) }
        bytes(field, sub.data)
    }

    /// One entry of a `map<string, V>` field: a message with the key as field 1 and the value as field 2. Callers
    /// add entries in sorted key order for determinism.
    mutating func mapEntry(_ field: Int, key: String, value: ProtobufWriter) {
        message(field) { entry in
            entry.string(1, key)
            entry.message(2, value)
        }
    }

    mutating func mapEntry(_ field: Int, key: String, string value: String) {
        message(field) { entry in
            entry.string(1, key)
            entry.string(2, value)
        }
    }
}

/// Decodes a protobuf message into its fields, for structural checks of what the exporters wrote. Unknown fields are
/// kept; nothing is interpreted beyond the wire types.
struct ProtobufMessage {
    enum Value: Equatable {
        case varint(UInt64)
        case fixed64(UInt64)
        case bytes(Data)
        case fixed32(UInt32)
    }

    struct Field: Equatable {
        var number: Int
        var value: Value
    }

    var fields: [Field]

    init(_ data: Data) throws {
        let bytes = [UInt8](data)
        var cursor = 0
        func varint() throws -> UInt64 {
            var result: UInt64 = 0
            var shift: UInt64 = 0
            while true {
                guard cursor < bytes.count, shift < 64 else { throw BipedError("Protobuf message is truncated or malformed.") }
                let b = bytes[cursor]
                cursor += 1
                result |= UInt64(b & 0x7F) << shift
                if b & 0x80 == 0 { return result }
                shift += 7
            }
        }
        func take(_ n: Int) throws -> ArraySlice<UInt8> {
            guard n >= 0, cursor + n <= bytes.count else { throw BipedError("Protobuf message is truncated.") }
            defer { cursor += n }
            return bytes[cursor..<cursor + n]
        }
        func little<T: FixedWidthInteger>(_ slice: ArraySlice<UInt8>, as: T.Type) -> T {
            slice.reversed().reduce(T(0)) { ($0 << 8) | T($1) }
        }
        var fields: [Field] = []
        while cursor < bytes.count {
            let key = try varint()
            let number = Int(key >> 3)
            guard number > 0 else { throw BipedError("Protobuf field number zero.") }
            switch key & 7 {
            case 0: fields.append(Field(number: number, value: .varint(try varint())))
            case 1: fields.append(Field(number: number, value: .fixed64(little(try take(8), as: UInt64.self))))
            case 2:
                let length = try varint()
                guard length <= UInt64(Int.max) else { throw BipedError("Protobuf length overflows.") }
                fields.append(Field(number: number, value: .bytes(Data(try take(Int(length))))))
            case 5: fields.append(Field(number: number, value: .fixed32(little(try take(4), as: UInt32.self))))
            default: throw BipedError("Protobuf wire type \(key & 7) is not supported.")
            }
        }
        self.fields = fields
    }

    func all(_ number: Int) -> [Value] { fields.filter { $0.number == number }.map(\.value) }

    func messages(_ number: Int) throws -> [ProtobufMessage] {
        try all(number).map { value in
            guard case .bytes(let d) = value else { throw BipedError("Protobuf field \(number) is not a message.") }
            return try ProtobufMessage(d)
        }
    }

    func message(_ number: Int) throws -> ProtobufMessage? { try messages(number).last }

    func string(_ number: Int) -> String? {
        guard case .bytes(let d)? = all(number).last else { return nil }
        return String(data: d, encoding: .utf8)
    }

    func strings(_ number: Int) -> [String] {
        all(number).compactMap { if case .bytes(let d) = $0 { String(data: d, encoding: .utf8) } else { nil } }
    }

    func bytes(_ number: Int) -> Data? {
        guard case .bytes(let d)? = all(number).last else { return nil }
        return d
    }

    func int(_ number: Int) -> Int64? {
        guard case .varint(let v)? = all(number).last else { return nil }
        return Int64(bitPattern: v)
    }

    func float(_ number: Int) -> Float? {
        guard case .fixed32(let v)? = all(number).last else { return nil }
        return Float(bitPattern: v)
    }

    /// A packed `repeated int64`, or unpacked varints if the writer used those.
    func ints(_ number: Int) throws -> [Int64] {
        var out: [Int64] = []
        for value in all(number) {
            switch value {
            case .varint(let v): out.append(Int64(bitPattern: v))
            case .bytes(let d): out.append(contentsOf: try Self.unpackVarints(d))
            default: throw BipedError("Protobuf field \(number) is not an integer list.")
            }
        }
        return out
    }

    /// A packed `repeated float`.
    func floats(_ number: Int) throws -> [Float] {
        var out: [Float] = []
        for value in all(number) {
            switch value {
            case .fixed32(let v): out.append(Float(bitPattern: v))
            case .bytes(let d):
                guard d.count % 4 == 0 else { throw BipedError("Packed floats have a ragged length.") }
                out.append(contentsOf: Self.littleEndianFloats(d))
            default: throw BipedError("Protobuf field \(number) is not a float list.")
            }
        }
        return out
    }

    static func littleEndianFloats(_ d: Data) -> [Float] {
        let bytes = [UInt8](d)
        return stride(from: 0, to: bytes.count - bytes.count % 4, by: 4).map { i in
            Float(bitPattern: UInt32(bytes[i]) | UInt32(bytes[i + 1]) << 8 | UInt32(bytes[i + 2]) << 16 | UInt32(bytes[i + 3]) << 24)
        }
    }

    private static func unpackVarints(_ d: Data) throws -> [Int64] {
        var out: [Int64] = []
        var result: UInt64 = 0
        var shift: UInt64 = 0
        for b in d {
            guard shift < 64 else { throw BipedError("Packed varint is malformed.") }
            result |= UInt64(b & 0x7F) << shift
            if b & 0x80 == 0 {
                out.append(Int64(bitPattern: result))
                result = 0
                shift = 0
            } else {
                shift += 7
            }
        }
        guard shift == 0 else { throw BipedError("Packed varint is truncated.") }
        return out
    }
}
