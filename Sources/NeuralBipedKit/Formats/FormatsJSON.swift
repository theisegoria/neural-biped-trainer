import Foundation

/// JSON and file conventions shared by every format in the kit: keys sorted so the same value always gives the same
/// bytes, non-finite numbers spelled as strings (JSON has no NaN), and whole-file writes that are atomic.
public enum FormatsJSON {
    /// Compact, sorted-key JSON: one value per line in logs, and the headers inside binary files.
    public static func compactEncoder() -> JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        e.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return e
    }

    /// Indented, sorted-key JSON for documents a person may read (`policy.json`, `status.json`).
    public static func prettyEncoder() -> JSONEncoder {
        let e = compactEncoder()
        e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes, .prettyPrinted]
        return e
    }

    public static func decoder() -> JSONDecoder {
        let d = JSONDecoder()
        d.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return d
    }

    /// Writes `value` as indented sorted-key JSON with a trailing newline, atomically.
    public static func write<T: Encodable>(_ value: T, to url: URL) throws {
        var data = try prettyEncoder().encode(value)
        data.append(0x0A)
        try writeAtomically(data, to: url)
    }

    public static func read<T: Decodable>(_ type: T.Type, from url: URL) throws -> T {
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw BipedError("Could not read \(url.lastPathComponent).", recovery: "Check that the file exists and is readable.")
        }
        do { return try decoder().decode(type, from: data) } catch {
            throw BipedError("\(url.lastPathComponent) is not valid: \(error.localizedDescription)")
        }
    }

    /// Writes to a temporary file beside `url`, then renames it over `url`: a reader sees the old file or the new one,
    /// never a torn one.
    public static func writeAtomically(_ data: Data, to url: URL) throws {
        let directory = url.deletingLastPathComponent()
        let temporary = directory.appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        do {
            try data.write(to: temporary)
            guard rename(temporary.path, url.path) == 0 else {
                let code = errno
                try? FileManager.default.removeItem(at: temporary)
                throw BipedError("Could not replace \(url.lastPathComponent): \(String(cString: strerror(code))).")
            }
        } catch let error as BipedError {
            throw error
        } catch {
            try? FileManager.default.removeItem(at: temporary)
            throw BipedError("Could not write \(url.lastPathComponent): \(error.localizedDescription)",
                             recovery: "Check that the folder exists and there is free disk space.")
        }
    }
}
