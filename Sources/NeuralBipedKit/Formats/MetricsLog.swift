import Foundation

/// An append-only JSON Lines file of records (`metrics.jsonl`, `interventions.jsonl`): one sorted-key JSON object per
/// line. Each record is written with a single `write` to a file opened for appending, so a crash leaves at most the
/// last line torn; opening the log again cuts a torn tail off, and `read` skips one.
///
/// Not thread-safe: one writer at a time.
public final class MetricsLog<Record: Codable> {
    public let url: URL
    private let descriptor: Int32
    private let encoder = FormatsJSON.compactEncoder()

    /// Opens (creating if needed) the log at `url` for appending. A torn last line from an interrupted write is
    /// removed first, so the next record starts on a line of its own.
    public init(url: URL) throws {
        self.url = url
        let fd = open(url.path, O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0o644)
        guard fd >= 0 else {
            throw BipedError("Could not open \(url.lastPathComponent): \(String(cString: strerror(errno))).",
                             recovery: "Check that the run folder exists and is writable.")
        }
        descriptor = fd
        do { try Self.cutTornTail(fd, name: url.lastPathComponent) } catch {
            close(fd)
            throw error
        }
    }

    deinit { close(descriptor) }

    /// Makes the file end at a line boundary: a last line without its newline is kept (newline added) if it is a
    /// complete record, as `read` would count it, and cut off otherwise.
    private static func cutTornTail(_ fd: Int32, name: String) throws {
        let size = lseek(fd, 0, SEEK_END)
        guard size > 0 else { return }
        var end = size
        var byte: UInt8 = 0
        while end > 0 {
            guard pread(fd, &byte, 1, end - 1) == 1 else { throw BipedError("Could not read \(name).") }
            if byte == 0x0A { break }
            end -= 1
        }
        guard end < size else { return }
        var tail = [UInt8](repeating: 0, count: Int(size - end))
        guard pread(fd, &tail, tail.count, end) == tail.count else { throw BipedError("Could not read \(name).") }
        if (try? FormatsJSON.decoder().decode(Record.self, from: Data(tail))) != nil {
            var newline: UInt8 = 0x0A
            guard write(fd, &newline, 1) == 1 else { throw BipedError("Could not repair the last line of \(name).") }
        } else if ftruncate(fd, end) != 0 {
            throw BipedError("Could not remove the torn last line of \(name): \(String(cString: strerror(errno))).")
        }
    }

    /// Appends one record as a line.
    public func append(_ record: Record) throws {
        var line = try encoder.encode(record)
        line.append(0x0A)
        let written = line.withUnsafeBytes { raw in write(descriptor, raw.baseAddress, raw.count) }
        guard written == line.count else {
            throw BipedError("Could not append to \(url.lastPathComponent): \(String(cString: strerror(errno))).",
                             recovery: "Check that there is free disk space.")
        }
    }

    /// Every complete record in the file at `url`. A last line that is incomplete (no newline, and not valid JSON)
    /// is skipped; any other line that fails to decode is an error. A missing file reads as empty.
    public static func read(_ url: URL) throws -> [Record] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw BipedError("Could not read \(url.lastPathComponent).")
        }
        return try decode(data, name: url.lastPathComponent)
    }

    /// Decodes JSON Lines bytes with the same torn-tail rule as `read`.
    public static func decode(_ data: Data, name: String = "log") throws -> [Record] {
        let decoder = FormatsJSON.decoder()
        let lines = data.split(separator: 0x0A, omittingEmptySubsequences: false)
        let endsWithNewline = data.last == 0x0A
        var records: [Record] = []
        records.reserveCapacity(lines.count)
        for (i, line) in lines.enumerated() where !line.isEmpty {
            let isTail = i == lines.count - 1 && !endsWithNewline
            do {
                records.append(try decoder.decode(Record.self, from: Data(line)))
            } catch {
                if isTail { break }
                throw BipedError("Line \(i + 1) of \(name) is not a valid record: \(error.localizedDescription)")
            }
        }
        return records
    }
}
