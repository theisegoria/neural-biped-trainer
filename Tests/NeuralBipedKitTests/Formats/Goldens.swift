import Foundation
import Testing

/// Golden files under `Fixtures/formats_*`. A format change that alters bytes fails these tests; when the change is
/// intended, run the tests once with `NBS_WRITE_GOLDENS=1` to rewrite the files, and review the diff.
enum Goldens {
    static let sourceFixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures")

    static var rewriting: Bool { ProcessInfo.processInfo.environment["NBS_WRITE_GOLDENS"] == "1" }

    /// Compares `data` with the golden file `name`, or rewrites the file when `NBS_WRITE_GOLDENS=1`.
    static func check(_ data: Data, against name: String, sourceLocation: SourceLocation = #_sourceLocation) throws {
        if rewriting {
            try data.write(to: sourceFixtures.appendingPathComponent(name))
            return
        }
        let golden = try Data(contentsOf: Fixtures.url(name))
        #expect(data == golden, "\(name) changed; if intended, rerun with NBS_WRITE_GOLDENS=1", sourceLocation: sourceLocation)
    }

    /// Bytes as lowercase hex, 32 bytes per line, so a golden binary diffs readably.
    static func hex(_ bytes: [UInt8]) -> Data {
        var lines: [String] = []
        for start in stride(from: 0, to: bytes.count, by: 32) {
            lines.append(bytes[start..<min(start + 32, bytes.count)].map { String(format: "%02x", $0) }.joined())
        }
        return Data((lines.joined(separator: "\n") + "\n").utf8)
    }
}
