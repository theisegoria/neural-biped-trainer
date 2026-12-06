import Foundation

/// Follows a growing JSON Lines file: each `read` returns the complete lines appended since the last one. A last line
/// without its newline (a write in progress) is held back until it is finished. If the file is replaced (a new inode)
/// or shrinks, the tail starts again from the beginning and says so.
struct LineTail: Sendable {
    private var inode: UInt64?
    private var offset: UInt64 = 0
    private var partial = Data()

    /// Lines appended since the last read, and whether the file was replaced or truncated first (so earlier lines
    /// are void). A missing file reads as no lines; if it existed before, that counts as a reset.
    mutating func read(_ url: URL) -> (lines: [Data], reset: Bool) {
        var info = stat()
        guard stat(url.path, &info) == 0 else {
            let wasThere = inode != nil
            self = LineTail()
            return ([], wasThere)
        }
        var reset = false
        let currentInode = UInt64(info.st_ino)
        let size = UInt64(max(info.st_size, 0))
        if let inode, inode != currentInode || size < offset {
            offset = 0
            partial.removeAll()
            reset = true
        }
        inode = currentInode
        guard size > offset, let handle = try? FileHandle(forReadingFrom: url) else { return ([], reset) }
        defer { try? handle.close() }
        do {
            try handle.seek(toOffset: offset)
            let data = try handle.read(upToCount: Int(size - offset)) ?? Data()
            offset += UInt64(data.count)
            partial.append(data)
        } catch {
            return ([], reset)
        }
        guard let lastNewline = partial.lastIndex(of: 0x0A) else { return ([], reset) }
        let complete = partial[partial.startIndex..<lastNewline]
        let lines = complete.split(separator: 0x0A, omittingEmptySubsequences: true).map { Data($0) }
        partial = Data(partial[partial.index(after: lastNewline)...])
        return (lines, reset)
    }
}

/// A file's identity and modification time, to tell whether a whole-file record (`status.json`, an evaluation
/// report) needs reading again.
struct FileStamp: Equatable, Sendable {
    var inode: UInt64
    var size: Int64
    var modified: Date

    init?(_ url: URL) {
        var info = stat()
        guard stat(url.path, &info) == 0 else { return nil }
        inode = UInt64(info.st_ino)
        size = Int64(info.st_size)
        modified = Date(timeIntervalSince1970: TimeInterval(info.st_mtimespec.tv_sec) + TimeInterval(info.st_mtimespec.tv_nsec) / 1e9)
    }
}
