import CoreServices
import Foundation

/// Watches a folder tree with FSEvents and reports the paths that changed, coalesced by `latency`. Events are
/// delivered on a private queue; the handler must be thread-safe. Stops when released or on `stop()`.
final class FolderWatcher: @unchecked Sendable {
    /// Paths (directories, or files when file-level events are available) that changed.
    typealias Handler = @Sendable ([String]) -> Void

    private let queue = DispatchQueue(label: "io.github.theisegoria.neuralbipedstudio.folder-watcher")
    private var stream: FSEventStreamRef?
    private let box: HandlerBox

    private final class HandlerBox: @unchecked Sendable {
        let handler: Handler
        init(_ handler: @escaping Handler) { self.handler = handler }
    }

    /// Starts watching `url` (which need not exist yet; FSEvents watches the path). Returns nil if the stream could
    /// not be created.
    init?(url: URL, latency: TimeInterval = 0.25, handler: @escaping Handler) {
        box = HandlerBox(handler)
        var context = FSEventStreamContext(version: 0, info: Unmanaged.passUnretained(box).toOpaque(),
                                           retain: nil, release: nil, copyDescription: nil)
        let callback: FSEventStreamCallback = { _, info, count, paths, _, _ in
            guard let info else { return }
            let box = Unmanaged<HandlerBox>.fromOpaque(info).takeUnretainedValue()
            let array = unsafeBitCast(paths, to: NSArray.self)
            let list = (0..<count).compactMap { array[$0] as? String }
            box.handler(list)
        }
        let flags = UInt32(kFSEventStreamCreateFlagUseCFTypes | kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagNoDefer)
        guard let stream = FSEventStreamCreate(kCFAllocatorDefault, callback, &context, [url.path] as CFArray,
                                               FSEventStreamEventId(kFSEventStreamEventIdSinceNow), latency, flags) else { return nil }
        self.stream = stream
        FSEventStreamSetDispatchQueue(stream, queue)
        guard FSEventStreamStart(stream) else {
            FSEventStreamInvalidate(stream)
            FSEventStreamRelease(stream)
            self.stream = nil
            return nil
        }
    }

    func stop() {
        queue.sync {
            guard let stream else { return }
            FSEventStreamStop(stream)
            FSEventStreamInvalidate(stream)
            FSEventStreamRelease(stream)
            self.stream = nil
        }
    }

    deinit { stop() }
}
