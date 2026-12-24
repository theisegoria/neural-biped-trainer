import Darwin
import Foundation

extension PolicyBundle {
    /// A completed failed judgement can be inspected beside an earlier published bundle.
    public static func reviewedAttempt(beside destination: URL, request: UUID) -> URL {
        destination.deletingLastPathComponent().appendingPathComponent(
            "\(destination.lastPathComponent)-review-\(request.uuidString)", isDirectory: true)
    }
}

/// The completed bundle becomes visible in one rename, after all writers and evaluators have finished.
struct ExportPublication {
    let destination: URL
    let staging: URL

    init(destination: URL) throws {
        self.destination = destination.standardizedFileURL
        let parent = self.destination.deletingLastPathComponent()
        staging = parent.appendingPathComponent(".nbs-export-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
    }

    func publish(passed: Bool, allowFailing: Bool, request: UUID, lockedFolder: URL? = nil) throws -> URL {
        // Serialize the check and swap for exports publishing into the same parent.
        let parent = destination.deletingLastPathComponent().resolvingSymlinksInPath()
        let lock: ExportRequestLock?
        if lockedFolder?.resolvingSymlinksInPath().standardizedFileURL.path == parent.standardizedFileURL.path {
            lock = nil
        } else {
            guard let acquired = ExportRequestLock(folder: parent, wait: true) else {
                throw BipedError("Could not acquire the export destination lock.")
            }
            lock = acquired
        }
        defer { withExtendedLifetime(lock) {} }
        let fm = FileManager.default
        if !passed, !allowFailing,
           (try? FormatsJSON.read(PolicyValidationReport.self, from: destination.appendingPathComponent(PolicyBundle.validationName))) != nil,
           (try? FormatsJSON.read(EvaluationReport.self, from: destination.appendingPathComponent(NeuralBipedCommands.bundleEvaluationName))) != nil {
            let attempt = PolicyBundle.reviewedAttempt(beside: destination, request: request)
            try fm.moveItem(at: staging, to: attempt)
            return attempt
        }
        if !fm.fileExists(atPath: destination.path) {
            if renameatx_np(AT_FDCWD, staging.path, AT_FDCWD, destination.path, UInt32(RENAME_EXCL)) == 0 { return destination }
            guard errno == EEXIST else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        }
        let allowed: Set<String> = [PolicyBundle.manifestName, PolicyBundle.archiveName, PolicyBundle.coreMLName,
                                    PolicyBundle.onnxName, PolicyBundle.validationName, PolicyBundle.routeVectorsName,
                                    NeuralBipedCommands.bundleEvaluationName]
        let names = try fm.contentsOfDirectory(atPath: destination.path)
        guard !((try destination.resourceValues(forKeys: [.isSymbolicLinkKey])).isSymbolicLink ?? false),
              Set(names).subtracting([".DS_Store"]).isSubset(of: allowed),
              names.allSatisfy({ $0 == ".DS_Store" }) ||
                (try? FormatsJSON.read(PolicyManifest.self, from: destination.appendingPathComponent(PolicyBundle.manifestName))) != nil else {
            throw BipedError("Choose an empty folder or an existing policy bundle. This folder contains other files.")
        }
        if names.contains(".DS_Store") {
            try fm.copyItem(at: destination.appendingPathComponent(".DS_Store"), to: staging.appendingPathComponent(".DS_Store"))
        }
        guard renameatx_np(AT_FDCWD, staging.path, AT_FDCWD, destination.path, UInt32(RENAME_SWAP)) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        return destination
    }
}

/// A directory descriptor remains open for the helper's lifetime. The kernel releases its lock on exit.
public final class ExportRequestLock {
    private let descriptor: Int32

    public init?(folder: URL, wait: Bool = false) {
        let fd = open(folder.path, O_RDONLY | O_DIRECTORY)
        guard fd >= 0 else { return nil }
        guard flock(fd, wait ? LOCK_EX : LOCK_EX | LOCK_NB) == 0 else { close(fd); return nil }
        descriptor = fd
    }

    deinit { close(descriptor) }
}
