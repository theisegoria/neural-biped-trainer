import CryptoKit
import Foundation
import NeuralBipedKit

struct QueuedExport: Codable, Equatable, Identifiable, Sendable {
    enum State: String, Codable { case waiting, exporting, failed }
    let id: UUID
    let requested: Date
    let run: URL
    let destination: URL
    let options: ExportOptions
    let update: Int
    let digest: String
    var state: State = .waiting
    var failure: String?

    func folder(in root: URL) -> URL { root.appendingPathComponent(id.uuidString, isDirectory: true) }

    func persist(in root: URL) throws {
        try FormatsJSON.write(self, to: folder(in: root).appendingPathComponent("request.json"))
    }

    static func load(in root: URL) throws -> [Self] {
        let fm = FileManager.default
        guard fm.fileExists(atPath: root.path) else { return [] }
        return try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
            .filter { UUID(uuidString: $0.lastPathComponent) != nil }
            .map { url in
                let job = try FormatsJSON.read(Self.self, from: url.appendingPathComponent("request.json"))
                guard job.id.uuidString == url.lastPathComponent else { throw BipedError("Export request ID mismatch.") }
                return job
            }.sorted { $0.requested < $1.requested }
    }

    /// The trainer atomically replaces checkpoints. One read selects one generation, including its update number.
    static func snapshot(run: URL, destination: URL, options: ExportOptions, in root: URL) throws -> Self {
        let store = CheckpointStore(run: run, healthyWindow: 0)
        let source = options.useBestCheckpoint ? store.bestURL : store.latestURL
        let bytes = try Data(contentsOf: source)
        let checkpoint = try Checkpoint(archive: TensorArchive(data: bytes))
        let job = Self(id: UUID(), requested: Date(), run: run, destination: destination, options: options,
                       update: checkpoint.progress.updatesPerformed, digest: SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined())
        let fm = FileManager.default
        let staging = root.appendingPathComponent(".preparing-\(job.id)")
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }
        var configuration = try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: run))
        if case .file = configuration.character {
            let character = try configuration.character.load(relativeTo: run)
            try FormatsJSON.write(character, to: staging.appendingPathComponent("character.json"))
            configuration.character = .file(path: "character.json")
        }
        try configuration.write(to: RunLayout.url(RunLayout.configuration, in: staging))
        let checkpoints = RunLayout.url(RunLayout.checkpoints, in: staging)
        try fm.createDirectory(at: checkpoints, withIntermediateDirectories: true)
        try FormatsJSON.writeAtomically(bytes, to: checkpoints.appendingPathComponent(source.lastPathComponent))
        try FormatsJSON.write(job, to: staging.appendingPathComponent("request.json"))
        try fm.moveItem(at: staging, to: job.folder(in: root))
        return job
    }

    var publishedLocation: URL? {
        [destination, PolicyBundle.reviewedAttempt(beside: destination, request: id)].first { folder in
            let info = ExportInfo.load(from: folder)
            return info.manifest?.provenance["exportRequestID"] == id.uuidString &&
                info.manifest?.provenance["checkpointSHA256"] == digest && info.validation != nil && info.evaluation != nil
        }
    }
}
