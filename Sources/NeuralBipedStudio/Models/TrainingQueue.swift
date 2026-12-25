import Foundation
import Observation

/// Per-job changes to a project's settings. Nil leaves the project's value.
struct JobOverrides: Codable, Sendable, Equatable {
    var totalSteps: Int?
    var seed: UInt64?
    var learningRate: Double?
    var environmentCount: Int?

    var isEmpty: Bool { self == JobOverrides() }

    func apply(to settings: inout StudioRunSettings) {
        if let totalSteps { settings.budget.totalSteps = totalSteps }
        if let seed { settings.seed = seed }
        if let learningRate { settings.optimizer.learningRate = learningRate }
        if let environmentCount { settings.budget.environmentCount = environmentCount }
    }

    /// "Seed 7 · 50M steps", or "Project settings".
    var summary: String {
        var parts: [String] = []
        if let seed { parts.append(String(localized: "Seed \(String(seed))")) }
        if let totalSteps { parts.append(String(localized: "\(Formatting.count(totalSteps)) steps")) }
        if let environmentCount { parts.append(String(localized: "\(environmentCount) environments")) }
        if let learningRate { parts.append(String(localized: "Learning rate \(Formatting.number(learningRate))")) }
        return parts.isEmpty ? String(localized: "Project settings") : parts.joined(separator: " · ")
    }
}

/// A training job waiting for, or done with, its turn.
struct QueueJob: Identifiable, Codable, Sendable, Equatable {
    enum State: String, Codable, Sendable {
        case waiting, running, finished, failed, cancelled
        var title: String {
            switch self {
            case .waiting: String(localized: "Waiting")
            case .running: String(localized: "Running")
            case .finished: String(localized: "Finished")
            case .failed: String(localized: "Failed")
            case .cancelled: String(localized: "Cancelled")
            }
        }
        var symbol: String {
            switch self {
            case .waiting: "clock"
            case .running: "figure.walk.motion"
            case .finished: "checkmark.seal"
            case .failed: "xmark.octagon"
            case .cancelled: "minus.circle"
            }
        }
    }

    var id = UUID()
    var project: URL
    /// Nil for queues written before this check. Loose run groups can have no document.
    var requiresProjectFile: Bool?
    var overrides = JobOverrides()
    var state: State = .waiting
    /// The run folder, once the job has started.
    var run: URL?
    var added = Date()

    var projectName: String { project.lastPathComponent }
    var isActive: Bool { state == .waiting || state == .running }
    /// Older queues didn't distinguish a missing document from an intentional loose folder.
    var needsProjectReview: Bool { state == .waiting && requiresProjectFile == nil }

    /// Refuse to discard fields that this version would lose on the next save.
    static func decodeQueue(_ data: Data) throws -> [Self] {
        let jobs = try JSONDecoder().decode([Self].self, from: data)
        guard Set(jobs.map(\.id)).count == jobs.count, jobs.allSatisfy({ $0.project.isFileURL }),
              let rows = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let fields: Set<String> = ["id", "project", "requiresProjectFile", "overrides", "state", "run", "added"]
        let overrides: Set<String> = ["totalSteps", "seed", "learningRate", "environmentCount"]
        for row in rows {
            guard fields.isSuperset(of: row.keys), let values = row["overrides"] as? [String: Any],
                  overrides.isSuperset(of: values.keys) else { throw CocoaError(.fileReadCorruptFile) }
        }
        return jobs
    }
}

/// Jobs run one at a time, in order. Waiting jobs can be reordered and cancelled. Saved to a JSON file so the queue
/// survives relaunching the app.
@MainActor @Observable final class TrainingQueue {
    private(set) var jobs: [QueueJob] = []
    /// Whether the queue starts the next job when one finishes.
    var isProcessing = false

    @ObservationIgnored private let storage: URL?
    private enum LoadState { case initial, loading, ready, unreadable }
    private var loadState: LoadState
    var canEdit: Bool { loadState == .ready }
    var cannotLoad: Bool { loadState == .unreadable }

    /// - Parameter storage: where the queue is saved, or nil to keep it in memory (tests, previews).
    init(storage: URL? = nil) {
        self.storage = storage
        loadState = storage == nil ? .ready : .initial
    }

    nonisolated static var defaultStorage: URL {
        URL.applicationSupportDirectory.appending(path: "Neural Biped Studio/queue.json")
    }

    /// Loads the saved queue. A job that was running when the app quit goes back to waiting.
    func load() async {
        guard let storage, loadState == .initial || loadState == .unreadable else { return }
        loadState = .loading
        do {
            jobs = try await Task.detached { () throws -> [QueueJob] in
                let fm = FileManager.default
                let attributes: [FileAttributeKey: Any]
                do {
                    attributes = try fm.attributesOfItem(atPath: storage.path)
                } catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile {
                    return []
                }
                guard attributes[.type] as? FileAttributeType == .typeRegular else { throw CocoaError(.fileReadUnknown) }
                var loaded = try QueueJob.decodeQueue(Data(contentsOf: storage))
                for i in loaded.indices where loaded[i].isActive {
                    loaded[i].state = .waiting
                    // Remember a document seen here even if it disappears before the job starts.
                    if loaded[i].requiresProjectFile != true,
                       fm.fileExists(atPath: ProjectDocument.url(in: loaded[i].project).path) {
                        loaded[i].requiresProjectFile = true
                    }
                }
                return loaded
            }.value
            loadState = .ready
        } catch {
            loadState = .unreadable
        }
    }

    var waiting: [QueueJob] { jobs.filter { $0.state == .waiting } }
    var running: QueueJob? { jobs.first { $0.state == .running } }
    /// The job that starts next.
    var next: QueueJob? { jobs.first { $0.state == .waiting && !$0.needsProjectReview } }

    /// The decision applies only to this job. The launch path still validates any file it finds.
    func resolveProject(_ id: QueueJob.ID, requireFile: Bool) {
        guard !isProcessing, jobs.first(where: { $0.id == id })?.needsProjectReview == true else { return }
        update(id) { $0.requiresProjectFile = requireFile }
    }

    func add(project: URL, overrides: JobOverrides = JobOverrides(), requireFile: Bool = false) {
        guard canEdit else { return }
        let hasFile = requireFile || FileManager.default.fileExists(atPath: ProjectDocument.url(in: project).path)
        jobs.append(QueueJob(project: project, requiresProjectFile: hasFile, overrides: overrides))
        save()
    }

    func update(_ id: QueueJob.ID, _ change: (inout QueueJob) -> Void) {
        guard let i = jobs.firstIndex(where: { $0.id == id }) else { return }
        change(&jobs[i])
        save()
    }

    /// Cancels a waiting job (a running one is stopped by the app first, then marked here).
    func cancel(_ id: QueueJob.ID) { update(id) { if $0.isActive { $0.state = .cancelled } } }

    /// Removes finished, failed and cancelled jobs.
    func clearCompleted() {
        jobs.removeAll { !$0.isActive }
        save()
    }

    func remove(_ id: QueueJob.ID) {
        jobs.removeAll { $0.id == id && $0.state != .running }
        save()
    }

    /// Moves waiting jobs (a List's `onMove`). Jobs that are not waiting keep their places.
    func move(fromOffsets source: IndexSet, toOffset destination: Int) {
        guard source.allSatisfy({ jobs.indices.contains($0) && jobs[$0].state == .waiting }) else { return }
        jobs.move(fromOffsets: source, toOffset: destination)
        save()
    }

    /// Moves a waiting job one place earlier (`delta` -1) or later (+1) among the waiting jobs.
    func move(_ id: QueueJob.ID, by delta: Int) {
        let waitingIndices = jobs.indices.filter { jobs[$0].state == .waiting }
        guard let position = waitingIndices.firstIndex(where: { jobs[$0].id == id }) else { return }
        let target = position + delta
        guard waitingIndices.indices.contains(target) else { return }
        jobs.swapAt(waitingIndices[position], waitingIndices[target])
        save()
    }

    /// The save in flight. Each save waits for the one before it, so an older snapshot can never land on top of a
    /// newer one.
    @ObservationIgnored private var pendingSave: Task<Void, Never>?

    func waitForPendingSave() async { await pendingSave?.value }

    private func save() {
        guard canEdit, let storage else { return }
        let snapshot = jobs
        let previous = pendingSave
        pendingSave = Task.detached {
            await previous?.value
            try? FileManager.default.createDirectory(at: storage.deletingLastPathComponent(), withIntermediateDirectories: true)
            if let data = try? JSONEncoder().encode(snapshot) { try? data.write(to: storage, options: .atomic) }
        }
    }
}
