import Foundation
import NeuralBipedKit

/// A run's state as the interface shows it: the helper's `RunStatus.State`, plus what only the app can tell (a run
/// that has not started, or one whose helper stopped writing without saying so).
enum RunDisplayState: String, Sendable, CaseIterable, Codable {
    /// A run folder with a configuration and no status yet.
    case draft
    /// Kinematic reference recording imported from Motion, never a policy run.
    case reference
    case preparing, training, evaluating, paused, finished, failed, stopped
    /// The status says the run is active, but the helper stopped updating it: it crashed or the Mac slept.
    case interrupted

    /// The helper writes `status.json` about once a second; a live status older than this is treated as interrupted.
    static let staleAfter: TimeInterval = 20
    /// An evaluation runs to its end without a status write, and a whole suite on a complex character can take
    /// minutes, so an evaluating run is given longer.
    static let staleAfterWhileEvaluating: TimeInterval = 600

    init(status: RunStatus?, statusAge: TimeInterval?) {
        guard let status else { self = .draft; return }
        let live: Set<RunStatus.State> = [.preparing, .training, .evaluating, .paused]
        if live.contains(status.state), let age = statusAge,
           age > (status.state == .evaluating ? Self.staleAfterWhileEvaluating : Self.staleAfter) {
            self = .interrupted
            return
        }
        switch status.state {
        case .preparing: self = .preparing
        case .training: self = .training
        case .evaluating: self = .evaluating
        case .paused: self = .paused
        case .finished: self = .finished
        case .failed: self = .failed
        case .stopped: self = .stopped
        }
    }

    /// The helper is running this run (or should be).
    var isLive: Bool { [.preparing, .training, .evaluating, .paused].contains(self) }

    var title: String {
        switch self {
        case .draft: String(localized: "Not started")
        case .reference: String(localized: "Reference replay")
        case .preparing: String(localized: "Preparing")
        case .training: String(localized: "Training")
        case .evaluating: String(localized: "Evaluating")
        case .paused: String(localized: "Paused")
        case .finished: String(localized: "Finished")
        case .failed: String(localized: "Failed")
        case .stopped: String(localized: "Stopped")
        case .interrupted: String(localized: "Interrupted")
        }
    }

    /// Each state has its own glyph, so state is never told by colour alone.
    var symbol: String {
        switch self {
        case .draft: "circle.dashed"
        case .reference: "play.rectangle"
        case .preparing: "hourglass"
        case .training: "figure.walk.motion"
        case .evaluating: "checklist"
        case .paused: "pause.circle"
        case .finished: "checkmark.seal"
        case .failed: "xmark.octagon"
        case .stopped: "stop.circle"
        case .interrupted: "exclamationmark.triangle"
        }
    }
}

/// One run folder in the library, as the sidebar lists it. Built off the main thread from the folder's files.
struct RunSummary: Identifiable, Hashable, Sendable {
    /// The run folder's standardized path.
    var id: String { url.path }
    var url: URL
    /// The folder's name.
    var name: String
    /// The project folder's name.
    var project: String
    var state: RunDisplayState
    var status: RunStatus?
    /// When the run folder was created (falls back to its configuration's modification date).
    var created: Date
    /// When anything in the run last changed, as far as the scan saw (status or configuration).
    var modified: Date

    var bestScore: Double? { status?.bestEvaluationScore }
    var duration: Double? { status?.elapsedSeconds }
    var progress: Double? { status?.progress }

    static func == (a: RunSummary, b: RunSummary) -> Bool {
        a.url == b.url && a.name == b.name && a.project == b.project && a.state == b.state && a.status == b.status
            && a.created == b.created && a.modified == b.modified
    }

    func hash(into hasher: inout Hasher) { hasher.combine(url) }
}

/// A project: a folder of runs in the library.
struct ProjectGroup: Identifiable, Hashable, Sendable {
    // "/" cannot be a folder component. A rescan that changes the label of
    // the root group must never move its selection to a different project.
    var id: String { isLibraryRoot ? "/" : name }
    var name: String
    var url: URL
    var runs: [RunSummary]
    var isLibraryRoot = false
}

/// How the sidebar orders runs within a project.
enum RunSortOrder: String, CaseIterable, Identifiable, Sendable, Codable {
    case newest, name, bestScore
    var id: Self { self }
    var title: String {
        switch self {
        case .newest: String(localized: "Newest First")
        case .name: String(localized: "Name")
        case .bestScore: String(localized: "Best Score")
        }
    }

    func areInIncreasingOrder(_ a: RunSummary, _ b: RunSummary) -> Bool {
        switch self {
        case .newest:
            return a.created != b.created ? a.created > b.created : a.name < b.name
        case .name:
            let order = a.name.localizedStandardCompare(b.name)
            return order != .orderedSame ? order == .orderedAscending : a.created > b.created
        case .bestScore:
            switch (a.bestScore, b.bestScore) {
            case let (x?, y?) where x != y: return x > y
            case (_?, nil): return true
            case (nil, _?): return false
            default: return a.created > b.created
            }
        }
    }
}
