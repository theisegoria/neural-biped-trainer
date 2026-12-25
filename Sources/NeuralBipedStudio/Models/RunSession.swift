import Foundation
import NeuralBipedKit
import Observation

/// Something that changed in an open run, for sounds and notifications. Only reported for changes seen after the
/// first read, never for the history the run already had.
enum RunSessionEvent: Sendable, Equatable {
    case stateChanged(from: RunDisplayState, to: RunDisplayState)
    case intervention(InterventionRecord)
    case evaluation(EvaluationEntry)
}

/// One open run: tails its folder off the main thread and publishes compact, chart-ready state. Follows the folder
/// with FSEvents, coalescing bursts into one read.
@MainActor @Observable final class RunSession {
    let url: URL
    private(set) var snapshot = RunSnapshot()
    /// The run's settings from `run.json`, or nil if it has none this build can read.
    private(set) var settings: StudioRunSettings?
    /// Keep the settings and the corresponding bytes together. A later filesystem
    /// notification must not silently authorize overwriting another editor's changes.
    @ObservationIgnored private(set) var configurationData: Data?
    @ObservationIgnored var draftRevision = UUID()
    var draftSaveIssue: String?
    /// The first read has finished.
    private(set) var isLoaded = false
    /// A helper answers on this run's control socket. Set by the app model.
    var isHelperReachable = false

    @ObservationIgnored private let helperReachability: (@Sendable (URL) async -> Bool)?
    @ObservationIgnored private let tailer: RunTailer
    @ObservationIgnored private var watcher: FolderWatcher?
    @ObservationIgnored private var pending: Task<Void, Never>?
    @ObservationIgnored private var reading = false
    @ObservationIgnored private var readAgain = false
    @ObservationIgnored private var staleCheck: Task<Void, Never>?
    @ObservationIgnored var onEvent: ((RunSessionEvent) -> Void)?

    init(url: URL, chartBuckets: Int = 240, helperReachability: (@Sendable (URL) async -> Bool)? = nil) {
        self.helperReachability = helperReachability
        self.url = url
        tailer = RunTailer(run: url, chartBuckets: chartBuckets)
    }

    var displayState: RunDisplayState {
        if snapshot.isReferencePlayback { return .reference }
        return isHelperReachable && snapshot.status != nil ? RunDisplayState(status: snapshot.status, statusAge: nil) : snapshot.displayState
    }
    var status: RunStatus? { snapshot.status }
    var name: String { url.lastPathComponent }

    /// Estimated seconds left, from progress and elapsed time.
    var timeRemaining: Double? {
        guard let s = snapshot.status, s.progress > 0.005, s.progress < 1, displayState.isLive else { return nil }
        return s.elapsedSeconds * (1 - s.progress) / s.progress
    }

    /// Starts following the folder and reads it.
    func open(watch: Bool = true) async {
        if watch {
            watcher = FolderWatcher(url: url, latency: 0.2) { [weak self] _ in
                Task { @MainActor in self?.scheduleRefresh() }
            }
        }
        let url = url
        let configuration = await Task.detached { () -> (Data, StudioRunSettings)? in
            guard let data = try? Data(contentsOf: RunLayout.url(RunLayout.configuration, in: url)),
                  let settings = RunConfigurationMapping.decode(data) else { return nil }
            return (data, settings)
        }.value
        configurationData = configuration?.0
        settings = configuration?.1
        await refresh()
    }

    func close() {
        watcher?.stop()
        watcher = nil
        pending?.cancel()
        staleCheck?.cancel()
    }

    /// Reads what changed. Concurrent calls collapse into one more read after the current one.
    func refresh() async {
        if reading { readAgain = true; return }
        reading = true
        repeat {
            readAgain = false
            let next = await tailer.poll()
            let reachable = await helperReachability?(url)
            let previousState = displayState
            if let reachable { isHelperReachable = reachable }
            apply(next, previousState: previousState)
        } while readAgain
        reading = false
        scheduleStaleCheck()
    }

    /// Saves are serialized by StudioModel. Advance the baseline only to bytes
    /// written by this session, even if another writer immediately replaces them.
    func saveDraft(_ settings: StudioRunSettings, character: String?) async throws {
        guard displayState == .draft, let expected = configurationData else { throw RunConfigurationMapping.draftChanged }
        let url = url
        configurationData = try await Task.detached {
            try RunConfigurationMapping.saveDraft(settings, character: character, in: url, expected: expected)
        }.value
        self.settings = settings
        draftSaveIssue = nil
    }

    func prepareDraft(revision: UUID) throws {
        guard displayState == .draft, revision == draftRevision, draftSaveIssue == nil,
              let expected = configurationData else { throw RunConfigurationMapping.draftChanged }
        configurationData = try RunConfigurationMapping.prepareDraft(in: url, expected: expected)
    }

    @ObservationIgnored private var visible = true

    func setVisible(_ value: Bool) {
        guard value != visible else { return }
        visible = value
        // Continue following status, interventions and control while hidden.
        if value && watcher != nil {
            pending?.cancel()
            pending = nil
            Task { await refresh() }
        }
    }

    private func scheduleRefresh() {
        guard pending == nil else { return }
        pending = Task {
            try? await Task.sleep(for: .milliseconds(visible ? 80 : 1000))
            guard !Task.isCancelled else { return }
            pending = nil
            await refresh()
        }
    }

    /// A live run's status goes stale without any file event when the helper dies: look again now and then.
    private func scheduleStaleCheck() {
        staleCheck?.cancel()
        guard watcher != nil, RunDisplayState(status: status, statusAge: nil).isLive else { return }
        staleCheck = Task {
            try? await Task.sleep(for: .seconds(RunDisplayState.staleAfter / 2))
            guard !Task.isCancelled else { return }
            await refresh()
        }
    }

    private func apply(_ next: RunSnapshot, previousState: RunDisplayState) {
        let previous = snapshot
        let wasLoaded = isLoaded
        if !isLoaded { isLoaded = true }
        if next != previous { snapshot = next }
        guard wasLoaded, let onEvent else { return }
        let nextState = displayState
        if previousState != nextState {
            onEvent(.stateChanged(from: previousState, to: nextState))
        }
        if next.interventions.count > previous.interventions.count, next.interventions.starts(with: previous.interventions) {
            next.interventions[previous.interventions.count...].forEach { onEvent(.intervention($0)) }
        }
        let known = Set(previous.evaluations.map(\.id))
        next.evaluations.filter { !known.contains($0.id) }.forEach { onEvent(.evaluation($0)) }
    }
}
