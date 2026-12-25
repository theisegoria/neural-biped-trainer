import Foundation
import NeuralBipedKit
import Observation

/// Every run on disk, grouped by project. Scans the library folder off the main thread and keeps itself current with
/// FSEvents: a change inside a run folder re-reads that run only; anything else rescans the library.
@MainActor @Observable final class RunLibrary {
    /// The default library: `~/Library/Application Support/Neural Biped Studio/Runs`.
    nonisolated static var defaultRoot: URL {
        URL.applicationSupportDirectory.appending(path: "Neural Biped Studio/Runs", directoryHint: .isDirectory)
    }

    private(set) var root: URL
    private(set) var projects: [ProjectGroup] = []
    /// Walk-trials pair folders, listed beside the runs (see `LibraryScanner.experiments(in:)`).
    private(set) var experiments: [ExperimentPair] = []
    private(set) var isScanning = false
    /// Whether the first scan has finished (until then the sidebar shows progress, not an empty state).
    private(set) var hasScanned = false
    var searchText = ""
    var sortOrder: RunSortOrder = .newest

    @ObservationIgnored private var watcher: FolderWatcher?
    @ObservationIgnored private var pendingPaths: Set<String> = []
    @ObservationIgnored private var pendingFullScan = false
    @ObservationIgnored private var refreshTask: Task<Void, Never>?
    @ObservationIgnored private var staleCheck: Task<Void, Never>?
    @ObservationIgnored private let watches: Bool

    /// - Parameter watch: watch the folder for changes (tests that drive `refresh` themselves pass false).
    init(root: URL = RunLibrary.defaultRoot, watch: Bool = true) {
        self.root = LibraryScanner.canonical(root)
        watches = watch
    }

    /// Every run, in every project.
    var runs: [RunSummary] { projects.flatMap(\.runs) }

    func run(id: RunSummary.ID) -> RunSummary? { runs.first { $0.id == id } }

    func experiment(id: ExperimentPair.ID) -> ExperimentPair? { experiments.first { $0.id == id } }

    /// The pair whose `seed-N` folder `run` is.
    func experiment(containing run: RunSummary) -> ExperimentPair? {
        let folder = run.url.deletingLastPathComponent().standardizedFileURL.path
        return experiments.first { $0.url.standardizedFileURL.path == folder }
    }

    /// The control pair the arm's `comparison.json` names, when it is in the library.
    func control(for arm: ExperimentPair) -> ExperimentPair? {
        guard let control = arm.comparison?.controlURL.map(LibraryScanner.canonical) else { return nil }
        return experiments.first { $0.url.standardizedFileURL.path == control.standardizedFileURL.path }
    }

    /// Experiments matching the search text (name, arm or project), sorted by name.
    var visibleExperiments: [ExperimentPair] {
        let query = searchText.trimmingCharacters(in: .whitespaces)
        guard !query.isEmpty else { return experiments }
        return experiments.filter { pair in
            [pair.name, pair.arm, pair.project].contains { $0?.localizedStandardContains(query) == true }
        }
    }

    /// Projects with their runs filtered by the search text and sorted by `sortOrder`. A project whose name matches
    /// keeps all its runs; projects with no matching run are dropped while searching.
    var visibleProjects: [ProjectGroup] {
        let query = searchText.trimmingCharacters(in: .whitespaces)
        return projects.compactMap { project in
            var group = project
            if !query.isEmpty, project.name.localizedStandardContains(query) == false {
                group.runs = project.runs.filter { $0.name.localizedStandardContains(query) || $0.state.title.localizedStandardContains(query) }
                if group.runs.isEmpty { return nil }
            }
            group.runs.sort(by: sortOrder.areInIncreasingOrder)
            return group
        }
    }

    /// Starts watching and runs the first scan. Creates the library folder if it does not exist.
    func start() {
        let root = root
        Task {
            await Task.detached { try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true) }.value
            if watches { startWatching() }
            await rescan()
        }
    }

    /// Points the library at another folder.
    func setRoot(_ url: URL) {
        watcher?.stop()
        watcher = nil
        root = LibraryScanner.canonical(url)
        projects = []
        experiments = []
        hasScanned = false
        start()
    }

    /// Rescans the whole library.
    func rescan() async {
        isScanning = true
        let root = root
        let (scanned, pairs) = await Task.detached { (LibraryScanner.scan(root), LibraryScanner.experiments(in: root)) }.value
        isScanning = false
        guard root == self.root else { return }
        projects = scanned
        if experiments != pairs { experiments = pairs }
        hasScanned = true
        scheduleStaleCheck()
    }

    /// Re-reads the runs containing `paths`; any path outside a known run folder triggers a full rescan.
    func refresh(paths: [String]) async {
        let known = Dictionary(runs.map { ($0.url.path, $0.project) }, uniquingKeysWith: { a, _ in a })
        var affected: [String: String] = [:]
        for path in paths {
            guard let run = Self.enclosingRun(of: path, in: known) else { await rescan(); return }
            affected[run] = known[run]
        }
        guard !affected.isEmpty else { return }
        let updates = await Task.detached {
            affected.map { path, project in (path, LibraryScanner.summary(of: URL(fileURLWithPath: path, isDirectory: true), project: project)) }
        }.value
        for (path, summary) in updates {
            guard let p = projects.firstIndex(where: { $0.runs.contains { $0.url.path == path } }),
                  let r = projects[p].runs.firstIndex(where: { $0.url.path == path }) else { continue }
            if var summary {
                // A full scan can change the loose group's display name while
                // the background read is in flight. Keep its current owner.
                summary.project = projects[p].name
                if projects[p].runs[r] != summary { projects[p].runs[r] = summary }
            } else {
                projects[p].runs.remove(at: r)
            }
        }
        scheduleStaleCheck()
    }

    /// The known run folder that is `path` or contains it.
    nonisolated static func enclosingRun(of path: String, in known: [String: String]) -> String? {
        var candidate = (path as NSString).standardizingPath
        while candidate.count > 1 {
            if known[candidate] != nil { return candidate }
            candidate = (candidate as NSString).deletingLastPathComponent
        }
        return nil
    }

    // MARK: Watching

    private func startWatching() {
        watcher = FolderWatcher(url: root) { [weak self] paths in
            Task { @MainActor in self?.enqueue(paths) }
        }
    }

    /// Coalesces bursts of events (a live run rewrites its status every second) into one refresh.
    private func enqueue(_ paths: [String]) {
        pendingPaths.formUnion(paths)
        guard refreshTask == nil else { return }
        refreshTask = Task {
            try? await Task.sleep(for: .milliseconds(150))
            let paths = Array(pendingPaths)
            pendingPaths.removeAll()
            refreshTask = nil
            await refresh(paths: paths)
        }
    }

    /// A helper that dies without writing a final status leaves no file event behind. While any run is live, re-read
    /// the live runs every few seconds so they turn "Interrupted" when their status goes stale.
    private func scheduleStaleCheck() {
        let live = runs.filter(\.state.isLive).map(\.url.path)
        guard !live.isEmpty else { staleCheck?.cancel(); staleCheck = nil; return }
        guard staleCheck == nil else { return }
        staleCheck = Task {
            try? await Task.sleep(for: .seconds(RunDisplayState.staleAfter / 2))
            staleCheck = nil
            guard !Task.isCancelled else { return }
            await refresh(paths: runs.filter(\.state.isLive).map(\.url.path))
        }
    }
}
