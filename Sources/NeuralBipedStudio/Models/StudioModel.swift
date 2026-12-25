import AppKit
import Foundation
import NeuralBipedKit
import Observation

@MainActor @Observable
final class HardwarePresetModel {
    private let presetURL: URL
    private(set) var preset: HardwarePreset?

    init(presetURL: URL = HardwarePreset.defaultURL) {
        self.presetURL = presetURL
        preset = HardwarePreset.load(from: presetURL)
    }
    private(set) var running = false

    func measure(helper: HelperClient, runs: [URL]) async throws {
        guard !running else { return }
        running = true
        defer { running = false }
        let report = try await helper.benchmark(checking: runs)
        guard let saved = HardwarePreset.load(from: presetURL), saved.threadCount == report.recommended.threadCount else {
            throw BipedError(String(localized: "The benchmark finished but its preset could not be read."))
        }
        preset = saved
    }
}

/// A sidebar row: a project, or one of its runs.
enum SidebarItem: Hashable, Sendable {
    case project(String)
    case run(String)
    /// A walk-trials pair folder (`ExperimentPair.id`).
    case experiment(String)
}

/// An error kept on screen until it is dismissed.
struct StudioAlert: Identifiable, Equatable, Sendable {
    var id = UUID()
    var message: String
    var recovery: String?

    init(message: String, recovery: String? = nil) {
        self.message = message
        self.recovery = recovery
    }

    init(_ error: HelperError) { self.init(message: error.message, recovery: error.recovery) }
}

/// The inspector's tabs.
enum InspectorTab: String, CaseIterable, Identifiable, Sendable {
    case setup, training, evaluation, export
    var id: Self { self }
    var title: String {
        switch self {
        case .setup: String(localized: "Setup")
        case .training: String(localized: "Training")
        case .evaluation: String(localized: "Evaluation")
        case .export: String(localized: "Export")
        }
    }
    var symbol: String {
        switch self {
        case .setup: "slider.horizontal.3"
        case .training: "chart.xyaxis.line"
        case .evaluation: "checklist"
        case .export: "shippingbox"
        }
    }
}

/// Where the stage's frames come from.
enum StageSource: String, CaseIterable, Identifiable, Sendable {
    case live, recording
    var id: Self { self }
    var title: String { self == .live ? String(localized: "Live") : String(localized: "Recording") }
}

/// The app's coordinator: the library, the open run, the helper, the stage's feeds, the queue, and the commands that
/// tie them together. Owned by the app scene; views read it from the environment.
@MainActor @Observable final class StudioModel {
    let hardwarePreset = HardwarePresetModel()
    let library: RunLibrary
    let settings: AppSettings
    let queue: TrainingQueue
    let stage = StageModel()
    let stageOptions = StageOptions()
    let viewer = ViewerClient()
    let player = RecordingPlayer()
    @ObservationIgnored let helper: HelperClient
    @ObservationIgnored let sounds: SoundPlaying
    @ObservationIgnored let notifier: Notifying
    @ObservationIgnored let preflightChecker: PreflightChecking
    @ObservationIgnored let viewerTransport: @MainActor (URL) -> any ViewerTransport

    var selection: Set<SidebarItem> = [] { didSet { if selection != oldValue { selectionChanged() } } }
    private(set) var session: RunSession?
    var inspectorTab: InspectorTab = .training
    var showInspector = true
    var stageSource: StageSource = .live
    @ObservationIgnored private var stageVisible = true

    func setStageVisible(_ visible: Bool) {
        guard stageVisible != visible else { return }
        stageVisible = visible
        session?.setVisible(visible)
        player.setVisible(visible)
        updateLivePreview()
    }

    func updateLivePreview() {
        guard stageSource == .live, let session, session.displayState.isLive else {
            viewer.stop()
            return
        }
        viewer.layoutSeed = session.settings?.task.terrain == .mixed ? session.settings?.task.layoutSeed : nil
        viewer.follow(viewerTransport(session.url), stage: stage, visible: stageVisible)
    }
    var errors: [StudioAlert] = []
    /// A command is on its way to the helper for the open run.
    var isBusy = false
    var processingRuns = Set<URL>()
    let exportStorage: URL
    var exports: [QueuedExport] = []
    @ObservationIgnored var dispatchedExport: UUID?
    @ObservationIgnored var exportTask: Task<Void, Never>?
    var exportRevision: [URL: Int] = [:]
    /// The pre-flight sheet, while it is up.
    var preflight: PreflightRequest?
    /// The new-project sheet, while it is up.
    var showNewProject = false
    var showMotionImporter = false
    /// The run waiting for delete confirmation.
    var pendingDeletion: RunSummary?
    /// The settings the Setup tab edits, and where they are saved.
    var editable: EditableSettings?
    var projectIssue: String?
    @ObservationIgnored var projectEditor: ProjectEditor?
    @ObservationIgnored var settingsSaveTarget: EditableSettings.Target?

    @ObservationIgnored var eventTask: Task<Void, Never>?
    @ObservationIgnored var settingsSave: Task<Void, Never>?
    /// An evaluation the user asked for, so its result gets a sound.
    @ObservationIgnored var awaitingEvaluation: Set<String> = []

    init(library: RunLibrary, settings: AppSettings, queue: TrainingQueue, helper: HelperClient,
         sounds: SoundPlaying = SilentSounds(), notifier: Notifying = SilentNotifier(),
         preflight: PreflightChecking? = nil, exportStorage: URL? = nil,
         viewerTransport: @escaping @MainActor (URL) -> any ViewerTransport = { SocketViewerTransport(path: RunLayout.viewerSocket(for: $0).path) }) {
        self.exportStorage = exportStorage ?? library.root.appendingPathComponent(".queued-exports", isDirectory: true)
        self.library = library
        self.settings = settings
        self.queue = queue
        self.helper = helper
        self.sounds = sounds
        self.notifier = notifier
        self.viewerTransport = viewerTransport
        let helperOverride = settings.helperPath
        preflightChecker = preflight ?? LocalPreflight(helper: { HelperLocator.locate(override: helperOverride) })
        library.sortOrder = settings.sortOrder
        stageOptions.camera = settings.defaultCamera
        stageOptions.showContacts = settings.showContactsByDefault
    }

    /// The live app: the default library (or the chosen one), the bundled helper, sounds and notifications.
    static func live(sounds: AppSounds) -> StudioModel {
        let settings = AppSettings()
        let override = settings.helperPath
        let helper = HelperClient(executable: { HelperLocator.locate(override: override) },
                                  searched: { HelperLocator.candidates(override: override).map(\.path) })
        let isolated = !(ProcessInfo.processInfo.environment["NBS_LIBRARY_PATH"] ?? "").isEmpty
        let queueStorage = isolated ? settings.libraryURL.appendingPathComponent(".training-queue.json") : TrainingQueue.defaultStorage
        return StudioModel(library: RunLibrary(root: settings.libraryURL), settings: settings,
                           queue: TrainingQueue(storage: queueStorage), helper: helper,
                           sounds: sounds, notifier: SystemNotifier(),
                           exportStorage: isolated ? nil : queueStorage.deletingLastPathComponent().appendingPathComponent("Export Requests"))
    }

    /// Starts the library scan, loads the queue and follows the helper's events.
    func start() {
        library.start()
        Task { await queue.load() }
        followHelperEvents()
        loadExports()
    }

    // MARK: Selection

    var selectedRuns: [RunSummary] {
        selection.compactMap { item in if case .run(let id) = item { library.run(id: id) } else { nil } }
            .sorted { $0.created < $1.created }
    }

    /// The one selected run, when exactly one is selected.
    var currentRun: RunSummary? {
        guard selection.count == 1, case .run(let id)? = selection.first else { return nil }
        return library.run(id: id)
    }

    /// The selected project, or the project of the selected run.
    var currentProject: ProjectGroup? {
        if selection.count == 1, case .project(let id)? = selection.first { return library.projects.first { $0.id == id } }
        if let run = currentRun { return library.projects.first { $0.name == run.project } }
        return nil
    }

    /// Two to four runs selected: the detail shows the comparison.
    var isComparing: Bool { (2...4).contains(selectedRuns.count) && selection.allSatisfy { if case .run = $0 { true } else { false } } }

    /// The experiment selected on its own, if any.
    var currentExperiment: ExperimentPair? {
        guard selection.count == 1, case .experiment(let id)? = selection.first else { return nil }
        return library.experiment(id: id)
    }

    var commandContext: RunCommandContext {
        let selectionKind: RunCommandContext.Selection
        if let session, currentRun != nil {
            selectionKind = .run(state: session.displayState, helperReachable: session.isHelperReachable,
                                 hasCheckpoint: session.snapshot.hasCheckpoint)
        } else if selection.count > 1 {
            selectionKind = .several
        } else if currentProject != nil {
            selectionKind = .project
        } else {
            selectionKind = .nothing
        }
        let draftErrors = editable.map { $0.target.isEditable && $0.settings.hasErrors } ?? false
        return RunCommandContext(selection: selectionKind, isBusy: isBusy || (currentRun.map { processingRuns.contains($0.url) } ?? false), settingsHaveErrors: draftErrors)
    }

    func availability(_ command: RunCommand) -> CommandAvailability {
        if (command == .train || command == .resume || command == .evaluate), exports.contains(where: { $0.state == .exporting }) {
            return .disabled(String(localized: "The policy export is running."))
        }
        if command == .train || command == .resume {
            if command == .train, let issue = session?.draftSaveIssue { return .disabled(issue) }
            if currentRun != nil, session?.isLoaded != true || session?.settings == nil {
                return .disabled(String(localized: "Wait for readable run settings before starting training."))
            }
            if currentRun == nil, currentProject != nil, !canUseCurrentProject {
                return .disabled(projectIssue ?? String(localized: "Wait for the project settings to load."))
            }
        }
        return commandContext.availability(command)
    }

    private func selectionChanged() {
        let run = currentRun
        if run?.state == .reference { inspectorTab = .setup }
        if session?.url != run?.url { openSession(run) }
        loadEditableSettings()
    }

    // MARK: The open run

    private func openSession(_ run: RunSummary?) {
        session?.close()
        session = nil
        viewer.stop()
        player.unload()
        stage.isPaused = false
        stage.header = nil
        stage.showSurface(nil)
        stage.frame = nil
        guard let run else { return }
        let helper = self.helper
        let session = RunSession(url: run.url, helperReachability: { await helper.isReachable($0) })
        session.onEvent = { [weak self, weak session] event in
            guard let self, let session else { return }
            self.handle(event, in: session)
        }
        self.session = session
        session.setVisible(stageVisible)
        Task {
            // Reselecting a draft must observe the completion of its earlier edit.
            if settingsSaveTarget == .draftRun(run.url) { await settingsSave?.value }
            guard self.session === session else { return }
            await session.open()
            guard self.session === session else { return }
            await self.connectStage(to: session)
            self.loadEditableSettings()
        }
    }

    /// Live runs show the viewer socket; others replay their recording. Live frames come from training, which is
    /// always on the run's terrain when it has one.
    func connectStage(to session: RunSession) async {
        session.isHelperReachable = await helper.isReachable(session.url)
        guard self.session === session else { return }
        if session.displayState.isLive {
            stageSource = .live
            player.unload()
            stage.showSurface(RunConfigurationMapping.surface(in: session.url))
            updateLivePreview()
        } else {
            viewer.stop()
            stageSource = .recording
            await player.load(run: session.url, into: stage)
        }
    }

    func setStageSource(_ source: StageSource) {
        guard let session else { return }
        stageSource = source
        switch source {
        case .live:
            player.unload()
            stage.showSurface(RunConfigurationMapping.surface(in: session.url))
            updateLivePreview()
        case .recording:
            stage.isPaused = false
            viewer.stop()
            Task {
                guard self.session === session, stageSource == .recording else { return }
                await player.load(run: session.url, into: stage)
            }
        }
    }

    // MARK: Errors

    func report(_ error: HelperError) {
        report(StudioAlert(error))
    }

    func report(_ alert: StudioAlert) {
        errors.append(alert)
        sounds.play(.error)
    }

    func dismiss(_ alert: StudioAlert) { errors.removeAll { $0.id == alert.id } }

    /// Runs `body` with the busy flag set, so commands cannot overlap.
    func busy(_ body: () async -> Void) async {
        isBusy = true
        await body()
        isBusy = false
    }

    // MARK: Library actions

    func revealInFinder(_ run: RunSummary) { NSWorkspace.shared.activateFileViewerSelecting([run.url]) }

    /// Asks for confirmation (if the setting says so), then moves the run to the Trash.
    func requestDeletion(_ run: RunSummary) {
        if settings.confirmDelete { pendingDeletion = run } else { delete(run) }
    }

    func delete(_ run: RunSummary) {
        pendingDeletion = nil
        guard !run.state.isLive else {
            report(StudioAlert(message: String(localized: "\(run.name) is training."), recovery: String(localized: "Stop the run before deleting it.")))
            return
        }
        selection.remove(.run(run.id))
        Task {
            let result = await Task.detached { Result { try RunFolders.trash(run.url) } }.value
            if case .failure(let error) = result {
                report(StudioAlert(message: String(localized: "\(run.name) could not be moved to the Trash."), recovery: error.localizedDescription))
            }
            await library.rescan()
        }
    }

    /// A new draft run in the same project with this run's settings, selected for editing.
    func duplicateSettings(of run: RunSummary) {
        Task {
            let project = run.url.deletingLastPathComponent()
            let result = await Task.detached { () -> Result<URL, Error> in
                Result {
                    guard let settings = RunConfigurationMapping.read(from: run.url) else {
                        throw BipedError(String(localized: "Wait for readable run settings before starting training."))
                    }
                    return try RunFolders.createRun(in: project, settings: settings,
                                                    character: RunConfigurationMapping.character(in: run.url))
                }
            }.value
            switch result {
            case .success(let url):
                await library.rescan()
                selection = [.run(url.path)]
                inspectorTab = .setup
            case .failure(let error):
                report(StudioAlert(message: String(localized: "The settings could not be duplicated."), recovery: error.localizedDescription))
            }
        }
    }

    func newProject(named name: String) {
        let root = library.root
        Task {
            let result = await Task.detached { Result { try RunFolders.createProject(named: name, in: root) } }.value
            switch result {
            case .success(let url):
                await library.rescan()
                selection = [.project(url.lastPathComponent)]
                inspectorTab = .setup
            case .failure(let error):
                report(StudioAlert(message: String(localized: "The project could not be created."), recovery: error.localizedDescription))
            }
        }
    }
}
