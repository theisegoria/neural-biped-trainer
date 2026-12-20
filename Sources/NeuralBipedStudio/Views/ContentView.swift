import SwiftUI
import UniformTypeIdentifiers

/// The main window: projects and runs in the sidebar; the stage, the comparison or the welcome screen in the detail;
/// the inspector on the trailing edge; run commands in the toolbar.
struct ContentView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        NavigationSplitView {
            SidebarView()
                .navigationSplitViewColumnWidth(min: 220, ideal: 270, max: 360)
        } detail: {
            DetailView()
        }
        .toolbar { RunToolbar() }
        .sheet(item: $studio.preflight) { _ in PreflightSheet() }
        .sheet(isPresented: $studio.showNewProject) { NewProjectSheet() }
        .fileImporter(isPresented: $studio.showMotionImporter,
                      allowedContentTypes: [UTType(filenameExtension: "nbref") ?? .data]) { result in
            switch result {
            case .success(let source):
                Task { await studio.importReference(source) }
            case .failure(let error):
                studio.report(StudioAlert(message: String(localized: "Could not open the motion reference."),
                                          recovery: error.localizedDescription))
            }
        }
        .confirmationDialog(deletionTitle, isPresented: Binding(get: { studio.pendingDeletion != nil },
                                                                set: { if !$0 { studio.pendingDeletion = nil } }),
                            presenting: studio.pendingDeletion) { run in
            Button("Move to Trash", role: .destructive) { studio.delete(run) }
            Button("Cancel", role: .cancel) { studio.pendingDeletion = nil }
        } message: { _ in
            Text("The run folder, with its checkpoints, charts and recordings, goes to the Trash. You can put it back from there.")
        }
    }

    private var deletionTitle: String {
        studio.pendingDeletion.map { String(localized: "Move \u{201C}\($0.name)\u{201D} to the Trash?") } ?? ""
    }
}

/// The detail column, chosen by the selection.
struct DetailView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        Group {
            if let experiment = studio.currentExperiment {
                ExperimentView(pair: experiment)
            } else if studio.isComparing {
                CompareView(runs: studio.selectedRuns)
            } else if studio.currentRun != nil || studio.currentProject != nil {
                StageWorkspace()
            } else {
                WelcomeView()
            }
        }
        .inspector(isPresented: $studio.showInspector) {
            // One width for every tab: the Setup and Export forms need about 360 points, and with a smaller minimum
            // the column changed width as the tab changed.
            InspectorView()
                .inspectorColumnWidth(min: 360, ideal: 360, max: 480)
        }
        .overlay(alignment: .top) { ErrorBanner() }
    }
}

/// Run commands, grouped: Train / Pause / Stop first, then Evaluate, Export and Queue, then the inspector toggle.
struct RunToolbar: ToolbarContent {
    @Environment(StudioModel.self) private var studio
    @Environment(\.openWindow) private var openWindow

    var body: some ToolbarContent {
        ToolbarItemGroup(placement: .primaryAction) {
            let train = studio.availability(.train)
            // The one command a new user needs carries its name; the rest are standard transport symbols.
            Button { studio.train() } label: { Label("Train", systemImage: "play.fill").labelStyle(.titleAndIcon) }
                .buttonStyle(.glassProminent)
                .disabled(!train.isEnabled)
                .help(train.reason ?? String(localized: "Start or resume training (⌘R)"))
            let resume = studio.availability(.resume)
            if resume.isEnabled {
                Button { studio.resume() } label: { Label("Resume", systemImage: "playpause.fill") }
                    .help(String(localized: "Resume training (⌥⌘P)"))
            } else {
                let pause = studio.availability(.pause)
                Button { studio.pause() } label: { Label("Pause", systemImage: "pause.fill") }
                    .disabled(!pause.isEnabled)
                    .help(pause.reason ?? String(localized: "Pause training; the helper keeps the run in memory (⌥⌘P)"))
            }
            let stop = studio.availability(.stop)
            Button { studio.stop() } label: { Label("Stop", systemImage: "stop.fill") }
                .disabled(!stop.isEnabled)
                .help(stop.reason ?? String(localized: "Write a checkpoint and stop (⌘.)"))
        }
        ToolbarSpacer(.fixed, placement: .primaryAction)
        ToolbarItemGroup(placement: .primaryAction) {
            let evaluate = studio.availability(.evaluate)
            Button { studio.evaluate() } label: { Label("Evaluate", systemImage: "checklist") }
                .disabled(!evaluate.isEnabled)
                .help(evaluate.reason ?? String(localized: "Run the evaluation suite now (⇧⌘E)"))
            let export = studio.availability(.export)
            Button { studio.inspectorTab = .export; studio.showInspector = true } label: { Label("Export", systemImage: "square.and.arrow.up") }
                .disabled(!export.isEnabled)
                .help(export.reason ?? String(localized: "Export the policy for a game engine (⌘E)"))
            Button { openWindow(id: StudioWindows.queue) } label: { Label("Queue", systemImage: "list.number") }
                .badge(studio.queue.jobs.filter(\.isActive).count)
                .help(String(localized: "Show the training queue (⇧⌘T)"))
        }
        ToolbarSpacer(.fixed, placement: .primaryAction)
        ToolbarItem(placement: .primaryAction) {
            Button { studio.showInspector.toggle() } label: { Label("Inspector", systemImage: "sidebar.trailing") }
                .help(String(localized: "Show or hide the inspector (⌥⌘I)"))
        }
    }
}

/// Errors stay on screen, one under another, until dismissed.
struct ErrorBanner: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        VStack(spacing: Theme.Space.small) {
            ForEach(studio.errors) { alert in
                HStack(alignment: .firstTextBaseline, spacing: Theme.Space.medium) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.caution).accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                        Text(verbatim: alert.message).font(.callout.weight(.semibold))
                        if let recovery = alert.recovery {
                            Text(verbatim: recovery).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    Button { studio.dismiss(alert) } label: { Image(systemName: "xmark") }
                        .buttonStyle(.borderless)
                        .help(String(localized: "Dismiss"))
                        .accessibilityLabel(Text("Dismiss"))
                }
                .padding(.horizontal, Theme.Space.regular)
                .padding(.vertical, Theme.Space.medium)
                .frame(maxWidth: 620)
                .glassSurface(.rect(cornerRadius: Theme.Radius.control))
                .accessibilityElement(children: .combine)
                .transition(.move(edge: .top).combined(with: .opacity))
            }
        }
        .padding(Theme.Space.regular)
        .themeAnimation(value: studio.errors)
    }
}
