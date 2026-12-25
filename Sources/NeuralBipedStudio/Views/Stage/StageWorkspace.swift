import NeuralBipedKit
import SwiftUI

/// The open run: the 3D stage fills the detail area on an always-dark backdrop that extends under the sidebar and
/// inspector, with floating Liquid Glass controls over it.
struct StageWorkspace: View {
    @Environment(StudioModel.self) private var studio
    @State private var setupSurface = StudioRunSettings.TaskSettings.Terrain.flat

    private var setup: SetupRequest? {
        guard studio.currentProject != nil, let editor = studio.editable,
              editor.target.isEditable, let name = editor.shownCharacter else { return nil }
        switch editor.target {
        case .project where studio.currentRun == nil: break
        case .draftRun(let url) where studio.session?.url == url && studio.session?.displayState == .draft: break
        default: return nil
        }
        return SetupRequest(name: name, settings: editor.settings, selectedSurface: setupSurface)
    }

    var body: some View {
        ZStack {
            StudioBackdrop()
            if let setup {
                SetupStage(request: setup).ignoresSafeArea()
            } else if studio.currentRun != nil {
                StageView(stage: studio.stage)
                    .ignoresSafeArea()
                    .accessibilityLabel(Text("Stage"))
                    .accessibilityValue(Text(stageDescription))
            }
        }
        // Everything that floats on the stage is an overlay, so none of it sets the window's minimum size. Laid out
        // in the stack, the project card's wrapping text asked for 1,460 points of height at the narrowest width,
        // taller than the screen, and the whole window was then laid out at that height with the sidebar rows and
        // inspector tabs pushed out of view; the run's controls asked for 485 points of width in the same way.
        .overlay {
            VStack(spacing: Theme.Space.medium) {
                HStack(alignment: .top, spacing: Theme.Space.medium) {
                    if let setup {
                        HStack(spacing: Theme.Space.small) {
                            Label("Setup pose", systemImage: "figure.stand")
                                .help("Neutral starting pose before training")
                            if setup.mixed {
                                Picker("Preview surface", selection: $setupSurface) {
                                    ForEach(SetupRequest.surfaces) { surface in
                                        Text(surface.title).tag(surface)
                                    }
                                }
                                .labelsHidden().pickerStyle(.menu).fixedSize()
                                .help("Inspect a course without changing the training settings")
                            } else {
                                Text(setup.surface.title).foregroundStyle(.secondary)
                            }
                        }
                        .font(.callout.weight(.medium))
                        .padding(.horizontal, Theme.Space.regular).padding(.vertical, Theme.Space.small)
                        .glassSurface(.capsule, interactive: setup.mixed)
                    } else if let session = studio.session {
                        if session.displayState == .reference {
                            Label(session.displayState.title, systemImage: session.displayState.symbol)
                                .font(.callout.weight(.semibold))
                                .padding(.horizontal, Theme.Space.regular).padding(.vertical, Theme.Space.small)
                                .glassSurface(.capsule, interactive: false)
                        } else { HealthPill(session: session) }
                    }
                    Spacer(minLength: Theme.Space.medium)
                    if setup != nil || studio.currentRun != nil { StageControls(options: studio.stageOptions) }
                }
                Spacer(minLength: 0)
                if setup == nil, studio.session != nil { TransportBar() }
            }
            .padding(Theme.Space.regular)
            .onStage()
        }
        .overlay(alignment: .bottom) {
            if studio.currentRun == nil, let project = studio.currentProject {
                ProjectReadyCard(project: project)
                    .padding(Theme.Space.regular)
                    .onStage()
            }
        }
        .background(StageVisibility(studio: studio))
        .onChange(of: studio.stage.isPaused) { studio.updateLivePreview() }
        .onAppear {
            studio.stageOptions.applyOverlays(to: studio.stage)
            studio.stageOptions.applyCamera(to: studio.stage)
            studio.stage.bodyStyle = studio.settings.bodyStyle
        }
        .onChange(of: studio.settings.bodyStyle) { studio.stage.bodyStyle = studio.settings.bodyStyle }
        .onChange(of: studio.stageOptions.camera) { studio.stageOptions.applyCamera(to: studio.stage) }
        .onChange(of: studio.stageOptions.cameraResetRequest) { studio.stage.resetCamera() }
        .onChange(of: overlayState) { studio.stageOptions.applyOverlays(to: studio.stage) }
        .navigationTitle(studio.currentRun?.name ?? studio.currentProject?.name ?? "")
        .navigationSubtitle(subtitle)
    }

    /// The overlay switches as one value, so one `onChange` covers them all.
    private var overlayState: [Bool] { StageOptions.Overlay.allCases.map(studio.stageOptions.isOn) }

    private var subtitle: String {
        guard let run = studio.currentRun else { return studio.currentProject == nil ? "" : String(localized: "Project") }
        return "\(run.project) — \(studio.session?.displayState.title ?? run.state.title)"
    }

    private var stageDescription: String {
        guard let header = studio.stage.header else { return String(localized: "No character loaded") }
        return String(localized: "\(header.bodyNames.count) bodies")
    }
}

/// Only geometry changes rebuild a setup pose. Scrubbing a reward weight leaves the
/// camera, scene and compiled character alone.
struct SetupRequest: Equatable, Sendable {
    typealias Surface = StudioRunSettings.TaskSettings.Terrain
    static let surfaces: [Surface] = [.flat, .uneven, .rampUp, .rampDown, .stairsUp, .stairsDown]
    let name: String
    let surface: Surface
    let mixed: Bool
    let terrain: BipedEnvironmentConfiguration.Terrain?

    init(name: String, settings: StudioRunSettings, selectedSurface: Surface) {
        self.name = name
        let task = settings.task
        mixed = task.terrain == .mixed
        surface = mixed ? selectedSurface : task.terrain
        if surface == .rough {
            terrain = .init(amplitude: task.terrainRoughness, seed: task.layoutSeed ?? settings.seed)
        } else if let kind = BipedEnvironmentConfiguration.Terrain.Kind(rawValue: surface.rawValue) {
            terrain = .course(kind, seed: task.layoutSeed ?? 0)
        } else {
            terrain = nil
        }
    }
}

/// Deliberately separate from the player and viewer. A late reset can never replace
/// live frames, become an exported movie, or overwrite an open run.
private struct SetupStage: View {
    @Environment(StudioModel.self) private var studio
    let request: SetupRequest
    @State private var stage = StageModel()
    @State private var displayed: SetupRequest?
    @State private var error: String?

    var body: some View {
        ZStack {
            if stage.hasFrame {
                StageView(stage: stage)
                    .accessibilityLabel("Setup pose")
                    .accessibilityValue(request.surface.title)
            }
            if displayed != request {
                if let error {
                    Text(error).font(.callout).padding().glassSurface(.rect(cornerRadius: Theme.Radius.panel))
                } else { ProgressView().controlSize(.small) }
            }
        }
        .task(id: request) { await load(request) }
        .onChange(of: studio.settings.bodyStyle) { stage.bodyStyle = studio.settings.bodyStyle }
        .onChange(of: studio.stageOptions.camera) { studio.stageOptions.applyCamera(to: stage) }
        .onChange(of: studio.stageOptions.cameraResetRequest) { frameCourse() }
        .onChange(of: StageOptions.Overlay.allCases.map(studio.stageOptions.isOn)) {
            studio.stageOptions.applyOverlays(to: stage)
        }
    }

    private func frameCourse() {
        stage.resetCamera()
        let course = request.terrain?.kind != nil
        stage.camera.pitch = course ? 0.31 : 0.135
        stage.camera.yaw = course ? 1.125 * .pi : 0.75 * .pi
        stage.camera.distance = course ? 5.0 : 4.15
        stage.camera.anchor = [0, stage.frame.map { StageAxes.stage($0.centerOfMass).y } ?? 0.9, 0]
        stage.camera.panOffset.x = course ? 0.84 : 0
        studio.stageOptions.applyCamera(to: stage)
    }

    private func load(_ input: SetupRequest) async {
        error = nil
        guard input != displayed else { return }
        do {
            if displayed != nil { try await Task.sleep(for: .milliseconds(90)) }
            let pose = try await Task.detached(priority: .userInitiated) {
                try BipedTrainingTask.setupPreview(character: input.name, terrain: input.terrain)
            }.value
            try Task.checkCancellation()
            let reframe = displayed == nil || (displayed?.terrain?.kind != nil) != (input.terrain?.kind != nil)
            stage.smoothing = false
            stage.bodyStyle = studio.settings.bodyStyle
            stage.header = pose.header
            stage.showSurface(pose.surface)
            stage.history.removeAll()
            stage.frame = pose.frame
            studio.stageOptions.applyOverlays(to: stage)
            if reframe { frameCourse() }
            else { stage.camera.anchor.y = StageAxes.stage(pose.frame.centerOfMass).y }
            displayed = input
        } catch {
            guard !Task.isCancelled else { return }
            displayed = nil
            stage.frame = nil
            self.error = error.localizedDescription
        }
    }
}

/// A project with no run selected: what the next run will do, and how to start it.
struct ProjectReadyCard: View {
    @Environment(StudioModel.self) private var studio
    let project: ProjectGroup

    var body: some View {
        VStack(spacing: Theme.Space.small) {
            Text(verbatim: project.name).font(.headline).lineLimit(1)
            HStack(spacing: Theme.Space.small) {
                let train = studio.availability(.train)
                Button { studio.train() } label: { Label("Train", systemImage: "play.fill") }
                    .glassButton(prominent: true)
                    .disabled(!train.isEnabled)
                    .help(train.reason ?? String(localized: "Start a run with these settings (⌘R)"))
                Button { studio.inspectorTab = .setup; studio.showInspector = true } label: { Label("Setup", systemImage: "slider.horizontal.3") }
                    .glassButton()
                Button { studio.enqueueCurrentProject() } label: { Label("Add to Queue", systemImage: "text.badge.plus") }
                    .glassButton()
                    .disabled(!studio.canUseCurrentProject || !studio.queue.canEdit)
            }
            .controlSize(.regular)
        }
        .padding(Theme.Space.medium)
        .frame(maxWidth: 520)
        .glassSurface(.rect(cornerRadius: Theme.Radius.panel))
    }
}

/// A background scene can still be visible alongside another app. Only
/// suspend live frames once the actual stage window has been covered.
private struct StageVisibility: NSViewRepresentable {
    let studio: StudioModel
    func makeNSView(context: Context) -> Probe { Probe() }
    func updateNSView(_ view: Probe, context: Context) {
        if view.studio !== studio { view.studio = studio; view.schedule() }
    }

    final class Probe: NSView {
        weak var studio: StudioModel?
        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            let center = NotificationCenter.default
            center.removeObserver(self, name: NSWindow.didChangeOcclusionStateNotification, object: nil)
            if let window {
                center.addObserver(self, selector: #selector(schedule),
                                   name: NSWindow.didChangeOcclusionStateNotification, object: window)
            }
            schedule()
        }
        override func viewDidHide() { super.viewDidHide(); schedule() }
        override func viewDidUnhide() { super.viewDidUnhide(); schedule() }
        @objc func schedule() {
            Task { @MainActor [weak self, weak studio] in
                let visible = self?.window?.occlusionState.contains(.visible) == true
                studio?.setStageVisible(visible && self?.isHiddenOrHasHiddenAncestor == false)
            }
        }
    }
}
