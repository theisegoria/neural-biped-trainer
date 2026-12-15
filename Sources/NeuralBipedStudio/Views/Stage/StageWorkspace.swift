import SwiftUI

/// The open run: the 3D stage fills the detail area on an always-dark backdrop that extends under the sidebar and
/// inspector, with floating Liquid Glass controls over it.
struct StageWorkspace: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        ZStack {
            StudioBackdrop()
            if studio.currentRun != nil {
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
                    if let session = studio.session {
                        if session.displayState == .reference {
                            Label(session.displayState.title, systemImage: session.displayState.symbol)
                                .font(.callout.weight(.semibold))
                                .padding(.horizontal, Theme.Space.regular).padding(.vertical, Theme.Space.small)
                                .glassSurface(.capsule, interactive: false)
                        } else { HealthPill(session: session) }
                    }
                    Spacer(minLength: Theme.Space.medium)
                    if studio.currentRun != nil { StageControls(options: studio.stageOptions) }
                }
                Spacer(minLength: 0)
                if studio.session != nil { TransportBar() }
            }
            .padding(Theme.Space.regular)
            .onStage()
        }
        .overlay {
            if studio.currentRun == nil, let project = studio.currentProject {
                ProjectReadyCard(project: project)
                    .padding(Theme.Space.regular)
                    .onStage()
            }
        }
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

/// A project with no run selected: what the next run will do, and how to start it.
struct ProjectReadyCard: View {
    @Environment(StudioModel.self) private var studio
    let project: ProjectGroup

    var body: some View {
        VStack(spacing: Theme.Space.medium) {
            Image(systemName: "figure.walk").font(.system(size: 40, weight: .light)).foregroundStyle(.tint).accessibilityHidden(true)
            Text(verbatim: project.name).font(.title2.weight(.semibold))
            Text("Set up the next run in the inspector, then train. Every run of this project is listed in the sidebar.")
                .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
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
            }
            .controlSize(.large)
        }
        .padding(Theme.Space.large)
        .frame(maxWidth: 520)
        .glassSurface(.rect(cornerRadius: Theme.Radius.panel))
    }
}
