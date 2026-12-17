import AppKit
import SwiftUI

/// The empty state: what the app does, and the one step that starts the first run.
struct WelcomeView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        ZStack {
            StudioBackdrop()
            ScrollView {
                VStack(spacing: Theme.Space.extraLarge) {
                    VStack(spacing: Theme.Space.medium) {
                        Image(nsImage: NSApp.applicationIconImage)
                            .resizable().frame(width: 104, height: 104)
                            .shadow(color: .black.opacity(0.35), radius: 18, y: 10)
                            .accessibilityHidden(true)
                        Text("Neural Biped Studio")
                            .font(.largeTitle.weight(.bold))
                            .foregroundStyle(.white)
                        Text("Teach a physics character to walk, on your Mac.\nWatch it learn, check it against a fixed test, and export it for your game.")
                            .font(.title3).multilineTextAlignment(.center).foregroundStyle(.white.opacity(0.72))
                            .fixedSize(horizontal: false, vertical: true)
                    }

                    Button { studio.showNewProject = true } label: {
                        Label(studio.library.projects.isEmpty ? "Create Your First Project" : "New Project", systemImage: "plus")
                    }
                    .glassButton(prominent: true)
                    .controlSize(.extraLarge)
                    .keyboardShortcut(.defaultAction)
                    .help(String(localized: "Create a project, then press Train (⇧⌘N)"))

                    Button {
                        studio.showMotionImporter = true
                    } label: {
                        Label("Import Motion Reference…", systemImage: "figure.walk.motion")
                    }
                    .disabled(studio.isBusy)
                    .help("Open a .nbref file from Neural Motion Studio for read-only playback.")

                    HStack(alignment: .top, spacing: Theme.Space.medium) {
                        Step(number: 1, title: "Set up", detail: "Choose a task and rewards, or start from a reference stride.", symbol: "slider.horizontal.3")
                        Step(number: 2, title: "Train", detail: "Watch the character respond to commands. Check whether it can stand, walk and turn without assistance.", symbol: "figure.walk.motion")
                        Step(number: 3, title: "Export", detail: "Review the evaluation results before exporting a policy for Core ML or ONNX.", symbol: "shippingbox")
                    }
                    .frame(maxWidth: Theme.Size.contentMaxWidth)

                    if !studio.library.projects.isEmpty {
                        Text("Or select a project or run in the sidebar.")
                            .font(.callout).foregroundStyle(.white.opacity(0.6))
                    }
                }
                .padding(.horizontal, Theme.Space.huge)
                .padding(.vertical, Theme.Space.huge)
                .frame(maxWidth: .infinity)
            }
            .scrollIndicators(.hidden)
            .onStage()
        }
        .navigationTitle(Text("Welcome"))
    }
}

/// One step of the three-step story.
struct Step: View {
    let number: Int
    let title: LocalizedStringKey
    let detail: LocalizedStringKey
    let symbol: String

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            HStack {
                Image(systemName: symbol).font(.title2).foregroundStyle(.tint).accessibilityHidden(true)
                Spacer()
                Text(verbatim: "\(number)").font(.caption.weight(.bold)).foregroundStyle(.white.opacity(0.5)).accessibilityHidden(true)
            }
            Text(title).font(.headline).foregroundStyle(.white)
            Text(detail).font(.callout).foregroundStyle(.white.opacity(0.66)).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(Theme.Space.regular + Theme.Space.tight)
        .frame(maxWidth: .infinity, minHeight: 150, alignment: .topLeading)
        .glassSurface(.rect(cornerRadius: Theme.Radius.card))
        .accessibilityElement(children: .combine)
    }
}
