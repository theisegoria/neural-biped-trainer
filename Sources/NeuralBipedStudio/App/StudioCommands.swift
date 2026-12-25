import SwiftUI

/// The menu bar. Every toolbar action is here too, with its shortcut, enabled by the same rules.
struct StudioCommands: Commands {
    let studio: StudioModel
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandGroup(replacing: .appInfo) {
            Button("About Neural Biped Studio") { About.show() }
        }
        CommandGroup(replacing: .newItem) {
            Button("New Project…") { studio.showNewProject = true }.keyboardShortcut("n", modifiers: [.command, .shift])
            Button("New Run") { studio.newRun() }.keyboardShortcut("n")
                .disabled(!studio.canCreateRun)
        }
        CommandGroup(replacing: .saveItem) {}
        CommandGroup(replacing: .importExport) {
            Button("Import Motion Reference…") { studio.showMotionImporter = true }
                .keyboardShortcut("i", modifiers: [.command, .shift])
                .disabled(studio.isBusy)
            Button("Export Policy…") { studio.inspectorTab = .export; studio.showInspector = true }
                .keyboardShortcut("e")
                .disabled(!studio.availability(.export).isEnabled)
        }
        CommandMenu("Training") {
            Button("Train") { studio.train() }.keyboardShortcut("r").disabled(!studio.availability(.train).isEnabled)
            if studio.availability(.resume).isEnabled {
                Button("Resume") { studio.resume() }.keyboardShortcut("p", modifiers: [.command, .option])
            } else {
                Button("Pause") { studio.pause() }.keyboardShortcut("p", modifiers: [.command, .option])
                    .disabled(!studio.availability(.pause).isEnabled)
            }
            Button("Start Over") { studio.startOver() }.disabled(!studio.availability(.startOver).isEnabled)
            Button("Stop") { studio.stop() }.keyboardShortcut(".").disabled(!studio.availability(.stop).isEnabled)
            Divider()
            Button("Evaluate Now") { studio.evaluate() }.keyboardShortcut("e", modifiers: [.command, .shift])
                .disabled(!studio.availability(.evaluate).isEnabled)
            Divider()
            Button("Add Project to Queue") { studio.enqueueCurrentProject() }.disabled(!studio.canUseCurrentProject || !studio.queue.canEdit)
            Button("Training Queue") { openWindow(id: StudioWindows.queue) }
        }
        CommandMenu("Playback") {
            Button(studio.player.isPlaying ? "Pause Playback" : "Play Recording") { studio.player.togglePlayback() }
                .disabled(studio.stageSource != .recording || studio.player.frameCount < 2)
            Button("Previous Frame") { studio.player.step(by: -1) }.keyboardShortcut(.leftArrow, modifiers: [.command, .option])
                .disabled(studio.stageSource != .recording || studio.player.frameCount == 0)
            Button("Next Frame") { studio.player.step(by: 1) }.keyboardShortcut(.rightArrow, modifiers: [.command, .option])
                .disabled(studio.stageSource != .recording || studio.player.frameCount == 0)
            Divider()
            Picker("Camera", selection: Binding(get: { studio.stageOptions.camera }, set: { studio.stageOptions.camera = $0 })) {
                ForEach(Array(StageOptions.Camera.allCases.enumerated()), id: \.element) { i, camera in
                    Text(camera.title).tag(camera).keyboardShortcut(KeyEquivalent(Character("\(i + 1)")), modifiers: [.command])
                }
            }
            Button("Reset Camera") { studio.stageOptions.resetCamera() }.keyboardShortcut("0")
            Menu("Overlays") {
                ForEach(Array(StageOptions.Overlay.allCases.enumerated()), id: \.element) { i, overlay in
                    Toggle(overlay.title, isOn: Binding(get: { studio.stageOptions.isOn(overlay) }, set: { studio.stageOptions.set(overlay, $0) }))
                        .keyboardShortcut(KeyEquivalent(Character("\(i + 1)")), modifiers: [.command, .option])
                }
            }
        }
        CommandGroup(after: .toolbar) {
            Button(studio.showInspector ? "Hide Inspector" : "Show Inspector") { studio.showInspector.toggle() }
                .keyboardShortcut("i", modifiers: [.command, .option])
            ForEach(Array(InspectorTab.allCases.enumerated()), id: \.element) { i, tab in
                Button(tab.title) { studio.inspectorTab = tab; studio.showInspector = true }
                    .keyboardShortcut(KeyEquivalent(Character("\(i + 1)")), modifiers: [.command, .control])
            }
            Divider()
        }
    }
}
