import AppKit
import SwiftUI

/// Window identifiers.
enum StudioWindows {
    static let main = "main"
    static let queue = "queue"
}

@main
struct NeuralBipedStudioApp: App {
    @State private var sounds: AppSounds
    @State private var studio: StudioModel

    init() {
        let sounds = AppSounds.live()
        _sounds = State(initialValue: sounds)
        _studio = State(initialValue: StudioModel.live(sounds: sounds))
    }

    var body: some Scene {
        Window("Neural Biped Studio", id: StudioWindows.main) {
            ContentView()
                .environment(studio)
                .tint(Theme.accent)
                .frame(minWidth: 960, minHeight: 640)
                .task {
                    // For checking both appearances without changing the system setting: NBS_APPEARANCE=dark or light.
                    switch ProcessInfo.processInfo.environment["NBS_APPEARANCE"] {
                    case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
                    case "light": NSApp.appearance = NSAppearance(named: .aqua)
                    default: break
                    }
                    studio.start()
                    await reportTestWindowIfRequested()
                }
        }
        // Fits a 1440 × 900 screen with the menu bar and Dock.
        .defaultSize(width: 1360, height: 840)
        .commands { StudioCommands(studio: studio) }

        Window("Training Queue", id: StudioWindows.queue) {
            QueueWindow()
                .environment(studio)
                .tint(Theme.accent)
        }
        .defaultSize(width: 760, height: 520)
        .keyboardShortcut("t", modifiers: [.command, .shift])

        Settings {
            SettingsView()
                .environment(studio)
                .environment(sounds)
                .tint(Theme.accent)
        }
    }

    /// The window server may only expose a thumbnail to another process.
    /// Report AppKit's layout in the isolated launch test, never a user's library.
    @MainActor private func reportTestWindowIfRequested() async {
        let process = ProcessInfo.processInfo
        guard process.environment["NBS_VERIFY_WINDOW"] == "1",
              let path = process.environment["NBS_LIBRARY_PATH"], path.hasPrefix("/") else { return }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        guard directory.lastPathComponent.hasPrefix("nbs-window-test-") else { return }
        let receipt = directory.appendingPathComponent(".window-\(process.processIdentifier).json")
        for _ in 0..<80 {
            do { try await Task.sleep(for: .milliseconds(100)) } catch { return }
            guard let window = NSApp.windows.first(where: { $0.isVisible && $0.canBecomeMain && $0.toolbar != nil }),
                  let view = window.contentView, view.bounds.width >= 960, view.bounds.height >= 640,
                  !view.subviews.isEmpty, FileManager.default.fileExists(atPath: path) else { continue }
            let dark = window.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            let info: [String: Any] = ["pid": process.processIdentifier, "appearance": dark ? "dark" : "light",
                                       "width": view.bounds.width, "height": view.bounds.height]
            do {
                let data = try JSONSerialization.data(withJSONObject: info, options: .sortedKeys)
                try data.write(to: receipt, options: .withoutOverwriting)
            } catch {
                NSLog("Window verification failed: %@", error.localizedDescription)
            }
            return
        }
    }
}

/// The About panel, with credits.
enum About {
    @MainActor static func show() {
        let credits = NSMutableAttributedString()
        let body: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
                                                   .foregroundColor: NSColor.secondaryLabelColor]
        credits.append(NSAttributedString(string: String(localized: "Train physics-based walking for bipeds on your Mac, and export it for game engines.\n\n"), attributes: body))
        credits.append(NSAttributedString(string: String(localized: "Physics by MuJoCo (Apache License 2.0). Learning with Metal Performance Shaders Graph and Accelerate."), attributes: body))
        NSApp.orderFrontStandardAboutPanel(options: [.credits: credits])
        NSApp.activate()
    }
}
