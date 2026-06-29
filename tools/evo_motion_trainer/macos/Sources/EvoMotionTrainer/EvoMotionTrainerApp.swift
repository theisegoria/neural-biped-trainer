import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.appearance = NSAppearance(named: .darkAqua)
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        schedulePrimaryWindowRepair()
    }

    func applicationDidUpdate(_ notification: Notification) {
        repairPrimaryWindowFrameIfNeeded()
    }

    private func schedulePrimaryWindowRepair() {
        for delay in [0.0, 0.15, 0.5, 1.25] {
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                self.repairPrimaryWindowFrameIfNeeded()
            }
        }
    }

    @MainActor
    private func repairPrimaryWindowFrameIfNeeded() {
        guard let window = NSApp.windows.first(where: { $0.title == "Neural Biped Trainer" }) else { return }
        let minimumSize = NSSize(width: 1180, height: 760)
        let preferredSize = NSSize(width: 1440, height: 920)
        if window.isMiniaturized {
            window.deminiaturize(nil)
        }
        window.minSize = minimumSize
        guard window.frame.width < minimumSize.width || window.frame.height < minimumSize.height else { return }

        let screenFrame = window.screen?.visibleFrame ?? NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 920)
        let repairedSize = NSSize(
            width: min(preferredSize.width, screenFrame.width),
            height: min(preferredSize.height, screenFrame.height)
        )
        let origin = NSPoint(
            x: screenFrame.midX - repairedSize.width / 2,
            y: screenFrame.midY - repairedSize.height / 2
        )
        window.setFrame(NSRect(origin: origin, size: repairedSize), display: true)
        window.makeKeyAndOrderFront(nil)
    }
}

@main
struct EvoMotionTrainerApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var store = MotionTrainerStore()

    var body: some Scene {
        WindowGroup("Neural Biped Trainer", id: "main") {
            ContentView(store: store)
                .frame(minWidth: 1180, minHeight: 760)
                .preferredColorScheme(.dark)
        }
        .defaultSize(width: 1440, height: 920)
        .windowToolbarStyle(.unifiedCompact)
    }
}
