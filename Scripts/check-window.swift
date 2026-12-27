// Run with swift Scripts/check-window.swift /path/to/Studio.app /new/evidence/folder
import AppKit
import Foundation

struct WindowCheckFailure: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

struct WindowReceipt: Decodable {
    let pid: Int32
    let appearance: String
    let width, height: Double
}

@MainActor func verifyWindows() async throws {
    guard CommandLine.arguments.count == 3 else { throw WindowCheckFailure("Supply a Release app and a new output directory.") }
    let appURL = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true).standardizedFileURL
    let output = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true).standardizedFileURL
    guard let identifier = Bundle(url: appURL)?.bundleIdentifier,
          identifier == "io.github.theisegoria.neuralbipedstudio" else {
        throw WindowCheckFailure("Expected Neural Biped Studio.")
    }
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: false)
    let library = output.appendingPathComponent("nbs-window-test-" + UUID().uuidString, isDirectory: true)
    var launched = Set<pid_t>()
    for mode in ["light", "dark"] {
        guard NSRunningApplication.runningApplications(withBundleIdentifier: identifier).isEmpty else {
            throw WindowCheckFailure("Another Biped Studio is open. Leaving it alone.")
        }
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.createsNewApplicationInstance = true
        configuration.activates = false
        configuration.addsToRecentItems = false
        configuration.arguments = ["-ApplePersistenceIgnoreState", "YES", "-NSQuitAlwaysKeepsWindows", "NO"]
        configuration.environment = ["NBS_LIBRARY_PATH": library.path, "NBS_APPEARANCE": mode, "NBS_VERIFY_WINDOW": "1"]
        let app = try await NSWorkspace.shared.openApplication(at: appURL, configuration: configuration)
        let pid = app.processIdentifier
        guard app.bundleURL?.standardizedFileURL.path == appURL.path, launched.insert(pid).inserted else {
            throw WindowCheckFailure("Unexpected application instance.")
        }
        let file = library.appendingPathComponent(".window-\(pid).json")
        var observed: WindowReceipt?
        for _ in 0..<100 {
            try? await Task.sleep(for: .milliseconds(125))
            if app.isTerminated || Task.isCancelled { break }
            if let data = try? Data(contentsOf: file), let receipt = try? JSONDecoder().decode(WindowReceipt.self, from: data) {
                observed = receipt
                break
            }
        }
        guard !app.isTerminated, app.terminate() else { throw WindowCheckFailure("Unexpected exit or refused normal quit.") }
        for _ in 0..<60 where !app.isTerminated { try? await Task.sleep(for: .milliseconds(100)) }
        guard app.isTerminated else { throw WindowCheckFailure("Cannot confirm the test instance quit.") }
        try Task.checkCancellation()
        guard let receipt = observed, receipt.pid == pid, receipt.appearance == mode,
              receipt.width >= 960, receipt.height >= 640 else {
            throw WindowCheckFailure("Missing or invalid \(mode) window measurement from process \(pid).")
        }
        print(mode, pid, receipt.width, receipt.height, "points, normal exit")
    }
}

do {
    try await verifyWindows()
} catch {
    print("Window check failed", error)
    exit(1)
}
