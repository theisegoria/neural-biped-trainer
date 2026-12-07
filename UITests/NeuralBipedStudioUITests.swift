import XCTest

/// Launch smoke tests for the Xcode project's UI-test target. They point the app at an empty library through
/// `NBS_LIBRARY_PATH` so they never touch the user's runs.
final class NeuralBipedStudioUITests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    @MainActor
    func testLaunchShowsWelcomeAndToolbar() throws {
        let library = FileManager.default.temporaryDirectory.appendingPathComponent("NBSUITests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: library, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: library) }

        let app = XCUIApplication()
        app.launchEnvironment["NBS_LIBRARY_PATH"] = library.path
        app.launch()
        XCTAssertTrue(app.windows.firstMatch.waitForExistence(timeout: 10))
        XCTAssertTrue(app.buttons["New Project"].firstMatch.waitForExistence(timeout: 5))
        XCTAssertTrue(app.toolbars.buttons["Train"].exists)
        XCTAssertFalse(app.toolbars.buttons["Train"].isEnabled, "Nothing is selected, so Train is disabled")
    }
}
