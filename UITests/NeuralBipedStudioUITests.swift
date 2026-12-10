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

extension NeuralBipedStudioUITests {
    /// Opt in only when this test has exclusive GUI/GPU ownership. Real helper, real buttons, isolated files.
    /// This verifies command routing and checkpoint continuation, not learned locomotion quality.
    @MainActor
    func testRealTrainingStopCheckpointResumeEvaluateAndExport() throws {
        guard ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1",
              ProcessInfo.processInfo.environment["NBS_UI_WORKFLOW_TESTS"] == "1" else {
            throw XCTSkip("Requires NBS_GPU_TESTS=1 and NBS_UI_WORKFLOW_TESTS=1 with exclusive GUI/GPU ownership")
        }
        let fm = FileManager.default
        let library = fm.temporaryDirectory.appendingPathComponent("NBSWorkflow-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: library, withIntermediateDirectories: true)
        let app = XCUIApplication()
        app.launchEnvironment["NBS_LIBRARY_PATH"] = library.path
        app.launchArguments += ["-AppleLanguages", "(en)", "-AppleLocale", "en_US",
                                "-NBSPreflightBeforeTraining", "YES", "-NBSHelperPath", ""]
        defer {
            // Only stop this test's own helper. Retain the isolated library on failure for diagnosis.
            if app.state == .runningForeground {
                let stop = app.toolbars.buttons["Stop"]
                if stop.exists && stop.isEnabled { stop.click() }
            }
        }
        func wait(_ description: String, seconds: TimeInterval = 30, _ predicate: @escaping () -> Bool) {
            let expectation = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in predicate() }, object: nil)
            XCTAssertEqual(XCTWaiter.wait(for: [expectation], timeout: seconds), .completed, description)
        }
        func object(_ url: URL) -> [String: Any]? {
            guard let data = try? Data(contentsOf: url) else { return nil }
            return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        }
        func click(_ button: XCUIElement, _ name: String) {
            XCTAssertTrue(button.waitForExistence(timeout: 15), name)
            wait("\(name) becomes enabled") { button.isEnabled }
            button.click()
        }
        app.launch()
        click(app.buttons["New Project"].firstMatch, "New Project")
        let name = app.textFields["Name"]
        XCTAssertTrue(name.waitForExistence(timeout: 5))
        name.click(); name.typeKey("a", modifierFlags: .command); name.typeText("Workflow")
        click(app.buttons["Create"].firstMatch, "Create")
        let project = library.appendingPathComponent("Workflow", isDirectory: true)
        let projectJSON = project.appendingPathComponent("project.json")
        wait("project saved") { fm.fileExists(atPath: projectJSON.path) }
        // Configure the serialized project while no run exists. Actions below all use Studio's real controls.
        app.terminate()
        var document = try XCTUnwrap(object(projectJSON))
        var settings = try XCTUnwrap(document["settings"] as? [String: Any])
        var budget = try XCTUnwrap(settings["budget"] as? [String: Any])
        budget["totalSteps"] = 100_000; budget["environmentCount"] = 4; budget["horizon"] = 8
        budget["timeLimitHours"] = 1.0 / 60; budget["stopOnPass"] = false
        var optimizer = try XCTUnwrap(settings["optimizer"] as? [String: Any])
        optimizer["hiddenWidth"] = 32; optimizer["hiddenLayers"] = 1
        optimizer["epochs"] = 1; optimizer["minibatches"] = 1
        settings["budget"] = budget; settings["optimizer"] = optimizer; document["settings"] = settings
        try JSONSerialization.data(withJSONObject: document, options: [.prettyPrinted, .sortedKeys]).write(to: projectJSON, options: .atomic)
        app.launch()
        let row = app.staticTexts["Workflow"].firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 15)); row.click()
        click(app.toolbars.buttons["Train"], "Train")
        click(app.buttons["Start Training"].firstMatch, "Start Training")
        var run: URL?
        wait("native run created") {
            run = (try? fm.contentsOfDirectory(at: project, includingPropertiesForKeys: nil))?.first {
                fm.fileExists(atPath: $0.appendingPathComponent("run.json").path)
            }
            return run != nil
        }
        let folder = try XCTUnwrap(run)
        let statusURL = folder.appendingPathComponent("status.json")
        wait("training performs updates", seconds: 90) { (object(statusURL)?["updateIndex"] as? Int ?? 0) >= 2 }
        click(app.toolbars.buttons["Stop"], "Stop")
        wait("training stopped", seconds: 60) { object(statusURL)?["state"] as? String == "stopped" }
        let latest = folder.appendingPathComponent("checkpoints/latest.nbcheckpoint")
        XCTAssertTrue(fm.fileExists(atPath: latest.path))
        let before = try XCTUnwrap(object(statusURL)?["updateIndex"] as? Int)
        let checkpointBefore = try Data(contentsOf: latest)
        // Train on a stopped run must invoke checkpoint resume, not create a second run.
        click(app.toolbars.buttons["Train"], "Resume checkpoint with Train")
        click(app.buttons["Start Training"].firstMatch, "Confirm checkpoint resume")
        wait("checkpoint resumes beyond saved update", seconds: 90) {
            (object(statusURL)?["updateIndex"] as? Int ?? 0) > before
        }
        click(app.toolbars.buttons["Stop"], "Stop resumed training")
        wait("resumed training stopped", seconds: 60) { object(statusURL)?["state"] as? String == "stopped" }
        XCTAssertNotEqual(try Data(contentsOf: latest), checkpointBefore)
        let runs = try fm.contentsOfDirectory(at: project, includingPropertiesForKeys: nil).filter {
            fm.fileExists(atPath: $0.appendingPathComponent("run.json").path)
        }
        XCTAssertEqual(runs.count, 1, "Resume must continue the same run")
        click(app.toolbars.buttons["Evaluate"], "Evaluate")
        let reportURL = folder.appendingPathComponent("evaluations/latest.json")
        wait("standalone evaluation report", seconds: 90) {
            guard let names = try? fm.contentsOfDirectory(atPath: folder.appendingPathComponent("evaluations").path) else { return false }
            return names.contains { $0.hasPrefix("manual-") && $0.hasSuffix(".json") }
        }
        XCTAssertNotNil(object(reportURL)?["scenarios"])
        XCTAssertTrue(fm.fileExists(atPath: folder.appendingPathComponent("recording.nbframes.index.json").path))
        click(app.toolbars.buttons["Export"], "Export tab")
        click(app.buttons["Export Policy"].firstMatch, "Export Policy")
        let exported = folder.appendingPathComponent("export", isDirectory: true)
        wait("complete export verdict", seconds: 90) { object(exported.appendingPathComponent("validation.json")) != nil }
        XCTAssertNotNil(object(exported.appendingPathComponent("evaluation.json")), "Final verdict requires evaluation")
        for file in ["policy.json", "policy.mlpackage", "policy.onnx", "policy.nbpolicy"] {
            XCTAssertTrue(fm.fileExists(atPath: exported.appendingPathComponent(file).path), file)
        }
        let attachment = XCTAttachment(string: "Workflow artifacts: \(folder.path)")
        attachment.lifetime = .keepAlways; add(attachment)
    }
}
