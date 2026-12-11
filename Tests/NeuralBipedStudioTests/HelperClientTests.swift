import Foundation
@testable import NeuralBipedKit
import Testing
import Synchronization
@testable import NeuralBipedStudio

@Suite("Helper client", .timeLimit(.minutes(1)))
struct HelperClientTests {
    @Test func reachabilityCacheExpires() async throws {
        let calls = Mutex(0)
        let client = HelperClient(executable: { nil }, socketPath: { _ in
            calls.withLock { $0 += 1 }
            return "/nonexistent-nbs-test-control"
        }, reachabilityTTL: .milliseconds(40))
        async let a = client.isReachable(run)
        async let b = client.isReachable(run)
        let values = await (a, b)
        #expect(!values.0 && !values.1 && calls.withLock { $0 } == 1)
        try await Task.sleep(for: .milliseconds(55))
        #expect(await !client.isReachable(run))
        #expect(calls.withLock { $0 } == 2)
    }

    @Test func aStaleRunCannotBlockAnotherPoll() async throws {
        let temp = try TemporaryFolder()
        defer { temp.cleanUp() }
        let stale = temp.url.appendingPathComponent("stale.sock")
        try Data().write(to: stale)
        let slowRun = run
        let otherRun = run.appendingPathComponent("other")
        let release = DispatchSemaphore(value: 0)
        let entered = AsyncStream.makeStream(of: Void.self)
        let timedOut = Mutex(false)
        let client = HelperClient(executable: { nil }, socketPath: { url in
            if url == slowRun {
                entered.continuation.yield(())
                if release.wait(timeout: .now() + 2) == .timedOut { timedOut.withLock { $0 = true } }
            }
            return stale.path
        })
        async let first = client.isReachable(slowRun)
        var events = entered.stream.makeAsyncIterator()
        _ = await events.next()
        let second = await client.isReachable(otherRun)
        release.signal()
        let firstResult = await first
        #expect(!firstResult && !second)
        #expect(!timedOut.withLock { $0 })
    }

    @MainActor @Test func benchmarkRefreshesThePresetAndTheNextDraft() async throws {
        let temp = try TemporaryFolder()
        defer { temp.cleanUp() }
        let url = temp.url.appendingPathComponent("preset.json")
        let model = HardwarePresetModel(presetURL: url)
        let launcher = FakeLauncher()
        let helper = HelperClient(executable: { URL(fileURLWithPath: "/bin/true") }, launcher: launcher)
        let report = BenchmarkReport(machine: .current(), character: "humanoid", observationCount: 12, actionCount: 3,
                                     hiddenWidths: [16], rolloutSteps: 8, quick: true, physics: [], inference: [], wholeLoop: [],
                                     update: UpdateMeasurement(status: .notMeasured, minibatchRows: 8, note: "CPU only"),
                                     recommended: RecommendedSettings(environmentCount: 8, threadCount: 7, inferenceBackend: .cpu,
                                                                      samplesPerSecond: 200, reasoning: "fixture"), notMeasured: [])
        #expect(model.preset == nil)
        #expect(try RunConfigurationMapping.configuration(.init(), presetURL: url).threadCount == ProcessorInfo.performanceCoreCount)
        let result = Task { try await model.measure(helper: helper, runs: []) }
        for _ in 0..<100 where launcher.launches.isEmpty { try await Task.sleep(for: .milliseconds(10)) }
        let launch = try #require(launcher.launches.first)
        try HardwarePreset(report: report).write(to: url)
        launch.output(String(decoding: try FormatsJSON.prettyEncoder().encode(report), as: UTF8.self))
        launch.process.finish(0)
        try await result.value
        #expect(!model.running && model.preset?.threadCount == 7)
        #expect(try RunConfigurationMapping.configuration(.init(), presetURL: url).threadCount == 7)
    }

    @Test func quickBenchmarkSavesTheReport() {
        #expect(HelperInvocation.benchmarkArguments(quick: true) == ["benchmark", "--quick", "--json", "--save"])
    }

    @Test func trainExitReasons() {
        let output = ["diagnostic"]
        #expect(HelperError.exit(2, training: true, output: output) == .supervisorStopped(output))
        #expect(HelperError.exit(3, training: true, output: output).recovery == "diagnostic")
        #expect(HelperError.exit(3, training: true, output: output).message.contains("dry run"))
        for code: Int32 in [1, 64, 130] {
            #expect(HelperError.exit(code, training: true, output: output) == .helperExited(status: code, lastOutput: output))
        }
    }

    private let run = URL(fileURLWithPath: "/tmp/nbs-tests/Walking/run-1", isDirectory: true)
    private let executable = URL(fileURLWithPath: "/Applications/Neural Biped Studio.app/Contents/MacOS/neural-biped")

    @Test("Training launches the helper with the run, and a second launch for the same run is refused")
    func launch() async throws {
        let launcher = FakeLauncher()
        let client = HelperClient(executable: { [executable] in executable }, launcher: launcher)
        var events = client.events.makeAsyncIterator()

        try await client.start(.train(run: run))
        #expect(launcher.launches.first?.arguments == ["train", "--run", run.path, "--draft"])
        #expect(launcher.launches.first?.executable == executable)
        #expect(await client.isRunning(run))
        let launched = await events.next()
        #expect(launched == .launched(run: run, invocation: .train(run: run), pid: 1000))

        await #expect(throws: HelperError.self) { try await client.start(.train(run: run)) }
        #expect(launcher.launches.count == 1)
    }

    @Test("A missing helper and a failed launch are typed errors")
    func launchErrors() async throws {
        let missing = HelperClient(executable: { nil }, searched: { ["/a/neural-biped", "/b/neural-biped"] }, launcher: FakeLauncher())
        await #expect(throws: HelperError.helperNotFound(searched: ["/a/neural-biped", "/b/neural-biped"])) {
            try await missing.start(.train(run: run))
        }

        let launcher = FakeLauncher()
        launcher.failNextLaunch()
        let failing = HelperClient(executable: { [executable] in executable }, launcher: launcher)
        do {
            try await failing.start(.evaluate(run: run))
            Issue.record("Expected a launch failure")
        } catch {
            if case .launchFailed = error {} else { Issue.record("Unexpected \(error)") }
        }
        #expect(await failing.isRunning(run) == false)
    }

    @Test("Helper death is reported with its exit status and last output")
    func helperDeath() async throws {
        let launcher = FakeLauncher()
        let client = HelperClient(executable: { [executable] in executable }, launcher: launcher)
        var events = client.events.makeAsyncIterator()
        try await client.start(.train(run: run))
        _ = await events.next()

        let launch = try #require(launcher.launches.first)
        launch.output("collecting rollouts")
        launch.output("fatal: physics became unstable")
        try await Task.sleep(for: .milliseconds(50))
        #expect(await client.recentOutput(for: run).last == "fatal: physics became unstable")

        launch.process.finish(3)
        let exited = await events.next()
        #expect(exited == .exited(run: run, invocation: .train(run: run), status: 3))
        #expect(await client.isRunning(run) == false)
        // After it died, a new helper may start for the run.
        try await client.start(.train(run: run))
        #expect(launcher.launches.count == 2)
    }

    @Test("Process exit delivers the complete error output, including its unterminated last line")
    func lastDiagnosticBeforeExit() async throws {
        let lines = Mutex<[String]>([])
        let process = try ProcessLauncher().launch(URL(fileURLWithPath: "/bin/sh"),
            arguments: ["-c", "echo first; printf final >&2; exit 7"]) { line in
            lines.withLock { $0.append(line) }
        }
        #expect(await process.waitForExit() == 7)
        #expect(lines.withLock { $0 } == ["first", "final"])
    }

    @Test("Export and evaluate arguments")
    func arguments() {
        let destination = URL(fileURLWithPath: "/tmp/out")
        let export = HelperInvocation.export(run: run, destination: destination,
                                             options: ExportOptions(precision: .float32, batch: .flexible, useBestCheckpoint: false))
        #expect(export.arguments == ["export", "--run", run.path, "--output", destination.path, "--precision", "float32",
                                     "--batch", "flexible", "--checkpoint", "latest"])
        #expect(HelperInvocation.evaluate(run: run).arguments == ["evaluate", "--run", run.path])
    }

    @Test("Commands go over the control socket as JSON lines and replies come back")
    func commands() async throws {
        let path = shortSocketPath("control.sock")
        let server = try FakeSocketServer(path: path) { _ in replyData(RunControlReply(accepted: true)) }
        defer { server.stop() }
        let client = HelperClient(executable: { nil }, launcher: FakeLauncher(), socketPath: { _ in path }, timeout: 2)

        #expect(await client.isReachable(run))
        let reply = try await client.send(.pause, to: run)
        #expect(reply.accepted)
        try await client.send(.push(x: 40, y: 0, z: 0), to: run)
        let decoded = try server.received.map { try FormatsJSON.decoder().decode(RunControlCommand.self, from: $0) }
        #expect(decoded == [.pause, .push(x: 40, y: 0, z: 0)])
    }

    @Test("The native helper control server accepts Studio pause, resume and stop commands")
    func nativeControlServer() async throws {
        let path = shortSocketPath("native-control.sock")
        let server = try ControlServer(url: URL(fileURLWithPath: path)) { command in
            switch command {
            case .pause, .resume, .stop: RunControlReply(accepted: true)
            default: RunControlReply(accepted: false, message: "Unexpected command")
            }
        }
        defer { server.stop() }
        let launcher = FakeLauncher()
        let client = HelperClient(executable: { [executable] in executable }, launcher: launcher,
                                  socketPath: { _ in path }, timeout: 2)
        #expect(await client.isReachable(run))
        for command: RunControlCommand in [.pause, .resume, .stop] {
            #expect(try await client.send(command, to: run).accepted)
        }
        await #expect(throws: HelperError.rejected("A helper is already running for this run.")) {
            try await client.start(.train(run: run))
        }
        #expect(launcher.launches.isEmpty)
        await client.disconnect(run)
    }

    @Test("A declined command throws rejected with the helper's reason")
    func rejection() async throws {
        let path = shortSocketPath("control.sock")
        let server = try FakeSocketServer(path: path) { _ in replyData(RunControlReply(accepted: false, message: "already paused")) }
        defer { server.stop() }
        let client = HelperClient(executable: { nil }, launcher: FakeLauncher(), socketPath: { _ in path }, timeout: 2)
        await #expect(throws: HelperError.rejected("already paused")) { try await client.send(.pause, to: run) }
    }

    @Test("No listener is notReachable; a silent helper times out")
    func unreachableAndTimeout() async throws {
        let missing = shortSocketPath("nobody.sock")
        let client = HelperClient(executable: { nil }, launcher: FakeLauncher(), socketPath: { _ in missing }, timeout: 0.5)
        #expect(await client.isReachable(run) == false)
        await #expect(throws: HelperError.notReachable) { try await client.send(.resume, to: run) }

        let path = shortSocketPath("silent.sock")
        let server = try FakeSocketServer(path: path) { _ in nil }
        defer { server.stop() }
        let silent = HelperClient(executable: { nil }, launcher: FakeLauncher(), socketPath: { _ in path }, timeout: 0.3)
        await #expect(throws: HelperError.timedOut) { try await silent.send(.checkpoint, to: run) }
    }

    @Test("A dropped connection is replaced on the next command")
    func reconnect() async throws {
        let path = shortSocketPath("control.sock")
        let server = try FakeSocketServer(path: path) { _ in replyData(RunControlReply(accepted: true)) }
        defer { server.stop() }
        let client = HelperClient(executable: { nil }, launcher: FakeLauncher(), socketPath: { _ in path }, timeout: 2)
        try await client.send(.pause, to: run)
        #expect(server.acceptedCount == 1)

        server.dropClients()
        try await Task.sleep(for: .milliseconds(50))
        try await client.send(.resume, to: run)
        #expect(server.acceptedCount == 2)
        #expect(server.received.count == 2)

        await client.disconnect(run)
        try await client.send(.evaluate, to: run)
        #expect(server.acceptedCount == 3)
    }
}
