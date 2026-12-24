import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

/// One metrics line, as the helper writes it.
private func line(_ i: Int) throws -> Data {
    try FormatsJSON.compactEncoder().encode(SampleRuns.metrics(i)) + Data([0x0A])
}

private func append(_ data: Data, to url: URL) throws {
    if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
    let handle = try FileHandle(forWritingTo: url)
    defer { try? handle.close() }
    try handle.seekToEnd()
    try handle.write(contentsOf: data)
}

@Suite("Line tailing")
struct LineTailTests {
    @Test("Appended lines arrive once; a torn last line waits for its newline")
    func appendAndTorn() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let url = folder.url.appendingPathComponent("log.jsonl")
        var tail = LineTail()
        #expect(tail.read(url).lines.isEmpty)

        try append(Data("one\ntwo\nthr".utf8), to: url)
        var result = tail.read(url)
        #expect(result.lines.map { String(decoding: $0, as: UTF8.self) } == ["one", "two"])
        #expect(!result.reset)

        try append(Data("ee\nfour\n".utf8), to: url)
        result = tail.read(url)
        #expect(result.lines.map { String(decoding: $0, as: UTF8.self) } == ["three", "four"])
        #expect(tail.read(url).lines.isEmpty)
    }

    @Test("An atomically replaced or truncated file resets the tail")
    func replacement() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let url = folder.url.appendingPathComponent("log.jsonl")
        var tail = LineTail()
        try Data("a\nb\nc\n".utf8).write(to: url)
        #expect(tail.read(url).lines.count == 3)

        try Data("xxxx\n".utf8).write(to: url, options: .atomic)
        var result = tail.read(url)
        #expect(result.reset)
        #expect(result.lines.map { String(decoding: $0, as: UTF8.self) } == ["xxxx"])

        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: 0)
        try handle.close()
        try append(Data("y\n".utf8), to: url)
        // Same inode, but shorter than what was already read: also a reset.
        result = tail.read(url)
        #expect(result.reset)
        #expect(result.lines.map { String(decoding: $0, as: UTF8.self) } == ["y"])
    }
}

@Suite("Run tailing")
struct RunTailerTests {
    @Test("Metrics, interventions and evaluations are read incrementally")
    func incremental() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("run"), state: .training, updates: 50)
        let tailer = RunTailer(run: run, chartBuckets: 40)
        var snapshot = await tailer.poll()
        #expect(snapshot.charts.updateCount == 50)
        #expect(snapshot.latestMetrics?.updateIndex == 49)
        #expect(snapshot.displayState == .training)

        let metrics = RunLayout.url(RunLayout.metrics, in: run)
        try append(try (50..<60).reduce(Data()) { $0 + (try line($1)) }, to: metrics)
        snapshot = await tailer.poll()
        #expect(snapshot.charts.updateCount == 60)

        let evaluations = RunLayout.url(RunLayout.evaluations, in: run)
        try FileManager.default.createDirectory(at: evaluations, withIntermediateDirectories: true)
        try FormatsJSON.write(SampleRuns.evaluation(passed: true), to: evaluations.appendingPathComponent("60.json"))
        try FormatsJSON.write(SampleRuns.evaluation(passed: false), to: evaluations.appendingPathComponent("latest.json"))
        snapshot = await tailer.poll()
        #expect(snapshot.evaluations.map(\.fileName) == ["60.json"])
        #expect(snapshot.evaluations.first?.updateIndex == 60)
    }

    @Test("Native checkpoints and manual evaluations join the run history in time order")
    func nativeArtifacts() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("run"), state: .finished, updates: 0)
        let checkpoints = RunLayout.url(RunLayout.checkpoints, in: run)
        try FileManager.default.createDirectory(at: checkpoints, withIntermediateDirectories: true)
        try Data().write(to: checkpoints.appendingPathComponent("latest.nbcheckpoint"))
        let evaluations = RunLayout.url(RunLayout.evaluations, in: run)
        try FileManager.default.createDirectory(at: evaluations, withIntermediateDirectories: true)
        for (i, name) in ["10.json", "manual-123-abc.json", "update-000020.json", "latest.json"].enumerated() {
            let url = evaluations.appendingPathComponent(name)
            try FormatsJSON.write(SampleRuns.evaluation(passed: true), to: url)
            try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSince1970: Double(i + 1))], ofItemAtPath: url.path)
        }
        let snapshot = await RunTailer(run: run).poll()
        #expect(snapshot.hasCheckpoint)
        #expect(snapshot.evaluations.map(\.fileName) == ["10.json", "manual-123-abc.json", "update-000020.json"])
        #expect(snapshot.evaluations.map(\.updateIndex) == [10, nil, 20])
    }

    @Test("Unreadable lines are skipped and reported")
    func badLines() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("run"), state: .training, updates: 5)
        try append(Data("{not json}\n".utf8), to: RunLayout.url(RunLayout.metrics, in: run))
        let snapshot = await RunTailer(run: run).poll()
        #expect(snapshot.charts.updateCount == 5)
        #expect(snapshot.problems.count == 1)
    }

    @Test("A resumed run that repeats updates replaces them instead of doubling back")
    func resumedRun() {
        var columns = MetricsColumns()
        for i in 0..<10 { columns.append(SampleRuns.metrics(i)) }
        for i in 6..<12 { columns.append(SampleRuns.metrics(i)) }
        #expect(columns.count == 12)
        #expect(columns.steps == columns.steps.sorted())
    }
}

@MainActor
@Suite("Run session")
struct RunSessionTests {
    @Test("A reachable helper keeps stale status controllable and reachability refreshes")
    func reachableStaleStatus() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("run"), state: .training, updates: 0)
        let status = RunLayout.url(RunLayout.status, in: run)
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -60)], ofItemAtPath: status.path)
        let session = RunSession(url: run, helperReachability: { _ in true })
        await session.open(watch: false)
        defer { session.close() }
        #expect(session.snapshot.displayState == .interrupted)
        #expect(session.isHelperReachable)
        #expect(session.displayState == .training)
        session.isHelperReachable = false
        #expect(session.displayState == .interrupted)
        await session.refresh()
        #expect(session.isHelperReachable)
        #expect(session.displayState == .training)
    }

    @Test("Events follow state changes, new interventions and new evaluations")
    func events() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("run"), state: .training, updates: 300)
        let session = RunSession(url: run, helperReachability: { _ in true })
        var events: [RunSessionEvent] = []
        session.onEvent = { events.append($0) }
        await session.open(watch: false)
        #expect(session.isLoaded)
        #expect(events.isEmpty, "The first load is not news")
        #expect(session.settings == StudioRunSettings())

        try SampleRuns.writeRun(at: run, state: .finished, updates: 1_000, withInterventions: true, evaluations: 1)
        await session.refresh()
        #expect(events.contains(.stateChanged(from: .training, to: .finished)))
        #expect(events.contains { if case .intervention = $0 { true } else { false } })
        #expect(events.filter { if case .evaluation = $0 { true } else { false } }.count == 2)
        session.close()
    }

    @Test("Following a folder picks up appended metrics", .timeLimit(.minutes(1)))
    func watching() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("run"), state: .training, updates: 10)
        let session = RunSession(url: run)
        await session.open(watch: true)
        #expect(session.snapshot.charts.updateCount == 10)
        try append(try (10..<20).reduce(Data()) { $0 + (try line($1)) }, to: RunLayout.url(RunLayout.metrics, in: run))
        #expect(await eventually(timeout: .seconds(10)) { session.snapshot.charts.updateCount == 20 })
        session.close()
    }

    @Test("A 100,000-line log loads off the main actor and is decimated", .timeLimit(.minutes(2)))
    func largeLog() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("run"), state: .training, updates: 0)
        var data = Data()
        data.reserveCapacity(100_000 * 700)
        let encoder = FormatsJSON.compactEncoder()
        for i in 0..<100_000 { data += try encoder.encode(SampleRuns.metrics(i)) + Data([0x0A]) }
        try data.write(to: RunLayout.url(RunLayout.metrics, in: run))

        let session = RunSession(url: run, chartBuckets: 240)
        let loading = Task { await session.open(watch: false) }
        // While the session reads, the main actor keeps turning.
        var ticks = 0
        while !session.isLoaded {
            ticks += 1
            await Task.yield()
            try await Task.sleep(for: .milliseconds(5))
        }
        await loading.value
        #expect(ticks > 1, "The main actor was blocked while loading")
        #expect(session.snapshot.charts.updateCount == 100_000)
        #expect(session.snapshot.charts.meanReturn.count <= 2 * 240 + 1)
        #expect(session.snapshot.charts.meanReturn.last?.x == Double(100_000 * 2048))
        #expect(session.snapshot.charts.rewardTerms.count == SampleRuns.rewardTerms.count)
    }
}

import Darwin

/// Main-actor queue and data-path timings. Offscreen Metal timing is reported
/// by StagePlaybackProfileTests after the training job releases the GPU.
@Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_INTERACTION_PATH"] != nil))
@MainActor func timedSessionInteractions() async throws {
    let environment = ProcessInfo.processInfo.environment
    let report = try #require(environment["NBS_INTERACTION_PATH"])
    let clip = try #require(environment["NBS_INTERACTION_RECORDING"])
    let recording = try Recording.decode(Data(contentsOf:URL(fileURLWithPath:clip)))
    try #require(recording.frameCount > 180)
    let folder = try TemporaryFolder()
    defer { folder.cleanUp() }
    let run = try SampleRuns.writeRun(at:folder.url.appendingPathComponent("run"),state:.training,updates:0)
    let url = RunLayout.url(RunLayout.metrics,in:run)
    var data = Data()
    for i in 0..<100_000 { data += try line(i) }
    try data.write(to:url)
    let session = RunSession(url:run,chartBuckets:240)
    defer { session.close() }
    let player = RecordingPlayer(), stage = StageModel()
    player.show(recording,on:stage)
    let clock = ContinuousClock()
    let start = clock.now
    let load = Task { await session.open(watch:false) }
    var deadlines = [Double](), feedback = [Double]()
    for tick in 0..<180 {
        let due = start + .seconds(Double(tick+1)/60)
        try await Task.sleep(until:due,clock:clock)
        let activation = clock.now
        stage.camera.orbit(by:.init(0.01,-0.02))
        if tick.isMultiple(of:30) {
            player.play()
            player.setVisible(false)
            session.setVisible(false)
            player.setVisible(true)
            session.setVisible(true)
            player.pause()
        }
        let position = tick.isMultiple(of:4) ? (tick*37)%recording.frameCount : tick
        player.seek(to:position)
        await Task.yield()
        try #require(player.position == position)
        let end = clock.now
        deadlines.append((end-due) / .milliseconds(1))
        feedback.append((end-activation) / .milliseconds(1))
    }
    await load.value
    let seconds = (clock.now-start) / .seconds(1)
    #expect(session.snapshot.charts.updateCount == 100_000)
    #expect(session.snapshot.charts.meanReturn.count <= 481)
    var usage = rusage()
    try #require(getrusage(RUSAGE_SELF,&usage) == 0)
    func p95(_ samples: [Double]) -> Double { samples.sorted()[Int(ceil(0.95*Double(samples.count)))-1] }
    let result: [String:Double] = ["requests":Double(feedback.count), "scheduledP95MS":p95(deadlines),
        "dispatchP95MS":p95(feedback), "workSeconds":seconds, "peakProcessBytes":Double(usage.ru_maxrss),
        "overFrameBudget":Double(deadlines.filter { $0 > 1000/60 }.count)]
    try JSONEncoder().encode(result).write(to:URL(fileURLWithPath:report),options:.atomic)
}
