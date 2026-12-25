import AVFAudio
import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

@Suite("Toolbar and menu enablement")
struct CommandAvailabilityTests {
    private func enabled(_ selection: RunCommandContext.Selection, busy: Bool = false, errors: Bool = false) -> Set<RunCommand> {
        let context = RunCommandContext(selection: selection, isBusy: busy, settingsHaveErrors: errors)
        return Set(RunCommand.allCases.filter { context.availability($0).isEnabled })
    }

    @Test("Every display state, reachable and with a checkpoint", arguments: RunDisplayState.allCases)
    func everyState(_ state: RunDisplayState) {
        let expected: Set<RunCommand> = switch state {
        case .reference: []
        case .draft, .finished, .failed, .stopped, .interrupted: [.evaluate, .export]
        case .preparing: [.pause, .stop, .export]
        case .training: [.pause, .stop, .evaluate, .export]
        case .evaluating: [.pause, .stop, .export]
        case .paused: [.resume, .stop, .evaluate, .export]
        }
        #expect(enabled(.run(state: state, helperReachable: true, hasCheckpoint: true)) == expected)
    }

    @Test("Without a checkpoint or a reachable helper", arguments: RunDisplayState.allCases)
    func noCheckpointUnreachable(_ state: RunDisplayState) {
        let result = enabled(.run(state: state, helperReachable: false, hasCheckpoint: false))
        let expected: Set<RunCommand> = switch state {
        case .draft: [.train]
        case .stopped, .failed, .interrupted: [.startOver]
        default: []
        }
        #expect(result == expected)
    }

    @Test("Stopped, interrupted and failed runs resume checkpoints only without a live helper",
          arguments: [RunDisplayState.stopped, .interrupted, .failed])
    func resumeCheckpoint(_ state: RunDisplayState) {
        #expect(enabled(.run(state: state, helperReachable: false, hasCheckpoint: true)).contains(.resume))
        #expect(!enabled(.run(state: state, helperReachable: true, hasCheckpoint: true)).contains(.resume))
    }

    @Test func motionReferenceIsDiscoverableAndProtectedFromTraining() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = folder.url.appendingPathComponent("Walk")
        try FileManager.default.createDirectory(at: run, withIntermediateDirectories: false)
        try RunConfigurationMapping.write(.init(), to: run)
        let recording = RunLayout.url(RunLayout.recording, in: run)
        let bytes = Data([1,2,3])
        try bytes.write(to: recording)
        let marker = run.appendingPathComponent("reference.nbref")
        try Data().write(to: marker)
        let summary = try #require(LibraryScanner.scan(folder.url).first?.runs.first)
        #expect(summary.state == .reference && !summary.state.isLive)
        let snapshot = await RunTailer(run: run).poll()
        #expect(snapshot.displayState == .reference && snapshot.hasRecording)
        #expect(enabled(.run(state: snapshot.displayState, helperReachable: false, hasCheckpoint: false)).isEmpty)
        #expect(throws: BipedError.self) { try TrainingRun.validateDraft(in: run) }
        #expect(throws: BipedError.self) { try RunFolders.startOver(run) { _ in } }
        #expect(try Data(contentsOf: recording) == bytes)
        // A normal draft without a reference marker keeps its original behaviour.
        try FileManager.default.removeItem(at: marker)
        try TrainingRun.validateDraft(in: run)
        #expect(LibraryScanner.summary(of: run, project: "test")?.state == .draft)
    }

    @Test func startOverKeepsConfigurationAndExports() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        try RunConfigurationMapping.write(.init(), to: folder.url)
        let export = RunLayout.url(RunLayout.export, in: folder.url)
        try Data([123]).write(to: export)
        try Data().write(to: RunLayout.url(RunLayout.metrics, in: folder.url))
        #expect(LibraryScanner.summarize(folder.url, project: "test", now: Date()).state == .interrupted)
        try RunFolders.startOver(folder.url) { staging in
            #expect(FileManager.default.fileExists(atPath: staging.appendingPathComponent(RunLayout.metrics).path))
        }
        try TrainingRun.validateDraft(in: folder.url)
        #expect(try Data(contentsOf: export) == Data([123]))
        #expect(RunConfigurationMapping.isEditableDraft(in: folder.url))
    }

    @Test("Nothing, several, project and busy selections, with reasons")
    func otherSelections() {
        #expect(enabled(.nothing).isEmpty)
        #expect(enabled(.several).isEmpty)
        #expect(enabled(.project) == [.train])
        #expect(enabled(.project, errors: true).isEmpty)
        #expect(enabled(.run(state: .draft, helperReachable: false, hasCheckpoint: false), errors: true).isEmpty)
        #expect(enabled(.run(state: .training, helperReachable: true, hasCheckpoint: true), busy: true).isEmpty)
        for command in RunCommand.allCases {
            let availability = RunCommandContext(selection: .nothing).availability(command)
            #expect(availability.reason?.isEmpty == false, "A disabled command says why")
        }
    }
}

@Suite("Settings validation")
struct SettingsValidationTests {
    @Test func roughTerrainAndEntropyIssuesHaveMessages() throws {
        var settings = StudioRunSettings()
        settings.task.terrain = .rough
        settings.task.terrainRoughness = -1
        settings.optimizer.entropyCoefficient = -1
        let issues = settings.validate()
        for field in ["task.terrainRoughness", "optimizer.entropyCoefficient"] {
            let issue = try #require(issues.first { $0.field == field && $0.severity == .error })
            #expect(!issue.message.isEmpty)
        }
    }

    @Test("The defaults are valid")
    func defaults() {
        #expect(StudioRunSettings().validate().filter { $0.severity == .error }.isEmpty)
        #expect(StudioRunSettings().hasErrors == false)
    }

    @Test("Every field's default lies in its range, and out-of-range values are errors on that field")
    func ranges() {
        for field in SettingField.all {
            #expect(field.range.contains(field.defaultValue), "\(field.id)")
            var settings = StudioRunSettings()
            field.apply(field.range.upperBound * 2 + 1, to: &settings)
            #expect(settings.validate().contains { $0.field == field.id && $0.severity == .error }, "\(field.id)")
        }
        #expect(Set(SettingField.all.map(\.id)).count == SettingField.all.count, "Field ids are unique")
    }

    @Test("Non-finite values, crossed friction, uneven minibatches and a tiny budget are errors")
    func combinations() {
        var settings = StudioRunSettings()
        settings.optimizer.learningRate = .nan
        settings.randomization.frictionLow = 1.5
        settings.randomization.frictionHigh = 1.0
        settings.optimizer.minibatches = 7
        settings.budget.totalSteps = 1_000
        let fields = Set(settings.validate().filter { $0.severity == .error }.map(\.field))
        #expect(fields.isSuperset(of: ["optimizer.learningRate", "randomization.frictionHigh", "optimizer.minibatches", "budget.totalSteps"]))
    }

    @Test("Risky choices are warnings, not errors")
    func warnings() {
        var settings = StudioRunSettings()
        settings.optimizer.adaptiveLearningRate = false
        settings.optimizer.learningRate = 5e-3
        settings.task.command = .forward
        settings.rewards.forwardVelocity = 0
        let issues = settings.validate()
        #expect(issues.contains { $0.field == "optimizer.learningRate" && $0.severity == .warning })
        #expect(issues.contains { $0.field == "rewards.forwardVelocity" && $0.severity == .warning })
        #expect(!settings.hasErrors)
    }

    @Test("Integer fields round when applied")
    func integerRounding() throws {
        var settings = StudioRunSettings()
        try #require(SettingField.field("optimizer.epochs")).apply(6.6, to: &settings)
        #expect(settings.optimizer.epochs == 7)
    }
}

@Suite("run.json mapping")
struct MappingRoundTripTests {
    @Test("Settings survive a write and read, with the seed")
    func roundTrip() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var settings = StudioRunSettings()
        settings.task.command = .velocityTracking
        settings.optimizer.learningRate = 1.25e-4
        settings.budget.environmentCount = 128
        settings.seed = 987_654_321
        settings.randomization.frictionLow = 0.3
        try RunConfigurationMapping.write(settings, to: folder.url)
        #expect(RunConfigurationMapping.read(from: folder.url) == settings)
    }

    @Test("Encoding is deterministic, and a foreign schema is not read")
    func deterministicAndForeign() throws {
        let a = try RunConfigurationMapping.encode(StudioRunSettings())
        let b = try RunConfigurationMapping.encode(StudioRunSettings())
        #expect(a == b)
        let foreign = Data(String(decoding: a, as: UTF8.self)
            .replacingOccurrences(of: RunConfigurationMapping.schema, with: "someone-else/9").utf8)
        #expect(RunConfigurationMapping.decode(foreign) == nil)
        #expect(RunConfigurationMapping.decode(Data("{}".utf8)) == nil)
    }

    @Test("Differences list only the settings that differ, one value per run")
    func differences() {
        var other = StudioRunSettings()
        other.optimizer.minibatches = 8
        other.task.terrain = .rough
        let rows = RunConfigurationMapping.differences([StudioRunSettings(), other, StudioRunSettings()])
        #expect(rows.count == 2)
        #expect(rows.allSatisfy { $0.values.count == 3 })
        #expect(RunConfigurationMapping.differences([StudioRunSettings(), StudioRunSettings()]).isEmpty)
    }

    @Test("Project documents and new run folders")
    func projectAndRunFolders() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var document = ProjectDocument(name: "Walking")
        document.settings.seed = 42
        let project = folder.url.appendingPathComponent("Walking")
        try document.write(to: project)
        #expect(try ProjectDocument.read(from: project).settings.seed == 42)

        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let first = try RunFolders.createRun(in: project, settings: document.settings, now: now)
        let second = try RunFolders.createRun(in: project, settings: document.settings, now: now)
        #expect(first != second, "Runs created in the same second get distinct folders")
        #expect(RunConfigurationMapping.read(from: first)?.seed == 42)
        #expect(LibraryScanner.isRunFolder(second))
    }
}

@MainActor
@Suite("Training queue")
struct QueueTests {
    private let a = URL(fileURLWithPath: "/lib/A"), b = URL(fileURLWithPath: "/lib/B"), c = URL(fileURLWithPath: "/lib/C")

    @Test("Jobs run in order; moving reorders only waiting jobs")
    func ordering() throws {
        let queue = TrainingQueue()
        queue.add(project: a)
        queue.add(project: b)
        queue.add(project: c)
        #expect(queue.next?.project == a)

        let first = try #require(queue.next)
        queue.update(first.id) { $0.state = .running }
        #expect(queue.next?.project == b)
        #expect(queue.running?.project == a)

        let jobC = try #require(queue.jobs.last)
        queue.move(jobC.id, by: -1)
        #expect(queue.waiting.map(\.project) == [c, b])
        queue.move(jobC.id, by: -1)
        #expect(queue.waiting.map(\.project) == [c, b], "Cannot move before the first waiting job")
        #expect(queue.jobs.first?.project == a, "The running job keeps its place")

        queue.move(fromOffsets: [0], toOffset: 3)
        #expect(queue.jobs.first?.project == a, "A running job cannot be dragged")
        queue.move(fromOffsets: [2], toOffset: 1)
        #expect(queue.waiting.map(\.project) == [b, c])
    }

    @Test("Cancel, clear completed and remove")
    func lifecycle() throws {
        let queue = TrainingQueue()
        queue.add(project: a)
        queue.add(project: b)
        queue.add(project: c)
        let ids = queue.jobs.map(\.id)
        queue.update(ids[0]) { $0.state = .finished }
        queue.cancel(ids[1])
        #expect(queue.jobs[1].state == .cancelled)
        queue.cancel(ids[0])
        #expect(queue.jobs[0].state == .finished, "A finished job cannot be cancelled")
        queue.clearCompleted()
        #expect(queue.jobs.map(\.project) == [c])
        queue.update(ids[2]) { $0.state = .running }
        queue.remove(ids[2])
        #expect(queue.jobs.count == 1, "A running job is not removed")
    }

    @Test("Overrides apply to settings and describe themselves")
    func overrides() {
        var settings = StudioRunSettings()
        let overrides = JobOverrides(totalSteps: 2_000_000, seed: 7, learningRate: 1e-4, environmentCount: 32)
        overrides.apply(to: &settings)
        #expect(settings.budget.totalSteps == 2_000_000)
        #expect(settings.seed == 7)
        #expect(settings.optimizer.learningRate == 1e-4)
        #expect(settings.budget.environmentCount == 32)
        #expect(!overrides.summary.isEmpty)
        #expect(JobOverrides().isEmpty)
    }

    @Test("Seed overrides keep every bit through the field format, queue and training settings")
    func fullWidthSeed() throws {
        let style = Formatting.seed
        for text in ["18446744073709551616", "-1", "1.2", "NaN", ""] {
            #expect(throws: CocoaError.self) { try style.parseStrategy.parse(text) }
        }
        for seed in [0, 9_007_199_254_740_993, UInt64.max] {
            #expect(style.format(seed) == String(seed))
            let parsed = try style.parseStrategy.parse(style.format(seed))
            let original = QueueJob(project: a, overrides: JobOverrides(seed: parsed))
            let jobs = try QueueJob.decodeQueue(JSONEncoder().encode([original]))
            var settings = StudioRunSettings()
            try #require(jobs.first).overrides.apply(to: &settings)
            #expect(settings.seed == seed)
        }
    }

    @Test("An unreadable queue survives edits until a valid replacement is loaded")
    func preserveUnreadableQueue() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let storage = folder.url.appendingPathComponent("queue.json")
        let job = QueueJob(project: a, overrides: JobOverrides(seed: 7))
        let valid = try JSONEncoder().encode([job])
        var rows = try #require(JSONSerialization.jsonObject(with: valid) as? [[String: Any]])
        rows[0]["future"] = true
        let newer = try JSONSerialization.data(withJSONObject: rows)
        rows[0].removeValue(forKey: "future")
        rows[0]["overrides"] = ["seed": 7, "future": 123]
        let nested = try JSONSerialization.data(withJSONObject: rows)
        let duplicates = try JSONEncoder().encode([job, job])
        for data in [Data("[".utf8), newer, nested, duplicates] {
            try data.write(to: storage)
            let queue = TrainingQueue(storage: storage)
            queue.add(project: b)
            #expect(!queue.canEdit && queue.jobs.isEmpty)
            await queue.load()
            #expect(queue.cannotLoad)
            queue.add(project: c)
            queue.clearCompleted()
            await queue.waitForPendingSave()
            #expect(try Data(contentsOf: storage) == data)
            try valid.write(to: storage)
            await queue.load()
            #expect(queue.canEdit && queue.jobs == [job])
        }
    }

    @Test("The queue is saved and loads back, with a running job waiting", .timeLimit(.minutes(1)))
    func persistence() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let storage = folder.url.appendingPathComponent("queue.json")
        let queue = TrainingQueue(storage: storage)
        await queue.load()
        queue.add(project: a, overrides: JobOverrides(seed: 3))
        queue.add(project: b)
        queue.update(queue.jobs[0].id) { $0.state = .running }
        await queue.waitForPendingSave()
        let reloaded = TrainingQueue(storage: storage)
        await reloaded.load()
        #expect(reloaded.jobs.map(\.project) == [a, b])
        #expect(reloaded.jobs[0].overrides.seed == 3)
        #expect(reloaded.jobs[0].state == .waiting)
    }
}

@Suite("Chart decimation")
struct DecimationTests {
    @Test("Short series come back whole")
    func short() {
        let points = Decimation.minMax(x: [1, 2, 3], y: [3, 1, 2], buckets: 10)
        #expect(points.map(\.y) == [3, 1, 2])
    }

    @Test("Long series keep their spikes and their last point, within the budget")
    func spikes() {
        let n = 50_000
        let x = (0..<n).map(Double.init)
        var y = x.map { sin($0 / 500) }
        y[12_345] = 100
        y[30_000] = -100
        let points = Decimation.minMax(x: x, y: y, buckets: 200)
        #expect(points.count <= 401)
        #expect(points.contains { $0.y == 100 && $0.x == 12_345 })
        #expect(points.contains { $0.y == -100 })
        #expect(points.last?.x == Double(n - 1))
        #expect(points.map(\.x) == points.map(\.x).sorted())
        #expect(Set(points.map(\.id)).count == points.count)
    }

    @Test("Non-finite values are dropped")
    func nonFinite() {
        let points = Decimation.minMax(x: [0, 1, 2, 3], y: [1, .nan, .infinity, 2], buckets: 10)
        #expect(points.map(\.x) == [0, 3])
    }

    @Test("Means share x values across series so they stack")
    func means() {
        let x = (0..<1_000).map(Double.init)
        let a = Decimation.mean(x: x, y: x.map { _ in 1 }, buckets: 50)
        let b = Decimation.mean(x: x, y: x.map { $0.truncatingRemainder(dividingBy: 2) == 0 ? .nan : 2 }, buckets: 50)
        #expect(a.count == 50)
        #expect(a.map(\.x) == b.map(\.x))
        #expect(a.allSatisfy { $0.y == 1 })
        #expect(b.allSatisfy { abs($0.y - 1) < 1e-9 }, "NaN counts as zero")
    }
}

@Suite("Display state and formatting")
struct DisplayTests {
    @Test("Each state has its own glyph and title")
    func glyphs() {
        let all = RunDisplayState.allCases
        #expect(Set(all.map(\.symbol)).count == all.count)
        #expect(Set(all.map(\.title)).count == all.count)
    }

    @Test("Durations and counts")
    func formatting() {
        #expect(Formatting.duration(3_725).contains("1"))
        #expect(!Formatting.count(12_500_000).isEmpty)
        #expect(Formatting.score(nil) == "—")
    }

    @Test("Evaluation metrics read as labelled values, score first")
    func metrics() {
        #expect(Formatting.metric("survivalFraction", 0.98).value.contains("98"))
        #expect(Formatting.metric("largestPushNewtons", 287.4).value.contains("287"))
        #expect(Formatting.metric("strideLengthRatio", 1.25).label == "Stride length ratio")
        #expect(Formatting.metricOrder(["velocityError", "score", "energyPerMetre"]) == ["score", "energyPerMetre", "velocityError"])
    }

    @Test("Interventions are classed by what the supervisor did")
    func interventionKinds() {
        #expect(InterventionKind(action: "rollback") == .rollBack)
        #expect(InterventionKind(action: "fallback-checkpoint") == .rollBack)
        #expect(InterventionKind(action: "lower-learning-rate") == .adjust)
        #expect(InterventionKind(action: "advance-curriculum") == .progress)
        #expect(InterventionKind(action: "watch") == .watch)
        #expect(InterventionKind(action: "stop") == .stop)
        let kinds: [InterventionKind] = [.progress, .watch, .adjust, .rollBack, .stop]
        #expect(Set(kinds.map(\.symbol)).count == kinds.count)
    }

    @Test("Every sound cue has a bundled file that decodes")
    func bundledSounds() throws {
        let directory = try #require(AppSounds.bundledDirectory)
        for cue in SoundCue.allCases {
            let url = directory.appendingPathComponent("\(cue.rawValue).caf")
            let file = try AVAudioFile(forReading: url)
            let seconds = Double(file.length) / file.fileFormat.sampleRate
            #expect(seconds > 0.1 && seconds < 2.5, "\(cue.rawValue) is \(seconds) s")
        }
    }
}
