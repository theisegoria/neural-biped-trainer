import Foundation
import NeuralBipedKit

/// One evaluation report with the update it was taken at (from its file name, `<update>.json`).
struct EvaluationEntry: Identifiable, Sendable, Equatable {
    var id: String { fileName }
    var fileName: String
    var updateIndex: Int?
    var report: EvaluationReport
    /// File modification time places manual and training evaluations on one timeline.
    var recordedAt: Date? = nil

    /// Fraction of scenarios passed: the score the history chart draws.
    var score: Double {
        report.scenarios.isEmpty ? 0 : Double(report.scenarios.filter(\.passed).count) / Double(report.scenarios.count)
    }

    /// Robustness suites (pushes, friction, noise) are listed apart from the nominal suite.
    var isRobustness: Bool { report.suite.localizedCaseInsensitiveContains("robust") }
}

/// Everything the app shows about one run, as of one read of its folder. Arrays are compact: charts are decimated.
struct RunSnapshot: Sendable, Equatable {
    var status: RunStatus?
    /// Seconds since `status.json` was last written.
    var statusAge: TimeInterval?
    var charts = TrainingChartData()
    var latestMetrics: MetricsRecord?
    var interventions: [InterventionRecord] = []
    /// Ordered by recording time (then update index and file name); `latest.json` is not repeated here.
    var evaluations: [EvaluationEntry] = []
    /// Lines or files that could not be read, in plain words. Reading carries on past them.
    var problems: [String] = []
    /// The run has a checkpoint to resume, evaluate or export from.
    var hasRuntimeArtifacts = false
    var hasCheckpoint = false
    /// The run has an exported policy bundle.
    var hasExport = false
    /// The run has a recording of evaluation rollouts to replay.
    var hasRecording = false
    var isReferencePlayback = false
    /// Stage changes and interventions to mark on the charts, the stage of each update, and the standing-survival
    /// warning.
    var retention = RetentionSignals()

    var displayState: RunDisplayState {
        if isReferencePlayback { return .reference }
        return status == nil && hasRuntimeArtifacts ? .interrupted : RunDisplayState(status: status, statusAge: statusAge)
    }
}

/// Reads a run folder incrementally off the main thread: appended metrics and intervention lines, a replaced status,
/// new evaluation reports. Each `poll` reads only what changed since the last one.
actor RunTailer {
    let run: URL
    private var metricsTail = LineTail()
    private var interventionsTail = LineTail()
    private var logTail = LineTail()
    private var columns = MetricsColumns()
    private var interventions: [InterventionRecord] = []
    private var statusStamp: FileStamp?
    private var status: RunStatus?
    private var configurationStamp: FileStamp?
    private var configuration: RetentionConfiguration?
    /// The lines of `log.txt` about the curriculum, and the timeline built from them (rebuilt when they, the rollback
    /// records or the configuration change).
    private var logEntries: [CurriculumLogEntry] = []
    private var timeline = StageTimeline()
    private var timelineIsStale = true
    private var evaluationStamps: [String: FileStamp] = [:]
    private var evaluations: [String: EvaluationEntry] = [:]
    private var problems: [String] = []
    private let decoder = FormatsJSON.decoder()
    private let chartBuckets: Int

    init(run: URL, chartBuckets: Int = 240) {
        self.run = run
        self.chartBuckets = chartBuckets
    }

    /// Reads what changed and returns the run as it now stands.
    func poll(now: Date = Date()) -> RunSnapshot {
        readStatus()
        readConfiguration()
        // The log before the interventions: a rollback's record is written before its log line, so every rollback
        // line read here has its record read below.
        readLog()
        readMetrics()
        readInterventions()
        readEvaluations()
        let sorted = sortedEvaluations()
        if timelineIsStale {
            timeline = StageTimeline(entries: logEntries, finalStage: configuration?.finalStage,
                                     rollbackUpdates: StageTimeline.rollbackUpdates(in: interventions))
            timelineIsStale = false
        }
        let columns = columns
        let retention = RetentionSignals(configuration: configuration, timeline: timeline, interventions: interventions,
                                         evaluations: sorted, step: { columns.step(atUpdate: $0) })
        return RunSnapshot(status: status, statusAge: statusStamp.map { now.timeIntervalSince($0.modified) },
                           charts: columns.chartData(buckets: chartBuckets, actionCount: configuration?.actionCount),
                           latestMetrics: columns.last,
                           interventions: interventions, evaluations: sorted, problems: problems,
                           hasRuntimeArtifacts: statusStamp != nil || LibraryScanner.hasRuntimeArtifacts(in: run),
                           hasCheckpoint: hasCheckpoint(), hasExport: exists(RunLayout.url(RunLayout.export, in: run)),
                           hasRecording: exists(RunLayout.url(RunLayout.recording, in: run)),
                           isReferencePlayback: TrainingRun.isReferencePlayback(in: run), retention: retention)
    }

    private func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }

    private func hasCheckpoint() -> Bool {
        let folder = RunLayout.url(RunLayout.checkpoints, in: run)
        return ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).contains { $0.hasSuffix(".nbcheckpoint") }
    }

    private func readStatus() {
        let url = RunLayout.url(RunLayout.status, in: run)
        let stamp = FileStamp(url)
        guard stamp != statusStamp else { return }
        statusStamp = stamp
        guard stamp != nil else { status = nil; return }
        // The helper replaces the file atomically, so a read sees a whole status; keep the last good one if not.
        if let data = try? Data(contentsOf: url), let decoded = try? decoder.decode(RunStatus.self, from: data) {
            status = decoded
        }
    }

    /// `run.json` is written once at the start; read it again only if it changes. One that cannot be read gives no
    /// configuration (the session's settings report it).
    private func readConfiguration() {
        let stamp = FileStamp(RunLayout.url(RunLayout.configuration, in: run))
        guard stamp != configurationStamp else { return }
        configurationStamp = stamp
        let next = stamp == nil ? nil : RetentionConfiguration.read(from: run)
        if next != configuration {
            configuration = next
            timelineIsStale = true
        }
    }

    /// Keeps the log lines about the curriculum; the rest of the log is not needed here.
    private func readLog() {
        let (lines, reset) = logTail.read(RunLayout.url(RunLayout.log, in: run))
        if reset {
            logEntries.removeAll()
            timelineIsStale = true
        }
        for line in lines {
            if let entry = CurriculumLogEntry(line: String(decoding: line, as: UTF8.self)) {
                logEntries.append(entry)
                timelineIsStale = true
            }
        }
    }

    private func readMetrics() {
        let (lines, reset) = metricsTail.read(RunLayout.url(RunLayout.metrics, in: run))
        if reset { columns = MetricsColumns() }
        var bad = 0
        for line in lines {
            if let record = try? decoder.decode(MetricsRecord.self, from: line) { columns.append(record) } else { bad += 1 }
        }
        if bad > 0 { note(String(localized: "\(bad) lines of \(RunLayout.metrics) could not be read and were skipped.")) }
    }

    private func readInterventions() {
        let (lines, reset) = interventionsTail.read(RunLayout.url(RunLayout.interventions, in: run))
        if reset {
            interventions.removeAll()
            timelineIsStale = true
        }
        var bad = 0
        for line in lines {
            if let record = try? decoder.decode(InterventionRecord.self, from: line) {
                interventions.append(record)
                if record.action == "rollback" { timelineIsStale = true }
            } else {
                bad += 1
            }
        }
        if bad > 0 { note(String(localized: "\(bad) lines of \(RunLayout.interventions) could not be read and were skipped.")) }
    }

    private func readEvaluations() {
        let folder = RunLayout.url(RunLayout.evaluations, in: run)
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [])
            .filter { $0.hasSuffix(".json") && !$0.hasPrefix(".") && $0 != "latest.json" }
        let present = Set(names)
        for gone in evaluations.keys where !present.contains(gone) {
            evaluations[gone] = nil
            evaluationStamps[gone] = nil
        }
        for name in names {
            let url = folder.appendingPathComponent(name)
            let stamp = FileStamp(url)
            guard stamp != evaluationStamps[name] else { continue }
            evaluationStamps[name] = stamp
            guard let data = try? Data(contentsOf: url), let report = try? decoder.decode(EvaluationReport.self, from: data) else {
                note(String(localized: "The evaluation report \(name) could not be read."))
                continue
            }
            let stem = url.deletingPathExtension().lastPathComponent
            let digits = stem.hasPrefix("update-") ? stem.dropFirst("update-".count) : stem[...]
            evaluations[name] = EvaluationEntry(fileName: name, updateIndex: Int(digits), report: report, recordedAt: stamp?.modified)
        }
    }

    private func sortedEvaluations() -> [EvaluationEntry] {
        evaluations.values.sorted {
            if let a = $0.recordedAt, let b = $1.recordedAt, a != b { return a < b }
            return switch ($0.updateIndex, $1.updateIndex) {
            case let (a?, b?) where a != b: a < b
            case (_?, nil): true
            case (nil, _?): false
            default: $0.fileName < $1.fileName
            }
        }
    }

    private func note(_ problem: String) {
        guard !problems.contains(problem) else { return }
        problems.append(problem)
        if problems.count > 20 { problems.removeFirst() }
    }
}
