import Foundation

/// What a demo run folder holds once written.
public struct DemoRunSummary: Sendable, Equatable {
    public var folder: URL
    public var spec: DemoRunSpec
    public var state: RunStatus.State
    public var health: RunStatus.Health
    public var metricsLines: Int
    public var interventions: Int
    public var evaluations: Int
    public var recordingFrames: Int
}

/// Writes a complete, plausible run folder (`RunLayout`) for a demo scenario, without training anything.
///
/// Every file goes through the real Formats types and encoders (`RunStatus`, `MetricsRecord`, `InterventionRecord`,
/// `EvaluationReport`, `FormatsJSON`, `FrameHeader`, `FramePacket`, `FrameStream`), so the bytes are what training
/// writes. The output depends only on the spec: the same spec gives the same bytes. Checkpoints and the exported
/// policy bundle are not written; they need real network weights.
public struct DemoRunWriter: Sendable {
    /// When set, every file's modification date is set to this date minus the scenario's age (seconds for a live
    /// run, days for an old one), so a library sorts and ages naturally. Contents do not depend on it.
    public var referenceDate: Date?
    /// Length of the recording, in seconds.
    public var recordingDuration: Double

    public init(referenceDate: Date? = nil, recordingDuration: Double = 10) {
        self.referenceDate = referenceDate
        self.recordingDuration = recordingDuration
    }

    /// Writes the run into `run`, creating the folder if needed and replacing the files it writes.
    @discardableResult
    public func write(_ spec: DemoRunSpec, to run: URL) throws -> DemoRunSummary {
        let timeline = DemoTimeline(spec.scenario, seed: spec.seed)
        let files = FileManager.default
        try files.createDirectory(at: run, withIntermediateDirectories: true)
        let configuration = DemoRunConfiguration(spec: spec, timeline: timeline)
        try FormatsJSON.write(configuration, to: RunLayout.url(RunLayout.configuration, in: run))

        var log = DemoRunLog()
        log.start(spec: spec, configuration: configuration)
        var curves = DemoTrainingCurves(timeline: timeline, seed: spec.seed)
        var evaluationGenerator = SeededGenerator(seed: spec.seed ^ 0xE7A1)
        let encoder = FormatsJSON.compactEncoder()
        var metricsData = Data(), interventionData = Data()
        var interventionCount = 0, evaluationCount = 0
        var latestScore: Double?, bestScore: Double?, firstPass: Int?, bestUpdate: Int?
        var last: DemoTrainingCurves.Update?
        var lastIntervention: InterventionRecord?

        if timeline.writtenUpdates > 0 {
            let evaluations = RunLayout.url(RunLayout.evaluations, in: run)
            try files.createDirectory(at: evaluations, withIntermediateDirectories: true)
            log.add(2.5, "training started; curriculum stage '\(curves.stage)'")
            metricsData.reserveCapacity(timeline.writtenUpdates * 640)
            for k in 0..<timeline.writtenUpdates {
                let update = curves.next()
                metricsData.append(try encoder.encode(update.metrics))
                metricsData.append(0x0A)
                for record in update.interventions {
                    interventionData.append(try encoder.encode(record))
                    interventionData.append(0x0A)
                    interventionCount += 1
                    lastIntervention = record
                    log.intervention(record)
                }
                if k % timeline.logInterval == 0 || k == timeline.writtenUpdates - 1 { log.update(update.metrics) }
                let isLast = k == timeline.writtenUpdates - 1
                let due = (k + 1) % timeline.evaluationInterval == 0 || (isLast && timeline.state == .finished)
                if due, update.metrics.policyLoss.isFinite {
                    let (report, score) = DemoEvaluations.report(skill: update.skill, generator: &evaluationGenerator)
                    let data = try FormatsJSON.prettyEncoder().encode(report) + Data([0x0A])
                    try FormatsJSON.writeAtomically(data, to: evaluations.appendingPathComponent(DemoEvaluations.fileName(update: k)))
                    try FormatsJSON.writeAtomically(data, to: evaluations.appendingPathComponent("latest.json"))
                    evaluationCount += 1
                    latestScore = score
                    if score > (bestScore ?? -1) { bestScore = score; bestUpdate = k }
                    if report.passed, firstPass == nil { firstPass = k }
                    log.evaluation(update: k, report: report, score: score, seconds: update.metrics.wallTimeSeconds)
                }
                last = update
            }
            if timeline.tornTail {
                // The helper died while appending: half a metrics line and half an intervention line.
                let next = curves.next()
                let line = try encoder.encode(next.metrics)
                metricsData.append(line.prefix(line.count * 3 / 5))
                let record = InterventionRecord(timeSeconds: next.metrics.wallTimeSeconds, updateIndex: next.metrics.updateIndex,
                                                signal: "kl-spike", action: "lower-learning-rate",
                                                detail: "Approximate KL 0.071 exceeded the 0.05 limit.")
                let torn = try encoder.encode(record)
                interventionData.append(torn.prefix(torn.count / 2))
            }
            try FormatsJSON.writeAtomically(metricsData, to: RunLayout.url(RunLayout.metrics, in: run))
            try FormatsJSON.writeAtomically(interventionData, to: RunLayout.url(RunLayout.interventions, in: run))
        }

        let elapsed = last?.metrics.wallTimeSeconds ?? 3.0
        let totalSteps = timeline.writtenUpdates * timeline.stepsPerUpdate
        var health = RunStatus.Health.healthy
        var message: String?
        var samplesPerSecond = totalSteps > 0 ? Double(totalSteps) / elapsed : 0
        switch spec.scenario {
        case .passed:
            message = "Passed every scenario of the \(DemoEvaluations.suite) suite at update \(firstPass ?? timeline.writtenUpdates - 1); budget completed."
        case .training:
            health = .watching
            message = "Approximate KL has been above 0.025 for \(timeline.watchingTail) updates; watching."
            samplesPerSecond = curves.collectRate
        case .paused:
            message = "Paused by the user."
            samplesPerSecond = 0
        case .failed:
            health = .failing
            message = lastIntervention?.detail
        case .stopped:
            message = "Stopped by the user at update \(timeline.writtenUpdates - 1)."
        case .preparing:
            message = "Building MuJoCo models and worker pool."
        case .recovering:
            health = .recovering
            let target = curves.rollbackTargets.last ?? 0
            message = "Rolling back to update \(target) after non-finite losses at update \(timeline.writtenUpdates - 1); learning rate halved."
            samplesPerSecond = 0
        case .long:
            message = String(format: "Budget completed; best evaluation score %.3f at update %d.", bestScore ?? 0, bestUpdate ?? 0)
        case .torn:
            samplesPerSecond = curves.collectRate
        }
        let status = RunStatus(state: timeline.state, progress: timeline.state == .finished ? 1 : Double(timeline.writtenUpdates) / Double(timeline.plannedUpdates),
                               totalSteps: totalSteps, updateIndex: max(0, timeline.writtenUpdates - 1), elapsedSeconds: elapsed,
                               samplesPerSecond: samplesPerSecond, curriculumStage: curves.stage,
                               latestEvaluationScore: latestScore, bestEvaluationScore: bestScore, health: health, message: message)
        try FormatsJSON.write(status, to: RunLayout.url(RunLayout.status, in: run))

        var recordingFrames = 0
        if timeline.hasRecording {
            recordingFrames = try DemoRecording.write(to: RunLayout.url(RunLayout.recording, in: run), seed: spec.seed,
                                                      duration: recordingDuration)
        }
        switch timeline.state {
        case .finished: log.add(elapsed, "run finished: \(message ?? "")")
        case .failed: log.add(elapsed, "run failed: \(message ?? "")")
        case .stopped: log.add(elapsed, "stop requested; checkpoint written; exiting")
        case .paused: log.add(elapsed, "pause requested; collection and updates suspended")
        default: break
        }
        var logText = log.text
        if timeline.tornTail { logText += "\(DemoRunLog.stamp(elapsed + 1.3)) update \(timeline.writtenUpdates)  return 2" }
        try FormatsJSON.writeAtomically(Data(logText.utf8), to: RunLayout.url(RunLayout.log, in: run))

        if let referenceDate { try Self.setModificationDates(in: run, to: referenceDate.addingTimeInterval(-timeline.ageSeconds)) }
        return DemoRunSummary(folder: run, spec: spec, state: timeline.state, health: health, metricsLines: timeline.writtenUpdates,
                              interventions: interventionCount, evaluations: evaluationCount, recordingFrames: recordingFrames)
    }

    private static func setModificationDates(in folder: URL, to date: Date) throws {
        let files = FileManager.default
        guard let enumerator = files.enumerator(at: folder, includingPropertiesForKeys: nil) else { return }
        for case let url as URL in enumerator {
            try files.setAttributes([.modificationDate: date], ofItemAtPath: url.path)
        }
        try files.setAttributes([.modificationDate: date], ofItemAtPath: folder.path)
    }
}
