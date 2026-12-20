import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

private func jsonLines<T: Encodable>(_ records: [T]) throws -> Data {
    let encoder = FormatsJSON.compactEncoder()
    return try records.reduce(Data()) { $0 + (try encoder.encode($1)) + Data([0x0A]) }
}

/// A training evaluation whose stand scenario has these metrics.
private func standEvaluation(_ update: Int?, seconds: Double? = nil, fraction: Double? = nil, fileName: String? = nil,
                             suite: String = "locomotion") -> EvaluationEntry {
    var metrics: [String: Double] = [:]
    metrics[EvaluationMetric.meanSurvivalSeconds.rawValue] = seconds
    metrics[EvaluationMetric.survivalFraction.rawValue] = fraction
    let report = EvaluationReport(suite: suite, scenarios: [.init(name: "stand", passed: true, metrics: metrics),
                                                            .init(name: "walk", passed: false, metrics: [:])])
    return EvaluationEntry(fileName: fileName ?? update.map { String(format: "update-%06d.json", $0) } ?? "manual.json",
                           updateIndex: update, report: report)
}

/// A log line as `RunLog` writes it.
private func logged(_ message: String) -> String { "2026-12-21T10:00:00 \(message)" }

private func progress(_ update: Int, _ stage: String) -> String {
    logged("update \(update)  samples \(update * 4096)  return 12.5  length 210.0  12000 samples/s  lr 3.00e-04  stage \(stage)  health healthy")
}

@Suite("Retention signals")
struct RetentionTests {
    @Test("Mean log-std is entropy / A − ½ − ln √(2π)")
    func meanLogStd() {
        let logStds = [-0.5, -0.7, -1.1, 0.2]
        let entropy = logStds.reduce(0, +) + Double(logStds.count) * (0.5 + log(sqrt(2 * Double.pi)))
        let derived = PolicyNoise.meanLogStd(entropy: entropy, actionCount: logStds.count)
        #expect(abs(derived - logStds.reduce(0, +) / Double(logStds.count)) < 1e-12)
        #expect(abs(PolicyNoise.meanLogStd(entropy: 37, actionCount: 37) - (1 - 0.5 - log(sqrt(2 * Double.pi)))) < 1e-12)
        #expect(PolicyNoise.meanLogStd(entropy: 3, actionCount: 0).isNaN)
        #expect(PolicyNoise.meanLogStd(entropy: .nan, actionCount: 37).isNaN)

        var columns = MetricsColumns()
        for i in 1...20 { columns.append(SampleRuns.metrics(i)) }
        let charts = columns.chartData(buckets: 240, actionCount: 37)
        #expect(charts.meanLogStd.count == 20)
        for (point, i) in zip(charts.meanLogStd, 1...20) {
            #expect(point.x == Double(SampleRuns.metrics(i).totalSteps))
            #expect(abs(point.y - (SampleRuns.metrics(i).entropy / 37 - 0.5 - log(sqrt(2 * Double.pi)))) < 1e-12)
        }
        #expect(columns.chartData(buckets: 240).meanLogStd.isEmpty)
        #expect(charts.learningRate.count == 20 && charts.episodeLength.count == 20)
        #expect(columns.step(atUpdate: 5) == Double(SampleRuns.metrics(5).totalSteps))
        #expect(columns.step(atUpdate: 21) == nil)
        #expect(columns.step(atUpdate: 0) == nil)
    }

    @Test("Log lines about the curriculum are recognised; others are not")
    func logEntries() {
        #expect(CurriculumLogEntry(line: logged(#"Started: 1024 environments, 8 threads, stage "assisted-standing"; seed 0."#))
                == .started(stage: "assisted-standing"))
        #expect(CurriculumLogEntry(line: logged(#"Resumed at update 40 (163840 samples) in stage "assisted-walking"; environments restart their episodes."#))
                == .resumed(update: 40, stage: "assisted-walking"))
        #expect(CurriculumLogEntry(line: logged("Evaluation at update 50 (stage assisted-standing): 100% of 1 scenarios passed."))
                == .evaluation(update: 50, stage: "assisted-standing"))
        #expect(CurriculumLogEntry(line: logged("Evaluation at update 125 (whole suite): 20% of 10 scenarios passed."))
                == .evaluation(update: 125, stage: nil))
        #expect(CurriculumLogEntry(line: logged(#"Curriculum: Promoted from "assisted-standing" to "assisted-walking"."#))
                == .promoted(from: "assisted-standing", to: "assisted-walking", byFallback: false))
        #expect(CurriculumLogEntry(line: logged(#"Curriculum: Promoted from "a" to "b" on training statistics (weaker than evaluation)."#))
                == .promoted(from: "a", to: "b", byFallback: true))
        #expect(CurriculumLogEntry(line: logged(#"Curriculum: Stepped back from "walking" to "assisted-walking" after a regression."#))
                == .steppedBack(from: "walking", to: "assisted-walking"))
        #expect(CurriculumLogEntry(line: logged("Supervisor: kl-spike → Rolled back to best.nbcheckpoint (run update 70) with learning rate 0.0001.")) == .rolledBack)
        #expect(CurriculumLogEntry(line: progress(60, "assisted-walking")) == .progress(update: 60, stage: "assisted-walking"))
        #expect(CurriculumLogEntry(line: "update 7  samples 1  return 1  length 1  1 samples/s  lr 1e-4  stage walking  health ok")
                == .progress(update: 7, stage: "walking"))
        #expect(CurriculumLogEntry(line: logged(#"Curriculum: 1 of 2 passes in a row toward leaving "assisted-standing"."#)) == nil)
        #expect(CurriculumLogEntry(line: logged("Supervisor: kl-spike → lower-learning-rate. KL 0.09 above 0.05.")) == nil)
        #expect(CurriculumLogEntry(line: logged("Recovered walking from verified update 90 with fresh Adam moments.")) == nil)
    }

    @Test("Stage changes are placed at the evaluation that caused them; a fallback promotion only after the last update named")
    func stageTimeline() {
        let timeline = StageTimeline(entries: [
            .started(stage: "a"), .progress(update: 1, stage: "a"), .evaluation(update: 25, stage: "a"),
            .evaluation(update: 50, stage: "a"), .promoted(from: "a", to: "b", byFallback: false), .progress(update: 60, stage: "b"),
            .progress(update: 70, stage: "b"), .promoted(from: "b", to: "c", byFallback: true), .progress(update: 80, stage: "c"),
            .evaluation(update: 90, stage: nil),
        ], finalStage: "c", rollbackUpdates: [])
        #expect(timeline.events.map(\.update) == [50, 71])
        #expect(timeline.events.map(\.exact) == [true, false])
        #expect(timeline.events.map(\.byFallback) == [false, true])
        #expect(timeline.stage(atUpdate: 1)?.stage == "a")
        #expect(timeline.stage(atUpdate: 50)?.stage == "a")
        #expect(timeline.stage(atUpdate: 51)?.stage == "b")
        #expect(timeline.stage(atUpdate: 71)?.stage == "b")
        #expect(timeline.stage(atUpdate: 72).map { [$0.stage, String($0.exact)] } == ["c", "false"])
        #expect(timeline.stage(atUpdate: 0) == nil)
        #expect(timeline.evaluationStages == [25: "a", 50: "a", 90: "c"])
        #expect(timeline.warnings.isEmpty)
        #expect(timeline.currentStage == "c")
    }

    @Test("A resume drops what the log said about the updates it repeats")
    func resume() {
        let timeline = StageTimeline(entries: [
            .started(stage: "a"), .evaluation(update: 50, stage: "a"), .promoted(from: "a", to: "b", byFallback: false),
            .progress(update: 60, stage: "b"), .evaluation(update: 75, stage: "b"), .resumed(update: 40, stage: "a"),
            .progress(update: 50, stage: "a"),
        ], finalStage: "b", rollbackUpdates: [])
        #expect(timeline.events.isEmpty)
        #expect(timeline.evaluationStages.isEmpty)
        #expect(timeline.stage(atUpdate: 55)?.stage == "a")
        #expect(timeline.stage(atUpdate: 30)?.stage == "a")
    }

    @Test("A rollback into another stage is a stage change at its intervention's update; its causes count once")
    func rollback() {
        func record(_ update: Int, _ time: Double, _ signal: String, _ action: String = "rollback") -> InterventionRecord {
            InterventionRecord(timeSeconds: time, updateIndex: update, signal: signal, action: action, detail: "")
        }
        let records = [record(40, 30, "action-saturation", "watch"), record(85, 70, "kl-spike"), record(85, 70.001, "return-collapsed"),
                       record(120, 95, "kl-spike")]
        #expect(StageTimeline.rollbackUpdates(in: records) == [85, 120])

        let timeline = StageTimeline(entries: [
            .started(stage: "b"), .progress(update: 80, stage: "b"), .rolledBack, .progress(update: 90, stage: "a"),
            .rolledBack, .progress(update: 130, stage: "a"), .rolledBack, .progress(update: 140, stage: "b"),
        ], finalStage: "b", rollbackUpdates: [85, 120])
        #expect(timeline.events.map(\.update) == [85, 131])
        #expect(timeline.events.map(\.kind) == [.rolledBack, .rolledBack])
        #expect(timeline.events.first?.from == "b" && timeline.events.first?.to == "a")
        #expect(timeline.stage(atUpdate: 85)?.stage == "b")
        #expect(timeline.stage(atUpdate: 86)?.stage == "a")
        // The third rollback line has no record: placed after the last update named, inexact, with a warning.
        #expect(timeline.events.map(\.exact) == [true, false])
        #expect(timeline.stage(atUpdate: 132).map { [$0.stage, String($0.exact)] } == ["b", "false"])
        #expect(timeline.warnings.count == 1)
    }

    @Test("The standing-survival warning appears below half of the stage's best, not at or above half")
    func warningThreshold() throws {
        let timeline = StageTimeline(entries: [
            .started(stage: "assisted-walking"), .evaluation(update: 50, stage: "assisted-walking"),
            .evaluation(update: 75, stage: "assisted-walking"),
        ], finalStage: "walking", rollbackUpdates: [])
        func warning(latest: Double) -> RetentionWarning? {
            RetentionWarning.evaluate([standEvaluation(50, seconds: 8.4), standEvaluation(75, seconds: latest)],
                                      timeline: timeline, configuration: nil)
        }
        let below = try #require(warning(latest: 3.1))
        #expect(below.text == "Standing survival fell to \(RetentionWarning.seconds(3.1)) s, under half of this stage's best (\(RetentionWarning.seconds(8.4)) s).")
        if Locale.current.decimalSeparator == "." {
            #expect(below.text == "Standing survival fell to 3.1 s, under half of this stage's best (8.4 s).")
        }
        #expect(below.stage == "assisted-walking")
        #expect(below.update == 75 && below.bestUpdate == 50)
        #expect(below.latest == 3.1 && below.best == 8.4)
        #expect(below.measure == .seconds)
        #expect(warning(latest: 4.2 - 1e-9) != nil)
        #expect(warning(latest: 4.2) == nil)
        #expect(warning(latest: 5) == nil)
        #expect(warning(latest: 9) == nil)
    }

    @Test("Only the latest training evaluation's stage counts; manual and robustness evaluations are ignored")
    func warningScope() {
        let timeline = StageTimeline(entries: [
            .started(stage: "a"), .evaluation(update: 25, stage: "a"), .promoted(from: "a", to: "b", byFallback: false),
            .evaluation(update: 50, stage: "b"), .evaluation(update: 75, stage: "b"),
        ], finalStage: "b", rollbackUpdates: [])
        // The best in another stage does not count.
        #expect(RetentionWarning.evaluate([standEvaluation(25, seconds: 10), standEvaluation(50, seconds: 3), standEvaluation(75, seconds: 3)],
                                          timeline: timeline, configuration: nil) == nil)
        // A manual evaluation and a robustness suite after the latest training evaluation are not it.
        #expect(RetentionWarning.evaluate([standEvaluation(50, seconds: 8.4), standEvaluation(75, seconds: 8),
                                           standEvaluation(nil, seconds: 1, fileName: "manual-1-abc.json"),
                                           standEvaluation(75, seconds: 0.5, fileName: "update-000075-robustness.json", suite: "robustness")],
                                          timeline: timeline, configuration: nil) == nil)
        // Without seconds, the survival fraction.
        let fraction = RetentionWarning.evaluate([standEvaluation(50, fraction: 0.9), standEvaluation(75, fraction: 0.3)],
                                                 timeline: timeline, configuration: nil)
        #expect(fraction?.measure == .fraction)
        #expect(fraction?.text == "Standing survival fell to \(RetentionWarning.percent(0.3)), under half of this stage's best (\(RetentionWarning.percent(0.9))).")
        // No stand scenario, or no stage for the evaluation: no warning.
        #expect(RetentionWarning.evaluate([standEvaluation(50, seconds: 8.4), standEvaluation(75, seconds: 3)],
                                          timeline: StageTimeline(), configuration: nil) == nil)
    }

    @Test("The hint depends on whether the curriculum restores the stage's best")
    func hint() throws {
        let timeline = StageTimeline(entries: [.started(stage: "b"), .evaluation(update: 50, stage: "b"), .evaluation(update: 75, stage: "b")],
                                     finalStage: "b", rollbackUpdates: [])
        let evaluations = [standEvaluation(50, seconds: 8.4), standEvaluation(75, seconds: 3.1)]
        func hint(_ configuration: RetentionConfiguration?) throws -> String? {
            try #require(RetentionWarning.evaluate(evaluations, timeline: timeline, configuration: configuration)).hint
        }
        #expect(try hint(nil) == nil)
        #expect(try hint(RetentionConfiguration(stages: ["a", "b"], demotionRestores: [nil])) == "Turn on Recover previous stage in Setup")
        #expect(try hint(RetentionConfiguration(stages: ["a", "b", "c"], demotionRestores: [true, nil])) == RetentionWarning.hintText)
        #expect(try hint(RetentionConfiguration(stages: ["a", "b", "c"], demotionRestores: [true, true])) == nil)
        // Without demotion rules the toggle would change nothing.
        #expect(try hint(RetentionConfiguration(stages: ["a", "b"])) == nil)

        // The same reading as Setup's "Recover previous stage", from the run.json the Studio writes.
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var settings = StudioRunSettings()
        try RunConfigurationMapping.write(settings, to: folder.url)
        let off = try #require(RetentionConfiguration.read(from: folder.url))
        #expect(off.hasDemotion && !off.restoresStageBest)
        #expect(try hint(off) == RetentionWarning.hintText)
        settings.curriculum.restoreStageBest = true
        try RunConfigurationMapping.write(settings, to: folder.url)
        let on = try #require(RetentionConfiguration.read(from: folder.url))
        #expect(on.restoresStageBest)
        #expect(on.actionCount != nil && on.stages.count >= 2)
        #expect(try hint(on) == nil)
    }

    @Test("The tailer marks stage changes and interventions at their updates, derives log-std and warns on standing survival")
    func tailer() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = folder.url.appendingPathComponent("run", isDirectory: true)
        try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
        try Data(TrialFixtures.configuration.utf8).write(to: RunLayout.url(RunLayout.configuration, in: run))
        try jsonLines((1...130).map { SampleRuns.metrics($0) }).write(to: RunLayout.url(RunLayout.metrics, in: run))
        func record(_ update: Int, _ time: Double, _ signal: String, _ action: String) -> InterventionRecord {
            InterventionRecord(timeSeconds: time, updateIndex: update, signal: signal, action: action, detail: "\(signal) detail")
        }
        try jsonLines([record(40, 30, "action-saturation", "watch"), record(75, 60, "curriculum-regression", "keep-current"),
                       record(85, 70, "kl-spike", "rollback"), record(85, 70, "return-collapsed", "rollback")])
            .write(to: RunLayout.url(RunLayout.interventions, in: run))
        let log = [
            logged(#"Started: 1024 environments, 8 threads, stage "assisted-standing"; seed 0."#),
            progress(1, "assisted-standing"), progress(10, "assisted-standing"),
            logged("Evaluation at update 25 (stage assisted-standing): 0% of 1 scenarios passed."),
            logged(#"Curriculum: 1 of 2 passes in a row toward leaving "assisted-standing"."#),
            logged("Evaluation at update 50 (stage assisted-standing): 100% of 1 scenarios passed."),
            logged(#"Curriculum: Promoted from "assisted-standing" to "assisted-walking"."#),
            progress(60, "assisted-walking"),
            logged("Evaluation at update 75 (stage assisted-walking): 50% of 2 scenarios passed."),
            logged(#"Curriculum: Stepped back from "assisted-walking" to "assisted-standing" after a regression."#),
            progress(80, "assisted-standing"),
            logged("Supervisor: kl-spike, return-collapsed → Rolled back to update-000070.nbcheckpoint (run update 70) with learning rate 0.0001."),
            progress(90, "assisted-walking"),
            logged("Evaluation at update 100 (stage assisted-walking): 100% of 2 scenarios passed."),
            logged(#"Curriculum: Promoted from "assisted-walking" to "walking"."#),
            logged("Evaluation at update 110 (whole suite): 60% of 10 scenarios passed."),
        ]
        try Data((log.joined(separator: "\n") + "\n").utf8).write(to: RunLayout.url(RunLayout.log, in: run))
        let evaluations = RunLayout.url(RunLayout.evaluations, in: run)
        try FileManager.default.createDirectory(at: evaluations, withIntermediateDirectories: true)
        for (update, seconds) in [(25, 6.0), (50, 8.0), (75, 9.0), (100, 9.5), (110, 8.4)] {
            try FormatsJSON.write(standEvaluation(update, seconds: seconds).report, to: evaluations.appendingPathComponent(String(format: "update-%06d.json", update)))
        }

        let tailer = RunTailer(run: run, chartBuckets: 240)
        var snapshot = await tailer.poll()
        let retention = snapshot.retention
        #expect(retention.actionCount == 37)
        #expect(retention.restoresStageBest == false)
        #expect(retention.timeline.warnings.isEmpty)
        let stages = retention.stageMarkers
        #expect(stages.map(\.update) == [50, 75, 85, 100])
        #expect(stages.map(\.kind) == [.promoted(from: "assisted-standing", to: "assisted-walking", byFallback: false),
                                       .steppedBack(from: "assisted-walking", to: "assisted-standing"),
                                       .rolledBack(from: "assisted-standing", to: "assisted-walking"),
                                       .promoted(from: "assisted-walking", to: "walking", byFallback: false)])
        #expect(stages.map(\.step) == [50, 75, 85, 100].map { Optional(Double(SampleRuns.metrics($0).totalSteps)) })
        #expect(stages.map(\.exact) == [true, true, true, true])
        #expect(stages.first?.title == "Promoted from \(Formatting.plainWords("assisted-standing")) to \(Formatting.plainWords("assisted-walking"))")
        let interventions = retention.markers.filter { !$0.isStageChange }
        #expect(interventions.map(\.update) == [40, 75, 85, 85])
        #expect(interventions.filter(\.isActionSaturation).map(\.update) == [40])
        #expect(retention.markers.map(\.update) == retention.markers.map(\.update).sorted())
        #expect(retention.timeline.stage(atUpdate: 51)?.stage == "assisted-walking")
        #expect(retention.timeline.stage(atUpdate: 76)?.stage == "assisted-standing")
        #expect(retention.timeline.stage(atUpdate: 86)?.stage == "assisted-walking")
        #expect(retention.timeline.stage(atUpdate: 101)?.stage == "walking")
        #expect(retention.timeline.evaluationStages[110] == "walking")
        #expect(retention.warning == nil)
        #expect(snapshot.charts.meanLogStd.count == 130)
        #expect(snapshot.problems.isEmpty)

        // A later whole-suite evaluation in the final stage under half of that stage's best.
        try FormatsJSON.write(standEvaluation(125, seconds: 3.1).report, to: evaluations.appendingPathComponent("update-000125.json"))
        let handle = try FileHandle(forWritingTo: RunLayout.url(RunLayout.log, in: run))
        try handle.seekToEnd()
        try handle.write(contentsOf: Data((logged("Evaluation at update 125 (whole suite): 20% of 10 scenarios passed.") + "\n").utf8))
        try handle.close()
        snapshot = await tailer.poll()
        let warning = try #require(snapshot.retention.warning)
        #expect(warning.stage == "walking")
        #expect(warning.update == 125 && warning.bestUpdate == 110)
        #expect(warning.text == "Standing survival fell to \(RetentionWarning.seconds(3.1)) s, under half of this stage's best (\(RetentionWarning.seconds(8.4)) s).")
        #expect(warning.hint == RetentionWarning.hintText)
    }
}
