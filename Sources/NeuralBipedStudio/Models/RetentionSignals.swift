import Foundation
import NeuralBipedKit

// Signals that show whether a run keeps what it learned: policy noise from the logged entropy, the curriculum stage of
// every update with markers where it changed, supervisor interventions, and a warning when standing survival falls
// well below the best seen in the current stage.
//
// The stage of each update comes from `log.txt`, the most direct record of it: the helper names the stage evaluated
// in every "Evaluation at update N (stage X)" line, logs every promotion and step back right after the evaluation that
// caused it, and names the stage in effect in its progress line (update 1 and every tenth). `status.json` holds only
// the current stage, `metrics.jsonl` and the evaluation reports none. A rollback can restore a checkpoint from another
// stage without a curriculum line; its update comes from the `rollback` record in `interventions.jsonl` and its stage
// from the next log line that names one. `Scripts/run-timeline.py` reads the same sources the same way.

/// Policy noise derived from the metrics stream.
enum PolicyNoise {
    /// ½ + ln √(2π), the entropy of a unit Gaussian per dimension.
    static let unitGaussianEntropy = 0.5 + 0.5 * log(2 * Double.pi)

    /// The mean log standard deviation of the policy's diagonal Gaussian, from the summed (pre-tanh) entropy the trainer
    /// logs: `entropy / A − ½ − ln √(2π)`, with `A` the action count. NaN when either is unusable.
    static func meanLogStd(entropy: Double, actionCount: Int) -> Double {
        guard actionCount > 0, entropy.isFinite else { return .nan }
        return entropy / Double(actionCount) - unitGaussianEntropy
    }
}

/// What the retention signals need from a run's `run.json`, read leniently: a field this build cannot read is nil.
struct RetentionConfiguration: Decodable, Sendable, Equatable {
    /// `ppo.network.actionCount`.
    var actionCount: Int?
    /// `curriculum[].name`, in order.
    var stages: [String] = []
    /// `restoreStageBest` of each stage's demotion rule, for the stages that have one.
    var demotionRestores: [Bool?] = []

    /// The last stage, which "whole suite" evaluations belong to.
    var finalStage: String? { stages.last }
    var hasDemotion: Bool { !demotionRestores.isEmpty }
    /// After a step back the run restores the stage's best policy: what Setup's "Recover previous stage" shows as on
    /// (every demotion rule sets `restoreStageBest`).
    var restoresStageBest: Bool { hasDemotion && demotionRestores.allSatisfy { $0 == true } }

    init(actionCount: Int? = nil, stages: [String] = [], demotionRestores: [Bool?] = []) {
        self.actionCount = actionCount
        self.stages = stages
        self.demotionRestores = demotionRestores
    }

    private struct Stage: Decodable {
        var name: String?
        var demotion: Demotion?
        init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: LenientKey.self)
            name = c.lenient("name")
            demotion = c.lenient("demotion")
        }
    }

    private struct Demotion: Decodable {
        var restoreStageBest: Bool?
        init(from decoder: any Decoder) throws {
            restoreStageBest = try decoder.container(keyedBy: LenientKey.self).lenient("restoreStageBest")
        }
    }

    private struct Network: Decodable {
        var actionCount: Int?
        init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: LenientKey.self)
            let network = try? c.nestedContainer(keyedBy: LenientKey.self, forKey: LenientKey("network"))
            actionCount = network?.lenient("actionCount")
        }
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: LenientKey.self)
        actionCount = c.lenient("ppo", as: Network.self)?.actionCount
        let curriculum: [Stage] = c.lenient("curriculum") ?? []
        stages = curriculum.compactMap(\.name)
        demotionRestores = curriculum.compactMap { $0.demotion.map(\.restoreStageBest) }
    }

    /// The run's configuration, or nil when it has no `run.json` this build can read.
    static func read(from run: URL) -> RetentionConfiguration? {
        guard let data = try? Data(contentsOf: RunLayout.url(RunLayout.configuration, in: run)) else { return nil }
        return try? FormatsJSON.decoder().decode(RetentionConfiguration.self, from: data)
    }
}

/// A line of `log.txt` that bears on the curriculum stage.
enum CurriculumLogEntry: Sendable, Equatable {
    /// "Started: … stage "X"; …"
    case started(stage: String)
    /// "Resumed at update N (M samples) in stage "X"; …": updates after N are run again.
    case resumed(update: Int, stage: String)
    /// "Evaluation at update N (stage X): …", or "(whole suite)" for the final stage (`stage` nil).
    case evaluation(update: Int, stage: String?)
    /// "Curriculum: Promoted from "A" to "B"." (or "… on training statistics (weaker than evaluation).")
    case promoted(from: String, to: String, byFallback: Bool)
    /// "Curriculum: Stepped back from "A" to "B" after a regression."
    case steppedBack(from: String, to: String)
    /// "Supervisor: <causes> → Rolled back to <checkpoint> (run update N) …"
    case rolledBack
    /// The progress line, "update N  samples …  stage X  health Y", written for update 1 and every tenth.
    case progress(update: Int, stage: String)

    /// The entry a line of the log holds, with or without its timestamp; nil for lines about other things.
    init?(line: String) {
        var message = Substring(line)
        if let space = message.firstIndex(of: " "), Self.isTimestamp(message[..<space]) {
            message = message[message.index(after: space)...]
        }
        if message.hasPrefix("update ") {
            guard let stage = message.range(of: "  stage ", options: .backwards),
                  let health = message.range(of: "  health ", options: .backwards), stage.upperBound <= health.lowerBound,
                  let update = Int(message.dropFirst("update ".count).prefix(while: \.isNumber)) else { return nil }
            self = .progress(update: update, stage: String(message[stage.upperBound..<health.lowerBound]))
        } else if message.hasPrefix("Evaluation at update ") {
            guard let m = message.wholeMatch(of: #/Evaluation at update (\d+) \((whole suite|stage (.+))\): \d+% of \d+ scenarios passed\./#),
                  let update = Int(m.1) else { return nil }
            self = .evaluation(update: update, stage: m.3.map(String.init))
        } else if message.hasPrefix("Curriculum: Promoted from ") {
            guard let m = message.wholeMatch(of: #/Curriculum: Promoted from "(.+?)" to "(.+?)"(.*)/#) else { return nil }
            self = .promoted(from: String(m.1), to: String(m.2), byFallback: m.3.contains("training statistics"))
        } else if message.hasPrefix("Curriculum: Stepped back from ") {
            guard let m = message.wholeMatch(of: #/Curriculum: Stepped back from "(.+?)" to "(.+?)" after a regression\./#) else { return nil }
            self = .steppedBack(from: String(m.1), to: String(m.2))
        } else if message.hasPrefix("Supervisor: "), message.contains("→ Rolled back to ") {
            self = .rolledBack
        } else if message.hasPrefix("Resumed at update ") {
            guard let m = message.prefixMatch(of: #/Resumed at update (\d+) \(\d+ samples\) in stage "([^"]+)"/#),
                  let update = Int(m.1) else { return nil }
            self = .resumed(update: update, stage: String(m.2))
        } else if message.hasPrefix("Started: ") {
            guard let m = message.prefixMatch(of: #/Started: .*?stage "([^"]+)"/#) else { return nil }
            self = .started(stage: String(m.1))
        } else {
            return nil
        }
    }

    /// "2026-12-15T01:44:47", with or without fractional seconds and offset, as `RunLog` writes it.
    private static func isTimestamp(_ text: Substring) -> Bool {
        let bytes = Array(text.utf8.prefix(11))
        guard bytes.count == 11 else { return false }
        let digit = { (b: UInt8) in (0x30...0x39).contains(b) }
        return bytes[0..<4].allSatisfy(digit) && bytes[4] == 0x2D && digit(bytes[5]) && digit(bytes[6]) && bytes[7] == 0x2D
            && digit(bytes[8]) && digit(bytes[9]) && bytes[10] == 0x54
    }
}

/// The curriculum stage of every update, and where and why it changed, from the log and the rollback records.
struct StageTimeline: Sendable, Equatable {
    /// From `firstUpdate` on, the run trains in `stage` (until the next change).
    struct Change: Sendable, Equatable {
        var firstUpdate: Int
        var stage: String
        /// False when the log gives only a bound for where the change happened.
        var exact: Bool
    }

    /// A stage change, at the end of `update`.
    struct Event: Sendable, Equatable {
        enum Kind: Sendable, Equatable {
            case promoted
            case steppedBack
            /// A rollback restored a checkpoint saved in another stage.
            case rolledBack
        }

        var update: Int
        var kind: Kind
        var from: String?
        var to: String
        /// True when the change followed the evaluation at `update`; false for a promotion on training statistics
        /// without an evaluator, which the log places only after the last update it named (`update` is a lower bound).
        var exact: Bool
        /// Promoted on training statistics, which is weaker than an evaluation.
        var byFallback = false
    }

    /// In log order; a later change at the same update wins.
    private(set) var changes: [Change] = []
    private(set) var events: [Event] = []
    /// The stage each evaluation (by update) was run for; "whole suite" evaluations belong to the final stage.
    private(set) var evaluationStages: [Int: String] = [:]
    /// Where the log disagreed with itself, in plain words.
    private(set) var warnings: [String] = []
    /// The stage the log last showed.
    private(set) var currentStage: String?
    /// The last update the log named.
    private(set) var lastUpdate = 0
    private var ordered: [Change] = []

    init() {}

    /// The timeline of `entries`, in log order. `rollbackUpdates` are the updates of the run's rollbacks in order
    /// (`rollbackUpdates(in:)`), one per "Rolled back" line.
    init(entries: [CurriculumLogEntry], finalStage: String?, rollbackUpdates: [Int]) {
        enum Last { case none, start, resume, evaluation, curriculum, progress }
        var last = Last.none
        /// A rollback's update, and whether its record gave it (otherwise it is a guess), until a line names the stage.
        var pending: Int?
        var pendingExact = true
        var rollbacks = rollbackUpdates.makeIterator()

        func settle(_ stage: String) {
            guard let update = pending else { return }
            if stage != currentStage {
                changes.append(Change(firstUpdate: update + 1, stage: stage, exact: pendingExact))
                events.append(Event(update: update, kind: .rolledBack, from: currentStage, to: stage, exact: pendingExact))
            }
            currentStage = stage
            pending = nil
        }

        for entry in entries {
            switch entry {
            case let .started(stage):
                self = StageTimeline()
                currentStage = stage
                changes.append(Change(firstUpdate: 1, stage: stage, exact: true))
                last = .start
                pending = nil
            case let .resumed(update, stage):
                // Updates after `update` are run again: what the log said about them no longer holds.
                changes.removeAll { $0.firstUpdate > update }
                events.removeAll { $0.update > update }
                evaluationStages = evaluationStages.filter { $0.key <= update }
                changes.append(Change(firstUpdate: update + 1, stage: stage, exact: true))
                currentStage = stage
                lastUpdate = update
                last = .resume
                pending = nil
            case let .evaluation(update, named):
                guard let stage = named ?? finalStage ?? currentStage else { break }
                settle(stage)
                if let current = currentStage, stage != current {
                    warnings.append(String(localized: "The evaluation at update \(update) names stage \(stage), but the log last showed \(current); the change is placed at that update."))
                    changes.append(Change(firstUpdate: update, stage: stage, exact: false))
                }
                evaluationStages[update] = stage
                currentStage = stage
                lastUpdate = update
                last = .evaluation
            case let .promoted(from, to, _), let .steppedBack(from, to):
                settle(from)
                let exact = last == .evaluation
                let update = exact ? lastUpdate : lastUpdate + 1
                if let current = currentStage, from != current {
                    warnings.append(String(localized: "A curriculum change from \(from) at update \(update) follows \(current) in the log."))
                }
                changes.append(Change(firstUpdate: update + 1, stage: to, exact: exact))
                if case let .promoted(_, _, byFallback) = entry {
                    events.append(Event(update: update, kind: .promoted, from: from, to: to, exact: exact, byFallback: byFallback))
                } else {
                    events.append(Event(update: update, kind: .steppedBack, from: from, to: to, exact: exact))
                }
                currentStage = to
                last = .curriculum
            case .rolledBack:
                if let update = rollbacks.next() {
                    pending = update
                    pendingExact = true
                } else {
                    warnings.append(String(localized: "A rollback after update \(lastUpdate) has no matching intervention record."))
                    pending = lastUpdate + 1
                    pendingExact = false
                }
            case let .progress(update, stage):
                settle(stage)
                if let current = currentStage, stage != current {
                    warnings.append(String(localized: "Stage \(stage) at update \(update) follows \(current) without a logged change; placed after update \(lastUpdate)."))
                    changes.append(Change(firstUpdate: lastUpdate + 1, stage: stage, exact: false))
                }
                currentStage = stage
                lastUpdate = update
                last = .progress
            }
        }
        // Stable: changes at the same update keep log order, so the later one wins in `stage(atUpdate:)`.
        ordered = changes.enumerated().sorted { ($0.element.firstUpdate, $0.offset) < ($1.element.firstUpdate, $1.offset) }.map(\.element)
    }

    /// The stage the run trained in during `update`, and whether the log places the change before it exactly.
    func stage(atUpdate update: Int) -> (stage: String, exact: Bool)? {
        var low = 0, high = ordered.count
        while low < high {
            let mid = (low + high) / 2
            if ordered[mid].firstUpdate <= update { low = mid + 1 } else { high = mid }
        }
        guard low > 0 else { return nil }
        return (ordered[low - 1].stage, ordered[low - 1].exact)
    }

    /// The updates of the run's rollbacks, in order. A rollback writes one `rollback` record per cause, all at the same
    /// update and time; they count once.
    static func rollbackUpdates(in interventions: [InterventionRecord]) -> [Int] {
        var updates: [Int] = []
        var previous: InterventionRecord?
        for record in interventions where record.action == "rollback" {
            defer { previous = record }
            if let previous, previous.updateIndex == record.updateIndex, abs(previous.timeSeconds - record.timeSeconds) < 1 { continue }
            updates.append(record.updateIndex)
        }
        return updates
    }
}

/// Something to mark on the training charts at the end of an update.
struct TrainingMarker: Identifiable, Sendable, Equatable {
    enum Kind: Sendable, Equatable {
        case promoted(from: String, to: String, byFallback: Bool)
        case steppedBack(from: String, to: String)
        /// A rollback restored a checkpoint from another stage.
        case rolledBack(from: String?, to: String)
        /// A supervisor or curriculum record from `interventions.jsonl`.
        case intervention(signal: String, action: String)
    }

    var id: String
    var kind: Kind
    /// The update at whose end it happened.
    var update: Int
    /// Where to draw it on the charts' x axis: total environment steps at the end of `update`. Nil when the metrics do
    /// not cover that update.
    var step: Double?
    /// False when the log gives only a lower bound for `update`.
    var exact: Bool
    /// Plain words, e.g. "Promoted from Assisted standing to Assisted walking" or "Actions pinned at their limits".
    var title: String
    /// The intervention's detail.
    var detail: String?

    var isStageChange: Bool {
        if case .intervention = kind { return false }
        return true
    }

    /// `action-saturation`: the one saturation signal the trainer logs (actions pinned at their limits). The share of
    /// saturated actions per update is not in the metrics.
    var isActionSaturation: Bool {
        if case let .intervention(signal, _) = kind { return signal == "action-saturation" }
        return false
    }
}

/// Standing survival in the latest unassisted evaluation fell below half of its best in that stage.
struct RetentionWarning: Sendable, Equatable {
    enum Measure: Sendable, Equatable {
        /// The stand scenario's `meanSurvivalSeconds`.
        case seconds
        /// The stand scenario's `survivalFraction`, when the report has no seconds.
        case fraction
    }

    /// The warning applies below this share of the stage's best.
    static let threshold = 0.5
    static let standScenario = "stand"
    static let hintText = String(localized: "Turn on Recover previous stage in Setup")

    /// The stage of the latest evaluation.
    var stage: String
    /// The latest evaluation: its update and file.
    var update: Int
    var fileName: String
    var latest: Double
    var best: Double
    /// The update of the stage's best evaluation.
    var bestUpdate: Int
    var measure: Measure
    /// E.g. "Standing survival fell to 3.1 s, under half of this stage's best (8.4 s)."
    var text: String
    /// "Turn on Recover previous stage in Setup", when the run's curriculum has demotion rules that do not restore the
    /// stage's best policy; nil when they all do, or there are none, or the configuration is unknown.
    var hint: String?

    /// The warning for `evaluations` (in recording order, as `RunSnapshot.evaluations`), or nil. Only the training
    /// loop's evaluations count (named by update, `update-NNNNNN.json`, nominal suite): they are unassisted and the log
    /// names their stage. Manual evaluations and robustness suites do not.
    static func evaluate(_ evaluations: [EvaluationEntry], timeline: StageTimeline,
                         configuration: RetentionConfiguration?) -> RetentionWarning? {
        func stage(_ entry: EvaluationEntry) -> String? {
            guard let update = entry.updateIndex else { return nil }
            return timeline.evaluationStages[update] ?? timeline.stage(atUpdate: update)?.stage
        }
        func survival(_ entry: EvaluationEntry, _ measure: Measure) -> Double? {
            guard let stand = entry.report.scenarios.first(where: { $0.name == standScenario }) else { return nil }
            let value = stand.metrics[measure == .seconds ? EvaluationMetric.meanSurvivalSeconds.rawValue
                                                          : EvaluationMetric.survivalFraction.rawValue]
            return value.flatMap { $0.isFinite ? $0 : nil }
        }
        let training = evaluations.filter { $0.updateIndex != nil && !$0.isRobustness }
        guard let latest = training.last, let latestUpdate = latest.updateIndex, let latestStage = stage(latest) else { return nil }
        let measure: Measure = survival(latest, .seconds) != nil ? .seconds : .fraction
        guard let value = survival(latest, measure) else { return nil }
        var best: (value: Double, update: Int)?
        for entry in training where stage(entry) == latestStage {
            guard let v = survival(entry, measure), let u = entry.updateIndex else { continue }
            if v > (best?.value ?? -.infinity) { best = (v, u) }
        }
        guard let best, best.value > 0, value < threshold * best.value else { return nil }
        let text = switch measure {
        case .seconds:
            String(localized: "Standing survival fell to \(seconds(value)) s, under half of this stage's best (\(seconds(best.value)) s).")
        case .fraction:
            String(localized: "Standing survival fell to \(percent(value)), under half of this stage's best (\(percent(best.value))).")
        }
        let hint = configuration.flatMap { $0.hasDemotion && !$0.restoresStageBest ? hintText : nil }
        return RetentionWarning(stage: latestStage, update: latestUpdate, fileName: latest.fileName, latest: value, best: best.value,
                                bestUpdate: best.update, measure: measure, text: text, hint: hint)
    }

    static func seconds(_ value: Double) -> String { value.formatted(.number.precision(.fractionLength(1))) }
    static func percent(_ value: Double) -> String { value.formatted(.percent.precision(.fractionLength(0))) }
}

/// The retention signals of a run as it now stands. The charts themselves (learning rate, episode length, mean
/// log-std) are in `TrainingChartData`.
struct RetentionSignals: Sendable, Equatable {
    /// `ppo.network.actionCount`, which the mean log-std needs.
    var actionCount: Int?
    /// Whether the curriculum restores a stage's best policy after a step back; nil when `run.json` cannot be read.
    var restoresStageBest: Bool?
    var timeline = StageTimeline()
    /// Stage changes and interventions, in update order.
    var markers: [TrainingMarker] = []
    var warning: RetentionWarning?

    /// The stage changes among `markers`.
    var stageMarkers: [TrainingMarker] { markers.filter(\.isStageChange) }

    init() {}

    init(configuration: RetentionConfiguration?, timeline: StageTimeline, interventions: [InterventionRecord],
         evaluations: [EvaluationEntry], step: (Int) -> Double?) {
        actionCount = configuration?.actionCount
        restoresStageBest = configuration?.restoresStageBest
        self.timeline = timeline
        var markers: [TrainingMarker] = []
        for (i, event) in timeline.events.enumerated() {
            let kind: TrainingMarker.Kind
            let title: String
            let from = event.from.map(Formatting.plainWords) ?? "?"
            let to = Formatting.plainWords(event.to)
            switch event.kind {
            case .promoted:
                kind = .promoted(from: event.from ?? "", to: event.to, byFallback: event.byFallback)
                title = String(localized: "Promoted from \(from) to \(to)")
            case .steppedBack:
                kind = .steppedBack(from: event.from ?? "", to: event.to)
                title = String(localized: "Stepped back from \(from) to \(to)")
            case .rolledBack:
                kind = .rolledBack(from: event.from, to: event.to)
                title = String(localized: "Rolled back to \(to)")
            }
            markers.append(TrainingMarker(id: "stage-\(i)", kind: kind, update: event.update, step: step(event.update),
                                          exact: event.exact, title: title))
        }
        for (i, record) in interventions.enumerated() {
            markers.append(TrainingMarker(id: "intervention-\(i)", kind: .intervention(signal: record.signal, action: record.action),
                                          update: record.updateIndex, step: step(record.updateIndex), exact: true,
                                          title: Formatting.plainWords(record.signal), detail: record.detail))
        }
        self.markers = markers.enumerated().sorted { ($0.element.update, $0.offset) < ($1.element.update, $1.offset) }.map(\.element)
        warning = RetentionWarning.evaluate(evaluations, timeline: timeline, configuration: configuration)
    }
}
