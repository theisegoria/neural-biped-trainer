import Foundation

/// The judged figures of one checkpoint, as `Scripts/compare-trials.py` `checkpoint_row` computes them from a summary.
struct TrialCheckpointFigures: Decodable, Sendable, Equatable {
    var update: Int?
    var passed: Int?
    var flatPass: Bool?
    /// Stand survival, seconds.
    var survival: Double?
    var slowForward: Double?
    var fastForward: Double?
    var slowStrides: Double?
    var fastStrides: Double?
    /// Slow plus fast strides; nil when either is missing.
    var strides: Double?
    var headingLeft: Double?
    var headingRight: Double?

    /// The same figures compare-trials.py derives from a summary's checkpoint.
    init(_ result: TrialCheckpointResult) {
        func item(_ values: [Double?]?, _ index: Int) -> Double? {
            guard let values, values.count > index else { return nil }
            return values[index]
        }
        update = result.update
        passed = result.passed
        flatPass = result.flatPass
        survival = result.survival
        slowForward = item(result.forward, 0)
        fastForward = item(result.forward, 1)
        slowStrides = item(result.strides, 0)
        fastStrides = item(result.strides, 1)
        strides = slowStrides.flatMap { slow in fastStrides.map { slow + $0 } }
        headingLeft = item(result.heading, 0)
        headingRight = item(result.heading, 1)
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: LenientKey.self)
        update = c.lenient("update")
        passed = c.lenient("passed")
        flatPass = c.lenient("flatPass")
        survival = c.lenient("survival")
        slowForward = c.lenient("slowForward")
        fastForward = c.lenient("fastForward")
        slowStrides = c.lenient("slowStrides")
        fastStrides = c.lenient("fastStrides")
        strides = c.lenient("strides")
        headingLeft = c.lenient("headingLeft")
        headingRight = c.lenient("headingRight")
    }
}

/// Run-level figures of one seed (compare-trials.py `load_pair` → `run`).
struct TrialRunFigures: Decodable, Sendable, Equatable {
    var trainExitStatus: Int?
    var updates: Int?
    var samples: Int?
    var samplesPerSecond: Double?
    var seconds: Double?
    var reviewError: String?
    var unappliedSettings: [String]?
    /// Where updates and samples came from: "summary", or "summary and status.json" for older summaries.
    var source: String?

    init(_ summary: TrialSummary) {
        trainExitStatus = summary.trainExitStatus
        updates = summary.updates
        samples = summary.samples
        samplesPerSecond = summary.samplesPerSecond
        seconds = summary.seconds
        reviewError = summary.reviewError
        unappliedSettings = summary.unappliedSettings
        source = "summary"
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: LenientKey.self)
        trainExitStatus = c.lenient("trainExitStatus")
        updates = c.lenient("updates")
        samples = c.lenient("samples")
        samplesPerSecond = c.lenient("samplesPerSecond")
        seconds = c.lenient("seconds")
        reviewError = c.lenient("reviewError")
        unappliedSettings = c.lenient("unappliedSettings")
        source = c.lenient("source")
    }
}

/// compare-trials.py's decision rule outcome.
struct TrialDecision: Decodable, Sendable, Equatable {
    enum Verdict: Sendable, Equatable {
        /// Better on both seeds on the first rule metric that differs.
        case beatsControl
        case noResult
        /// A verdict this build does not know, as written.
        case other(String)

        init(_ text: String) {
            switch text {
            case "beats control": self = .beatsControl
            case "no result": self = .noResult
            default: self = .other(text)
            }
        }

        var title: String {
            switch self {
            case .beatsControl: String(localized: "Beats control")
            case .noResult: String(localized: "No result")
            case let .other(text): text
            }
        }
    }

    var verdict: Verdict?
    var confirmed: Bool?
    /// The rule metric that decided it ("flat pass", "scenarios passed"...), if one did.
    var metric: String?
    var reason: String?
    /// One-seed wins and the like, in plain words.
    var observations: [String] = []

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: LenientKey.self)
        verdict = c.lenient("verdict", as: String.self).map(Verdict.init)
        confirmed = try c.decodeIfPresent(Bool.self, forKey: LenientKey("confirmed"))
        metric = c.lenient("metric")
        reason = c.lenient("reason")
        observations = c.lenient("observations") ?? []
    }
}

/// `comparison.json`, written by compare-trials.py into the arm's pair folder.
struct TrialComparison: Decodable, Sendable, Equatable {
    /// One pair's entry for one seed; nil in `Seed` when that pair has no summary for the seed.
    struct Entry: Decodable, Sendable, Equatable {
        var arm: String?
        var summarySHA256: String?
        var run: TrialRunFigures?
        var best: TrialCheckpointFigures?
        /// The latest checkpoint, which the rule judges.
        var final: TrialCheckpointFigures?

        init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: LenientKey.self)
            arm = c.lenient("arm")
            summarySHA256 = c.contains(LenientKey("summarySHA256")) ? c.lenient("summarySHA256") ?? "" : nil
            run = c.lenient("run")
            best = c.lenient("best")
            final = c.lenient("final")
        }

        func figures(_ checkpoint: TrialCheckpoint) -> TrialCheckpointFigures? {
            switch checkpoint {
            case .best: best
            case .final: final
            }
        }
    }

    struct Seed: Decodable, Sendable, Equatable {
        var control: Entry?
        var arm: Entry?

        init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: LenientKey.self)
            control = c.lenient("control")
            arm = c.lenient("arm")
        }
    }

    /// The control pair folder, as an absolute path.
    var control: String?
    /// The arm pair folder, as an absolute path.
    var arm: String?
    var armName: String?
    /// By seed index.
    var seeds: [UInt64: Seed] = [:]
    var decision: TrialDecision?
    /// The rule metrics in order, as labels.
    var rule: [String] = []
    /// Which checkpoint the rule reads ("final (latest)").
    var ruleCheckpoint: String?

    var controlURL: URL? { control.map { URL(fileURLWithPath: $0, isDirectory: true) } }
    var armURL: URL? { arm.map { URL(fileURLWithPath: $0, isDirectory: true) } }

    /// Compare the report only with summaries already read by the library.
    /// A path in a downloaded report must not initiate a read elsewhere.
    func matches(_ pair: ExperimentPair, side: TrialTable.Side) -> Bool {
        let folder = side == .arm ? armURL : controlURL
        guard folder?.standardizedFileURL.path == pair.url.standardizedFileURL.path,
              ExperimentPair.expectedSeeds.allSatisfy({ seeds[$0] != nil }) else { return false }
        for (index, saved) in seeds {
            let entry = side == .arm ? saved.arm : saved.control
            let current = pair.seed(index)
            guard let entry, let summary = current?.summary else {
                if entry != nil || current?.summary != nil { return false }
                continue
            }
            guard summary.seed == nil || summary.seed == index, summary.arm == entry.arm else { return false }
            if let digest = entry.summarySHA256 {
                guard digest == current?.summarySHA256 else { return false }
            } else {
                // Legacy comparisons recorded the figures but no file digest.
                guard entry.best == summary.best.map(TrialCheckpointFigures.init),
                      entry.final == summary.latest.map(TrialCheckpointFigures.init),
                      entry.run?.trainExitStatus == summary.trainExitStatus,
                      entry.run?.reviewError == summary.reviewError,
                      entry.run?.unappliedSettings == summary.unappliedSettings,
                      entry.run?.seconds == summary.seconds, entry.run?.samplesPerSecond == summary.samplesPerSecond,
                      summary.updates == nil || entry.run?.updates == summary.updates,
                      summary.samples == nil || entry.run?.samples == summary.samples else { return false }
            }
        }
        return true
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: LenientKey.self)
        control = c.lenient("control")
        arm = c.lenient("arm")
        armName = c.lenient("armName")
        let key = LenientKey("seeds")
        let bySeed = try c.decode([String: Seed].self, forKey: key)
        for (text, seed) in bySeed {
            guard let index = ExperimentPair.seedIndex(text) else {
                throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: "Invalid comparison seed: \(text)")
            }
            seeds[index] = seed
        }
        decision = c.lenient("decision")
        if decision?.verdict == .beatsControl {
            guard ExperimentPair.expectedSeeds.allSatisfy({ seeds[$0] != nil }),
                  decision?.confirmed != true || seeds.count == 3,
                  seeds.values.allSatisfy({ $0.control != nil && $0.arm != nil }) else {
                throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: "Incomplete winning comparison")
            }
        }
        rule = c.lenient("rule") ?? []
        ruleCheckpoint = c.lenient("ruleCheckpoint")
    }
}

/// What a view needs to show an arm against its control with compare-trials.py's columns: one row per seed, checkpoint
/// and pair (control first), the run figures per seed and pair, and the verdict.
struct TrialTable: Sendable, Equatable {
    enum Side: String, CaseIterable, Sendable {
        case control, arm

        var title: String {
            switch self {
            case .control: String(localized: "Control")
            case .arm: String(localized: "Arm")
            }
        }
    }

    /// Why a row has no figures.
    enum Absence: Sendable, Equatable {
        /// That pair has no summary for the seed.
        case missing
        /// The seed was summarised without a review of this checkpoint.
        case notReviewed

        var title: String {
            switch self {
            case .missing: String(localized: "missing")
            case .notReviewed: String(localized: "not reviewed")
            }
        }
    }

    struct CheckpointRow: Identifiable, Sendable, Equatable {
        var id: String { "\(seed)-\(checkpoint.rawValue)-\(side.rawValue)" }
        var side: Side
        var seed: UInt64
        var checkpoint: TrialCheckpoint
        var figures: TrialCheckpointFigures?
        /// Set when `figures` is nil.
        var absence: Absence?

        /// One string per `TrialTable.checkpointColumns` entry, formatted as compare-trials.py's Markdown table.
        var cells: [String] {
            let leading = [side.title, String(seed), checkpoint.title]
            guard let f = figures else {
                return leading + [(absence ?? .missing).title] + Array(repeating: "", count: TrialTable.checkpointColumns.count - 4)
            }
            return leading + [
                TrialTable.format(f.update), TrialTable.format(f.passed), TrialTable.format(f.flatPass),
                TrialTable.format(f.survival, digits: 2), TrialTable.format(f.slowForward), TrialTable.format(f.fastForward),
                "\(TrialTable.format(f.slowStrides, digits: 1)) / \(TrialTable.format(f.fastStrides, digits: 1))",
                "\(TrialTable.format(f.headingLeft)) / \(TrialTable.format(f.headingRight))",
            ]
        }
    }

    struct RunRow: Identifiable, Sendable, Equatable {
        var id: String { "\(seed)-\(side.rawValue)" }
        var side: Side
        var seed: UInt64
        /// nil when that pair has no summary for the seed.
        var run: TrialRunFigures?

        /// One string per `TrialTable.runColumns` entry.
        var cells: [String] {
            let leading = [side.title, String(seed)]
            guard let run else { return leading + [Absence.missing.title, "", "", "", ""] }
            return leading + [TrialTable.format(run.trainExitStatus), TrialTable.format(run.updates), TrialTable.format(run.samples),
                              TrialTable.format(run.samplesPerSecond, digits: 0), run.reviewError ?? ""]
        }
    }

    static var checkpointColumns: [String] {
        [String(localized: "Pair"), String(localized: "Seed"), String(localized: "Checkpoint"), String(localized: "Update"),
         String(localized: "Scenarios passed"), String(localized: "Flat pass"), String(localized: "Stand survival (s)"),
         String(localized: "Slow forward (m)"), String(localized: "Fast forward (m)"), String(localized: "Strides slow / fast"),
         String(localized: "Heading left / right (rad)")]
    }

    static var runColumns: [String] {
        [String(localized: "Pair"), String(localized: "Seed"), String(localized: "Train exit status"), String(localized: "Updates"),
         String(localized: "Samples"), String(localized: "Samples/s"), String(localized: "Review error")]
    }

    /// Ordered by seed, then checkpoint (best, final), then pair (control, arm), as compare-trials.py prints them.
    var checkpointRows: [CheckpointRow] = []
    /// Ordered by seed, then pair.
    var runRows: [RunRow] = []
    var decision: TrialDecision?
    var armName: String?
    /// The rule metrics in order, when the table comes from a comparison.
    var rule: [String] = []

    /// The rows of one checkpoint (the rule judges `.final`).
    func rows(_ checkpoint: TrialCheckpoint) -> [CheckpointRow] { checkpointRows.filter { $0.checkpoint == checkpoint } }

    /// The table compare-trials.py wrote.
    init(comparison: TrialComparison) {
        let seeds = Set(ExperimentPair.expectedSeeds + comparison.seeds.keys).sorted()
        func entry(_ seed: UInt64, _ side: Side) -> TrialComparison.Entry? {
            side == .control ? comparison.seeds[seed]?.control : comparison.seeds[seed]?.arm
        }
        for seed in seeds {
            for checkpoint in TrialCheckpoint.allCases {
                for side in Side.allCases {
                    let found = entry(seed, side)
                    let figures = found?.figures(checkpoint)
                    checkpointRows.append(CheckpointRow(side: side, seed: seed, checkpoint: checkpoint, figures: figures,
                                                        absence: figures != nil ? nil : (found == nil ? .missing : .notReviewed)))
                }
            }
            for side in Side.allCases { runRows.append(RunRow(side: side, seed: seed, run: entry(seed, side)?.run)) }
        }
        decision = comparison.decision
        armName = comparison.armName
        rule = comparison.rule
    }

    /// The same table read from two pairs' summaries. The verdict is compare-trials.py's: it is taken from the arm's
    /// `comparison.json` when that comparison was made against `control` (or `control` is nil), and is nil otherwise.
    init(control: ExperimentPair?, arm: ExperimentPair) {
        let seeds = Set(arm.tableSeeds + (control?.tableSeeds ?? [])).sorted()
        func summary(_ seed: UInt64, _ side: Side) -> TrialSummary? {
            (side == .control ? control : arm)?.seed(seed)?.summary
        }
        for seed in seeds {
            for checkpoint in TrialCheckpoint.allCases {
                for side in Side.allCases {
                    let found = summary(seed, side)
                    let figures = found?.result(checkpoint).map(TrialCheckpointFigures.init)
                    checkpointRows.append(CheckpointRow(side: side, seed: seed, checkpoint: checkpoint, figures: figures,
                                                        absence: figures != nil ? nil : (found == nil ? .missing : .notReviewed)))
                }
            }
            for side in Side.allCases { runRows.append(RunRow(side: side, seed: seed, run: summary(seed, side).map(TrialRunFigures.init))) }
        }
        armName = arm.arm
        if let comparison = arm.currentComparison,
           control.map({ comparison.matches($0, side: .control) }) ?? true {
            decision = comparison.decision
            rule = comparison.rule
        }
    }

    // MARK: Formatting (compare-trials.py `format_value`)

    static func format(_ value: Int?) -> String {
        value.map { $0.formatted() } ?? "—"
    }

    static func format(_ value: Bool?) -> String {
        value.map { $0 ? String(localized: "yes") : String(localized: "no") } ?? "—"
    }

    static func format(_ value: Double?, digits: Int = 3) -> String {
        guard let value else { return "—" }
        if value.isNaN { return "nan" }
        return value.formatted(.number.precision(.fractionLength(digits)))
    }
}
