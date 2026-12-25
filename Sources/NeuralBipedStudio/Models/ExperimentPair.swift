import CryptoKit
import Foundation
import NeuralBipedKit

// The output folder of `Scripts/walk-trials.py`: one arm trained on matched seeds, written as
//
//     seed-N.json      the run configuration of seed N
//     seed-N/          the run folder (once training started)
//     seed-N.log       the helper's output
//     review-N/        review-checkpoints.py's results (best/, latest/, results.json)
//     review-N.log
//     summary-N.json   the seed's outcome, written when it finished (reviewed, or with "reviewError")
//     comparison.json  written by Scripts/compare-trials.py into the arm folder (and comparison.md)
//
// Every field below is optional and every decoder skips what it cannot read: a pair with a seed missing, a seed not yet
// reviewed or a summary written by an older script still decodes.

/// One checkpoint's review in a summary (`summary-N.json` → `best` or `latest`), as walk-trials.py `summarise` writes it.
struct TrialCheckpointResult: Decodable, Sendable, Equatable {
    var update: Int?
    /// SHA-256 of the checkpoint file that was reviewed.
    var checkpoint: String?
    /// Locomotion scenarios passed.
    var passed: Int?
    /// Stand, both walks and both turns passed, and both walks took complete strides.
    var flatPass: Bool?
    /// The stand scenario's mean survival, seconds.
    var survival: Double?
    /// Mean forward displacement on the slow and the fast walk, metres.
    var forward: [Double?]?
    /// Complete strides on the slow and the fast walk.
    var strides: [Double?]?
    /// Mean heading change on the left and the right turn, radians.
    var heading: [Double?]?

    init(update: Int? = nil, checkpoint: String? = nil, passed: Int? = nil, flatPass: Bool? = nil, survival: Double? = nil,
         forward: [Double?]? = nil, strides: [Double?]? = nil, heading: [Double?]? = nil) {
        self.update = update
        self.checkpoint = checkpoint
        self.passed = passed
        self.flatPass = flatPass
        self.survival = survival
        self.forward = forward
        self.strides = strides
        self.heading = heading
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: LenientKey.self)
        update = c.lenient("update")
        checkpoint = c.lenient("checkpoint")
        passed = c.lenient("passed")
        flatPass = c.lenient("flatPass")
        survival = c.lenient("survival")
        forward = c.lenientNumbers("forward")
        strides = c.lenientNumbers("strides")
        heading = c.lenientNumbers("heading")
    }
}

/// What a seed was run with and when (`summary-N.json` → `provenance`).
struct TrialProvenance: Decodable, Sendable, Equatable {
    var helper: String?
    var helperSHA256: String?
    var gitHead: String?
    /// Whether the checkout had uncommitted changes; nil when git could not tell.
    var gitDirty: Bool?
    var baseline: String?
    var baselineSHA256: String?
    /// The seed's `seed-N.json`.
    var configuration: String?
    /// The reference motion (imitation and rsi arms only).
    var reference: String?
    var referenceSHA256: String?
    /// ISO 8601 with the local offset, e.g. "2026-12-21T10:09:30+11:00".
    var startedAt: String?
    var endedAt: String?
    var freeBytesBefore: Int64?
    var freeBytesAfter: Int64?

    var started: Date? { startedAt.flatMap(Self.date) }
    var ended: Date? { endedAt.flatMap(Self.date) }

    private static func date(_ text: String) -> Date? { ISO8601DateFormatter().date(from: text) }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: LenientKey.self)
        helper = c.lenient("helper")
        helperSHA256 = c.lenient("helperSHA256")
        gitHead = c.lenient("gitHead")
        gitDirty = c.lenient("gitDirty")
        baseline = c.lenient("baseline")
        baselineSHA256 = c.lenient("baselineSHA256")
        configuration = c.lenient("configuration")
        reference = c.lenient("reference")
        referenceSHA256 = c.lenient("referenceSHA256")
        startedAt = c.lenient("startedAt")
        endedAt = c.lenient("endedAt")
        freeBytesBefore = c.lenient("freeBytesBefore")
        freeBytesAfter = c.lenient("freeBytesAfter")
    }
}

/// One seed's outcome: `summary-N.json`.
struct TrialSummary: Decodable, Sendable, Equatable {
    var seed: UInt64?
    var arm: String?
    /// `neural-biped train`'s exit status: 0 passed, finished or stopped; 1 failed; 2 stopped by the supervisor.
    var trainExitStatus: Int?
    var seconds: Double?
    var samples: Int?
    var samplesPerSecond: Double?
    var updates: Int?
    /// The run's final `status.json` state ("finished", "failed"...).
    var runState: String?
    /// The curriculum stage the run ended in.
    var finalStage: String?
    /// Why the checkpoints were not reviewed (the review failed or could not be read).
    var reviewError: String?
    /// Key paths of the arm's settings that the helper did not keep in the run's saved run.json.
    var unappliedSettings: [String]?
    var best: TrialCheckpointResult?
    /// The final (latest) checkpoint: the one compare-trials.py judges.
    var latest: TrialCheckpointResult?
    var provenance: TrialProvenance?

    init(seed: UInt64? = nil, arm: String? = nil, trainExitStatus: Int? = nil, best: TrialCheckpointResult? = nil,
         latest: TrialCheckpointResult? = nil, reviewError: String? = nil) {
        self.seed = seed
        self.arm = arm
        self.trainExitStatus = trainExitStatus
        self.best = best
        self.latest = latest
        self.reviewError = reviewError
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: LenientKey.self)
        seed = try c.decodeIfPresent(UInt64.self, forKey: LenientKey("seed"))
        arm = c.lenient("arm")
        trainExitStatus = c.lenient("trainExitStatus")
        seconds = c.lenient("seconds")
        samples = c.lenient("samples")
        samplesPerSecond = c.lenient("samplesPerSecond")
        updates = c.lenient("updates")
        runState = c.lenient("runState")
        finalStage = c.lenient("finalStage")
        reviewError = c.lenient("reviewError")
        unappliedSettings = c.lenient("unappliedSettings")
        best = c.lenient("best")
        latest = c.lenient("latest")
        provenance = c.lenient("provenance")
    }

    /// The reviewed checkpoint of that name.
    func result(_ checkpoint: TrialCheckpoint) -> TrialCheckpointResult? {
        switch checkpoint {
        case .best: best
        case .final: latest
        }
    }
}

/// The two checkpoints a pair reviews. compare-trials.py calls the latest checkpoint "final" and judges it.
enum TrialCheckpoint: String, CaseIterable, Sendable {
    case best
    case final

    var title: String {
        switch self {
        case .best: String(localized: "Best")
        case .final: String(localized: "Final")
        }
    }
}

/// One seed of a pair folder, as far as it has got.
struct ExperimentSeed: Identifiable, Sendable, Equatable {
    enum State: Sendable, Equatable {
        /// Only its configuration exists.
        case prepared
        /// Training started (a run folder exists) but there is no summary: it is running or was interrupted.
        case started
        /// Summarised without checkpoint results: the review failed or could not run (see `summary.reviewError`).
        case unreviewed
        /// Summarised with at least one reviewed checkpoint.
        case reviewed
    }

    var id: UInt64 { index }
    var index: UInt64
    /// `seed-N.json`.
    var configuration: URL?
    /// `seed-N/`, the run folder.
    var run: URL?
    /// `review-N/`.
    var review: URL?
    /// `summary-N.json`, decoded.
    var summary: TrialSummary?
    /// The bytes decoded above, including the reviewed checkpoint identities.
    var summarySHA256: String?

    var state: State {
        if let summary { return summary.best != nil || summary.latest != nil ? .reviewed : .unreviewed }
        return run != nil || review != nil ? .started : .prepared
    }
}

/// A walk-trials pair folder: both seeds of one arm, their summaries and, in an arm folder, the comparison with its
/// control.
struct ExperimentPair: Identifiable, Hashable, Sendable {
    /// The seeds walk-trials.py trains (`SEEDS`); compare-trials.py reports both, missing or not.
    static let expectedSeeds: [UInt64] = [0, 1]

    /// The scripts write one decimal spelling per seed in both filenames and report keys.
    static func seedIndex(_ text: some StringProtocol) -> UInt64? {
        guard let index = UInt64(text), String(index) == text else { return nil }
        return index
    }

    var id: String { url.path }
    var url: URL
    /// The folder's name.
    var name: String
    /// The project folder it sits in; nil when it sits directly in the library.
    var project: String?
    /// The seeds found on disk, by index.
    var seeds: [ExperimentSeed]
    /// `comparison.json`, when compare-trials.py has written one here.
    var comparison: TrialComparison?
    enum ComparisonIssue: Sendable, Equatable {
        case changed, controlUnavailable
    }
    var comparisonIssue: ComparisonIssue?
    var currentComparison: TrialComparison? { comparisonIssue == nil ? comparison : nil }
    /// Files that exist but could not be read, in plain words.
    var problems: [String] = []
    /// When any of the pair's own files last changed.
    var modified: Date

    /// The arm, from the summaries (or the comparison when no seed has finished).
    var arm: String? { seeds.lazy.compactMap { $0.summary?.arm }.first ?? comparison?.armName }

    func seed(_ index: UInt64) -> ExperimentSeed? { seeds.first { $0.index == index } }

    /// Keep a reported confirmation seed visible even if its files disappear.
    var tableSeeds: [UInt64] {
        var indices = Set(Self.expectedSeeds + seeds.map(\.index))
        if let comparison { indices.formUnion(comparison.seeds.keys) }
        return indices.sorted()
    }

    /// Every expected seed has a summary.
    var isFinished: Bool { tableSeeds.allSatisfy { seed($0)?.summary != nil } }

    /// Show current summaries when the comparison no longer applies. An offline
    /// control leaves its saved rows available for inspection without a verdict.
    var table: TrialTable {
        guard let comparison, comparisonIssue != .changed else { return TrialTable(control: nil, arm: self) }
        var table = TrialTable(comparison: comparison)
        if comparisonIssue == .controlUnavailable { table.decision = nil }
        return table
    }

    func hash(into hasher: inout Hasher) { hasher.combine(url) }

    // MARK: Reading

    private static var seedFile: Regex<(Substring, Substring)> { #/seed-(\d+)\.json/# }
    private static var summaryFile: Regex<(Substring, Substring)> { #/summary-(\d+)\.json/# }
    private static var seedFolder: Regex<(Substring, Substring)> { #/seed-(\d+)/# }
    private static var reviewFolder: Regex<(Substring, Substring)> { #/review-(\d+)/# }
    static let comparisonFile = "comparison.json"

    /// Whether `url` is a pair folder: it holds a `seed-N.json` or a `summary-N.json` and is not itself a run folder.
    static func isPairFolder(_ url: URL) -> Bool {
        guard !LibraryScanner.isRunFolder(url),
              let names = try? FileManager.default.contentsOfDirectory(atPath: url.path) else { return false }
        return names.contains { $0.wholeMatch(of: seedFile) != nil || $0.wholeMatch(of: summaryFile) != nil }
    }

    /// The pair in `url`, or nil when it is not a pair folder.
    static func read(from url: URL, project: String? = nil) -> ExperimentPair? {
        let fm = FileManager.default
        guard !LibraryScanner.isRunFolder(url),
              let children = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey],
                                                         options: [.skipsHiddenFiles]) else { return nil }
        var seeds: [UInt64: ExperimentSeed] = [:]
        var problems: [String] = []
        var comparison: TrialComparison?
        var modified: Date?
        var isPair = false
        func update(_ index: UInt64, _ change: (inout ExperimentSeed) -> Void) {
            var seed = seeds[index] ?? ExperimentSeed(index: index)
            change(&seed)
            seeds[index] = seed
        }
        for child in children.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let name = child.lastPathComponent
            let values = try? child.resourceValues(forKeys: [.isDirectoryKey, .contentModificationDateKey])
            if values?.isDirectory == true {
                if let m = name.wholeMatch(of: seedFolder), let index = seedIndex(m.1) {
                    update(index) { $0.run = child }
                } else if let m = name.wholeMatch(of: reviewFolder), let index = seedIndex(m.1) {
                    update(index) { $0.review = child }
                }
                continue
            }
            if let m = name.wholeMatch(of: seedFile), let index = seedIndex(m.1) {
                isPair = true
                update(index) { $0.configuration = child }
            } else if let m = name.wholeMatch(of: summaryFile), let index = seedIndex(m.1) {
                isPair = true
                do {
                    let bytes = try Data(contentsOf: child)
                    let summary = try decode(TrialSummary.self, from: bytes)
                    update(index) {
                        $0.summary = summary
                        $0.summarySHA256 = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
                    }
                } catch {
                    update(index) { _ in }
                    problems.append(String(localized: "\(name) could not be read: \(error.localizedDescription)"))
                }
            } else if name == comparisonFile {
                do { comparison = try decode(TrialComparison.self, from: child) } catch {
                    problems.append(String(localized: "\(name) could not be read: \(error.localizedDescription)"))
                }
            } else {
                continue
            }
            if let date = values?.contentModificationDate { modified = max(modified ?? date, date) }
        }
        guard isPair else { return nil }
        let folderDate = (try? fm.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
        var pair = ExperimentPair(url: LibraryScanner.canonical(url), name: url.lastPathComponent, project: project,
                                  seeds: seeds.values.sorted { $0.index < $1.index }, comparison: comparison, problems: problems,
                                  modified: modified ?? folderDate ?? Date(timeIntervalSince1970: 0))
        if let comparison, !comparison.matches(pair, side: .arm) { pair.comparisonIssue = .changed }
        return pair
    }

    /// Decodes a file the scripts wrote. Python writes non-finite floats as the bare words NaN and Infinity, which
    /// JSON5 accepts; the helper's own "nan" and "inf" strings are read as numbers too.
    static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        let decoder = FormatsJSON.decoder()
        decoder.allowsJSON5 = true
        return try decoder.decode(type, from: data)
    }

    static func decode<T: Decodable>(_ type: T.Type, from url: URL) throws -> T {
        try decode(type, from: Data(contentsOf: url))
    }
}

// MARK: Lenient decoding

/// A key by name, for decoders that read every field on its own and skip what they cannot read.
struct LenientKey: CodingKey {
    var stringValue: String
    var intValue: Int?
    init(_ name: String) { stringValue = name }
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { stringValue = String(intValue); self.intValue = intValue }
}

/// A number that reads as nil instead of failing (a string the decoder cannot convert, an object, a null).
struct LenientNumber: Decodable, Sendable {
    var value: Double?
    init(from decoder: any Decoder) throws { value = try? decoder.singleValueContainer().decode(Double.self) }
}

extension KeyedDecodingContainer where Key == LenientKey {
    /// The value under `name`, or nil when it is missing, null or of another type.
    func lenient<T: Decodable>(_ name: String, as type: T.Type = T.self) -> T? {
        (try? decodeIfPresent(type, forKey: LenientKey(name))) ?? nil
    }

    /// A list of numbers in which an unreadable entry is nil rather than spoiling the list.
    func lenientNumbers(_ name: String) -> [Double?]? {
        lenient(name, as: [LenientNumber].self)?.map(\.value)
    }
}
