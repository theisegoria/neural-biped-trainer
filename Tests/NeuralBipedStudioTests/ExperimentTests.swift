import CryptoKit
import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

@MainActor
@Suite("Experiment pairs")
struct ExperimentTests {
    private func controlSummaries() -> [Int: String] {
        [0: TrialFixtures.controlSummary, 1: TrialFixtures.summary(TrialFixtures.controlSummary, seed: 1)]
    }

    private func recoverySummaries() -> [Int: String] {
        [0: TrialFixtures.recoverySummary, 1: TrialFixtures.summary(TrialFixtures.recoverySummary, seed: 1)]
    }

    /// The comparison fixture with its pair paths pointing at `control` and `arm`.
    private func comparison(control: URL, arm: URL) -> String {
        TrialFixtures.comparison.replacingOccurrences(of: "/trials/control", with: control.path)
            .replacingOccurrences(of: "/trials/recovery", with: arm.path)
    }

    @Test("A finished pair decodes both seeds, both checkpoints and the provenance")
    func finishedPair() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let url = folder.url.appendingPathComponent("control", isDirectory: true)
        try TrialFixtures.writePair(at: url, summaries: controlSummaries())

        #expect(ExperimentPair.isPairFolder(url))
        let pair = try #require(ExperimentPair.read(from: url))
        #expect(pair.name == "control")
        #expect(pair.arm == "control")
        #expect(pair.problems.isEmpty)
        #expect(pair.seeds.map(\.index) == [0, 1])
        #expect(pair.seeds.allSatisfy { $0.state == .reviewed && $0.configuration != nil && $0.run != nil && $0.review != nil })
        #expect(pair.isFinished)

        let seed1 = try #require(pair.seed(1)?.summary)
        #expect(seed1.seed == 1)
        #expect(seed1.trainExitStatus == 0)
        #expect(seed1.updates == 100)
        #expect(seed1.samples == 24_576)
        #expect(seed1.finalStage == "walking")
        #expect(seed1.best?.update == 50)
        #expect(seed1.latest?.update == 100)
        #expect(seed1.latest?.passed == 1)
        #expect(seed1.latest?.flatPass == false)
        #expect(seed1.latest?.survival == 10)
        #expect(seed1.latest?.forward == [0.2, 0.2])
        #expect(seed1.latest?.strides == [0, 0])
        #expect(seed1.latest?.heading == [0.5, 0.5])
        #expect(seed1.latest?.checkpoint?.count == 64)
        let provenance = try #require(seed1.provenance)
        #expect(provenance.gitHead == "71b24babf9a5ef0a07d573c69cacc23cd7a4c138")
        #expect(provenance.gitDirty == false)
        #expect(provenance.configuration == "/trials/control/seed-1.json")
        #expect(provenance.reference == nil)
        #expect(provenance.started != nil && provenance.ended != nil)
        #expect(provenance.freeBytesBefore == 18_159_849_472)
    }

    @Test("A pair with one seed missing still decodes, and the table marks that seed missing")
    func oneSeedMissing() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let url = folder.url.appendingPathComponent("recovery", isDirectory: true)
        try TrialFixtures.writePair(at: url, configured: [0], summaries: [0: TrialFixtures.recoverySummary])

        let pair = try #require(ExperimentPair.read(from: url))
        #expect(pair.seeds.map(\.index) == [0])
        #expect(pair.seed(1) == nil)
        #expect(!pair.isFinished)
        #expect(pair.tableSeeds == [0, 1])

        let table = pair.table
        let missing = table.checkpointRows.filter { $0.seed == 1 && $0.side == .arm }
        #expect(missing.count == 2)
        #expect(missing.allSatisfy { $0.figures == nil && $0.absence == .missing })
        #expect(table.checkpointRows.filter { $0.side == .control }.allSatisfy { $0.absence == .missing })
        #expect(table.runRows.first { $0.seed == 1 && $0.side == .arm }?.run == nil)
        #expect(table.decision == nil)
    }

    @Test("A seed that is training, and one whose review failed, still decode")
    func notYetReviewed() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let url = folder.url.appendingPathComponent("tracking", isDirectory: true)
        try TrialFixtures.writePair(at: url, summaries: [1: TrialFixtures.unreviewedSummary], started: [0])

        let pair = try #require(ExperimentPair.read(from: url))
        #expect(pair.arm == "tracking")
        #expect(pair.seed(0)?.state == .started)
        #expect(pair.seed(0)?.summary == nil)
        let seed1 = try #require(pair.seed(1))
        #expect(seed1.state == .unreviewed)
        #expect(seed1.summary?.trainExitStatus == 1)
        #expect(seed1.summary?.reviewError?.hasPrefix("FileNotFoundError") == true)
        #expect(seed1.summary?.best == nil && seed1.summary?.latest == nil)

        let table = pair.table
        #expect(table.rows(.final).first { $0.seed == 0 && $0.side == .arm }?.absence == .missing)
        #expect(table.rows(.final).first { $0.seed == 1 && $0.side == .arm }?.absence == .notReviewed)
        let run = try #require(table.runRows.first { $0.seed == 1 && $0.side == .arm }?.run)
        #expect(run.trainExitStatus == 1)
        #expect(run.reviewError != nil)
        #expect(table.runRows.first { $0.seed == 1 && $0.side == .arm }?.cells.last == run.reviewError)
    }

    @Test("A folder without seed or summary files is not a pair, and a run folder never is")
    func notPairs() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let plain = folder.url.appendingPathComponent("notes", isDirectory: true)
        try FileManager.default.createDirectory(at: plain, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: plain.appendingPathComponent("control.json"))
        #expect(ExperimentPair.read(from: plain) == nil)
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("run"), state: .finished, updates: 2)
        try Data(TrialFixtures.controlSummary.utf8).write(to: run.appendingPathComponent("summary-0.json"))
        #expect(!ExperimentPair.isPairFolder(run))
        #expect(ExperimentPair.read(from: run) == nil)
    }

    @Test("comparison.json decodes the decision, the rule and both pairs' rows")
    func comparisonDecodes() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let control = folder.url.appendingPathComponent("control", isDirectory: true)
        let arm = folder.url.appendingPathComponent("recovery", isDirectory: true)
        try TrialFixtures.writePair(at: control, summaries: controlSummaries())
        try TrialFixtures.writePair(at: arm, summaries: recoverySummaries())
        try Data(comparison(control: control, arm: arm).utf8).write(to: arm.appendingPathComponent("comparison.json"))

        let pair = try #require(ExperimentPair.read(from: arm))
        let comparison = try #require(pair.comparison)
        #expect(comparison.armName == "recovery")
        #expect(comparison.controlURL?.path == control.path)
        #expect(comparison.rule.first == "flat pass" && comparison.rule.count == 5)
        #expect(comparison.ruleCheckpoint == "final (latest)")
        let decision = try #require(comparison.decision)
        #expect(decision.verdict == .beatsControl)
        #expect(decision.verdict?.title == String(localized: "Beats control"))
        #expect(decision.metric == "flat pass")
        #expect(decision.reason?.hasPrefix("better on both seeds on flat pass") == true)
        #expect(decision.observations.isEmpty)
        #expect(comparison.seeds.keys.sorted() == [0, 1])
        #expect(comparison.seeds[0]?.arm?.final?.strides == 8)
        #expect(comparison.seeds[1]?.control?.final?.flatPass == false)
        #expect(comparison.seeds[1]?.control?.run?.source == "summary")
        #expect(comparison.seeds[1]?.arm?.run?.reviewError == nil)
    }

    @Test("The table has compare-trials.py's rows and columns, from comparison.json or from the two pairs")
    func table() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let controlURL = folder.url.appendingPathComponent("control", isDirectory: true)
        let armURL = folder.url.appendingPathComponent("recovery", isDirectory: true)
        try TrialFixtures.writePair(at: controlURL, summaries: controlSummaries())
        try TrialFixtures.writePair(at: armURL, summaries: recoverySummaries())
        try Data(comparison(control: controlURL, arm: armURL).utf8).write(to: armURL.appendingPathComponent("comparison.json"))
        let control = try #require(ExperimentPair.read(from: controlURL))
        let arm = try #require(ExperimentPair.read(from: armURL))

        let table = arm.table
        #expect(table.checkpointRows.map(\.id) == [
            "0-best-control", "0-best-arm", "0-final-control", "0-final-arm",
            "1-best-control", "1-best-arm", "1-final-control", "1-final-arm",
        ])
        #expect(table.runRows.map(\.id) == ["0-control", "0-arm", "1-control", "1-arm"])
        #expect(TrialTable.checkpointColumns.count == 11)
        #expect(TrialTable.runColumns.count == 7)
        #expect(table.checkpointRows.allSatisfy { $0.cells.count == TrialTable.checkpointColumns.count })
        #expect(table.runRows.allSatisfy { $0.cells.count == TrialTable.runColumns.count })
        let armFinal = try #require(table.rows(.final).first { $0.seed == 0 && $0.side == .arm })
        #expect(armFinal.cells == [String(localized: "Arm"), "0", String(localized: "Final"), 100.formatted(), 16.formatted(),
                                   String(localized: "yes"), TrialTable.format(10.0, digits: 2), TrialTable.format(1.5),
                                   TrialTable.format(1.5), "\(TrialTable.format(4.0, digits: 1)) / \(TrialTable.format(4.0, digits: 1))",
                                   "\(TrialTable.format(0.5)) / \(TrialTable.format(0.5))"])
        #expect(table.decision?.verdict == .beatsControl)
        #expect(table.armName == "recovery")

        // The same rows from the summaries, and the verdict because the comparison was made against this control.
        let fromPairs = TrialTable(control: control, arm: arm)
        #expect(fromPairs.checkpointRows.map(\.id) == table.checkpointRows.map(\.id))
        #expect(fromPairs.checkpointRows.map(\.figures) == table.checkpointRows.map(\.figures))
        #expect(fromPairs.runRows.map(\.run?.trainExitStatus) == table.runRows.map(\.run?.trainExitStatus))
        #expect(fromPairs.decision == table.decision)
        // Against another control the comparison's verdict does not apply.
        #expect(TrialTable(control: arm, arm: arm).decision == nil)
    }

    @Test("A saved win expires when an arm or control result changes or goes missing")
    func changedResultsSuppressPriorVerdicts() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let control = folder.url.appendingPathComponent("control", isDirectory: true)
        let arm = folder.url.appendingPathComponent("recovery", isDirectory: true)
        try TrialFixtures.writePair(at: control, summaries: controlSummaries())
        try TrialFixtures.writePair(at: arm, summaries: recoverySummaries())
        let report = Data(comparison(control: control, arm: arm).utf8)
        try report.write(to: arm.appendingPathComponent("comparison.json"))
        func displayed() throws -> TrialTable {
            try #require(LibraryScanner.experiments(in: folder.url).first { $0.name == "recovery" }).table
        }
        #expect(try displayed().decision?.verdict == .beatsControl)
        let summary = arm.appendingPathComponent("summary-0.json")
        let saved = try Data(contentsOf: summary)
        let changed = TrialFixtures.recoverySummary.replacingOccurrences(of: #""passed": 16"#, with: #""passed": 0"#)
            .replacingOccurrences(of: #""flatPass": true"#, with: #""flatPass": false"#)
        try Data(changed.utf8).write(to: summary)
        let updated = try displayed()
        #expect(updated.decision == nil)
        #expect(updated.rows(.final).first { $0.side == .arm && $0.seed == 0 }?.figures?.passed == 0)
        try FileManager.default.removeItem(at: summary)
        #expect(try displayed().decision == nil)
        try saved.write(to: summary)
        #expect(try displayed().decision?.verdict == .beatsControl)
        try FileManager.default.removeItem(at: control.appendingPathComponent("summary-1.json"))
        #expect(try displayed().decision == nil)
        let direct = TrialTable(control: ExperimentPair.read(from: control), arm: try #require(ExperimentPair.read(from: arm)))
        #expect(direct.decision == nil)
        try FileManager.default.removeItem(at: control)
        let offline = try displayed()
        #expect(offline.decision == nil)
        #expect(offline.rows(.final).first { $0.side == .control && $0.seed == 0 }?.figures?.passed == 1)
        #expect(try Data(contentsOf: arm.appendingPathComponent("comparison.json")) == report)
    }

    @Test("Unsigned confirmation seeds participate in the table and both sides of the verdict")
    func unsignedConfirmationSeedsStayInTheComparison() throws {
        for key in ["9223372036854775808", "18446744073709551615"] {
            let folder = try TemporaryFolder()
            defer { folder.cleanUp() }
            let control = folder.url.appendingPathComponent("control", isDirectory: true)
            let arm = folder.url.appendingPathComponent("recovery", isDirectory: true)
            try TrialFixtures.writePair(at: control, summaries: controlSummaries())
            try TrialFixtures.writePair(at: arm, summaries: recoverySummaries())
            let raw = Data(comparison(control: control, arm: arm).utf8)
            var report = try #require(JSONSerialization.jsonObject(with: raw) as? [String: Any])
            var seeds = try #require(report["seeds"] as? [String: [String: [String: Any]]])
            seeds[key] = seeds["0"]
            let name = "summary-\(key).json"
            for (side, root) in [("arm", arm), ("control", control)] {
                let fixture = side == "arm" ? TrialFixtures.recoverySummary : TrialFixtures.controlSummary
                let bytes = Data(fixture.replacingOccurrences(of: #""seed": 0"#, with: "\"seed\": \(key)").utf8)
                try bytes.write(to: root.appendingPathComponent(name))
                seeds[key]?[side]?["summarySHA256"] = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            }
            report["seeds"] = seeds
            try JSONSerialization.data(withJSONObject: report).write(to: arm.appendingPathComponent("comparison.json"))
            func displayed() throws -> ExperimentPair {
                try #require(LibraryScanner.experiments(in: folder.url).first { $0.name == "recovery" })
            }
            let pair = try displayed()
            #expect(pair.table.decision?.verdict == .beatsControl)
            #expect(pair.table.runRows.filter { String($0.seed) == key }.count == 2)
            #expect(pair.table.rows(.final).filter { String($0.seed) == key }.count == 2)
            #expect(pair.seeds.last?.summary?.seed.map(String.init) == key)
            let summary = arm.appendingPathComponent(name)
            let saved = try Data(contentsOf: summary)
            try (saved + Data("\n".utf8)).write(to: summary)
            #expect(try displayed().table.decision == nil)
            try saved.write(to: summary)
            #expect(try displayed().table.decision?.verdict == .beatsControl)
            try FileManager.default.removeItem(at: control.appendingPathComponent(name))
            #expect(try displayed().table.decision == nil)
            try FileManager.default.removeItem(at: summary)
            let incomplete = try displayed()
            #expect(!incomplete.isFinished)
            #expect(incomplete.tableSeeds.map(String.init) == ["0", "1", key])
        }
    }

    @Test("Noncanonical or out-of-range seed identifiers cannot validate a saved win")
    func invalidSeedAliasesNeverAuthorizeWins() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let control = folder.url.appendingPathComponent("control", isDirectory: true)
        let arm = folder.url.appendingPathComponent("recovery", isDirectory: true)
        try TrialFixtures.writePair(at: control, summaries: controlSummaries())
        try TrialFixtures.writePair(at: arm, summaries: recoverySummaries())
        let raw = Data(comparison(control: control, arm: arm).utf8)
        var report = try #require(JSONSerialization.jsonObject(with: raw) as? [String: Any])
        let valid = try #require(report["seeds"] as? [String: Any])
        let destination = arm.appendingPathComponent("comparison.json")
        for key in ["01", "+1", "-0", "-1", "bad", "18446744073709551616"] {
            var seeds = valid
            seeds[key] = valid["1"]
            report["seeds"] = seeds
            try JSONSerialization.data(withJSONObject: report).write(to: destination)
            #expect(ExperimentPair.read(from: arm)?.table.decision == nil, "Unexpected win for key \(key)")
        }
        var decision = try #require(report["decision"] as? [String: Any])
        decision["confirmed"] = true
        report["decision"] = decision
        report["seeds"] = valid
        try JSONSerialization.data(withJSONObject: report).write(to: destination)
        #expect(ExperimentPair.read(from: arm)?.table.decision == nil)
        try raw.write(to: destination)
        #expect(ExperimentPair.read(from: arm)?.table.decision?.verdict == .beatsControl)
        try FileManager.default.moveItem(at: arm.appendingPathComponent("summary-1.json"),
                                         to: arm.appendingPathComponent("summary-01.json"))
        #expect(ExperimentPair.read(from: arm)?.table.decision == nil)
    }

    @Test("Summary hashes distinguish a different checkpoint with identical measurements")
    func replacedCheckpointSuppressesPriorVerdict() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let control = folder.url.appendingPathComponent("control", isDirectory: true)
        let arm = folder.url.appendingPathComponent("recovery", isDirectory: true)
        try TrialFixtures.writePair(at: control, summaries: controlSummaries())
        try TrialFixtures.writePair(at: arm, summaries: recoverySummaries())
        let raw = Data(comparison(control: control, arm: arm).utf8)
        var report = try #require(JSONSerialization.jsonObject(with: raw) as? [String: Any])
        var seeds = try #require(report["seeds"] as? [String: [String: [String: Any]]])
        for seed in ["0", "1"] {
            for (side, root) in [("arm", arm), ("control", control)] {
                let bytes = try Data(contentsOf: root.appendingPathComponent("summary-\(seed).json"))
                seeds[seed]?[side]?["summarySHA256"] = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            }
        }
        report["seeds"] = seeds
        try JSONSerialization.data(withJSONObject: report).write(to: arm.appendingPathComponent("comparison.json"))
        #expect(ExperimentPair.read(from: arm)?.table.decision?.verdict == .beatsControl)
        let summary = arm.appendingPathComponent("summary-1.json")
        let replacement = try String(contentsOf: summary, encoding: .utf8)
            .replacingOccurrences(of: #""checkpoint": "e731"#, with: #""checkpoint": "a731"#)
        try Data(replacement.utf8).write(to: summary)
        #expect(ExperimentPair.read(from: arm)?.table.decision == nil)
    }

    @Test("A comparison with a seed missing in one pair marks those rows missing")
    func comparisonWithMissingSeed() throws {
        var object = try #require(try JSONSerialization.jsonObject(with: Data(TrialFixtures.comparison.utf8)) as? [String: Any])
        var seeds = try #require(object["seeds"] as? [String: Any])
        var seed1 = try #require(seeds["1"] as? [String: Any])
        seed1["arm"] = NSNull()
        seeds["1"] = seed1
        object["seeds"] = seeds
        object["decision"] = ["metric": NSNull(), "observations": [],
                              "reason": "seed 1 has no reviewed final checkpoint in one of the pairs", "verdict": "no result"]
        let data = try JSONSerialization.data(withJSONObject: object)
        let comparison = try ExperimentPair.decode(TrialComparison.self, from: data)
        let table = TrialTable(comparison: comparison)
        #expect(table.checkpointRows.filter { $0.seed == 1 && $0.side == .arm }.allSatisfy { $0.absence == .missing })
        #expect(table.checkpointRows.filter { $0.seed == 1 && $0.side == .control }.allSatisfy { $0.figures != nil })
        #expect(table.decision?.verdict == .noResult)
        #expect(table.decision?.metric == nil)
    }

    @Test("Python's NaN and the helper's \"nan\" read as numbers; an unreadable value is skipped, not the file")
    func nonFiniteNumbers() throws {
        let text = TrialFixtures.recoverySummary
            .replacingOccurrences(of: "\"survival\": 10.0", with: "\"survival\": NaN")
            .replacingOccurrences(of: "\"samplesPerSecond\": 2457.6", with: "\"samplesPerSecond\": \"nan\"")
            .replacingOccurrences(of: "\"updates\": 100", with: "\"updates\": \"one hundred\"")
        let summary = try ExperimentPair.decode(TrialSummary.self, from: Data(text.utf8))
        #expect(summary.latest?.survival?.isNaN == true)
        #expect(summary.samplesPerSecond?.isNaN == true)
        #expect(summary.updates == nil)
        #expect(summary.latest?.update == 100)
        #expect(TrialTable.format(summary.latest?.survival) == "nan")
    }

    @Test("The library lists pair folders beside runs, in the library and inside projects")
    func libraryListsExperiments() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        try SampleRuns.writeLibrary(at: folder.url)
        let control = folder.url.appendingPathComponent("flat-1024 control", isDirectory: true)
        let arm = folder.url.appendingPathComponent("Walking/recovery pair", isDirectory: true)
        try TrialFixtures.writePair(at: control, summaries: controlSummaries())
        try TrialFixtures.writePair(at: arm, summaries: recoverySummaries())
        try Data(comparison(control: control, arm: arm).utf8).write(to: arm.appendingPathComponent("comparison.json"))

        let pairs = LibraryScanner.experiments(in: folder.url)
        #expect(pairs.map(\.name) == ["flat-1024 control", "recovery pair"])
        #expect(pairs.map(\.project) == [nil, "Walking"])

        // Run and project listing is unchanged: a pair in the library is a project of its seed runs; one inside a
        // project adds no runs to it.
        let projects = LibraryScanner.scan(folder.url)
        #expect(Set(projects.map(\.name)) == ["Walking", "Turning", "flat-1024 control"])
        #expect(projects.first { $0.name == "flat-1024 control" }?.runs.map(\.name).sorted() == ["seed-0", "seed-1"])
        #expect(projects.first { $0.name == "Walking" }?.runs.count == 3)

        let library = RunLibrary(root: folder.url, watch: false)
        await library.rescan()
        #expect(library.experiments.map(\.name) == ["flat-1024 control", "recovery pair"])
        let recovery = try #require(library.experiments.first { $0.name == "recovery pair" })
        #expect(library.experiment(id: recovery.id) == recovery)
        #expect(library.control(for: recovery)?.name == "flat-1024 control")
        let seedRun = try #require(library.runs.first { $0.project == "flat-1024 control" && $0.name == "seed-0" })
        #expect(library.experiment(containing: seedRun)?.name == "flat-1024 control")
        library.searchText = "recovery"
        #expect(library.visibleExperiments.map(\.name) == ["recovery pair"])

        // A new summary is picked up by the rescan that a path outside any known run triggers.
        try FileManager.default.removeItem(at: arm.appendingPathComponent("summary-1.json"))
        await library.refresh(paths: [arm.appendingPathComponent("summary-1.json").path])
        #expect(library.experiments.first { $0.name == "recovery pair" }?.seed(1)?.summary == nil)
    }
}
