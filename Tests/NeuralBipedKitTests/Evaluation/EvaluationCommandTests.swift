import Foundation
import Testing
@testable import NeuralBipedKit

@Suite(.serialized) struct EvaluationCommandTests {
    /// A temp folder with the stable box's description and a zero policy saved as a checkpoint.
    struct Fixture {
        let folder: URL
        let characterURL: URL
        let checkpointURL: URL

        init() throws {
            folder = try EvaluationTesting.temporaryFolder()
            characterURL = folder.appendingPathComponent("box.json")
            checkpointURL = folder.appendingPathComponent("zero.nbcheckpoint")
            try EvaluationTesting.writeCharacter(StableBox.description(), to: characterURL)
            try EvaluationTesting.writeCheckpoint(EvaluationTesting.constantPolicy(StableBox.character()), to: checkpointURL)
        }
    }

    @Test func nativeTrainingCheckpointsLoadTheirPolicyAndNormalizer() throws {
        let folder = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let checkpoints = RunLayout.url(RunLayout.checkpoints, in: folder)
        try FileManager.default.createDirectory(at: checkpoints, withIntermediateDirectories: true)
        var original = TrainingCheckpointTests.checkpoint(update: 7)
        original.trainer.configuration.observationClip = 3.25
        let latestURL = checkpoints.appendingPathComponent("latest.nbcheckpoint")
        try original.write(to: latestURL)
        let loaded = try PolicyLoader.load(latestURL)
        #expect(loaded.policy.actor == original.trainer.parameters.actor)
        #expect(loaded.policy.logStd == original.trainer.parameters.logStd)
        #expect(loaded.policy.observationNormalizer == original.trainer.observationNormalizer.state(clip: 3.25))
        #expect(try PolicyLoader.load(folder).policy == loaded.policy)
        #expect(try PolicyLoader.load(latestURL, prefix: "policy").policy == loaded.policy)
        #expect(throws: BipedError.self) { try PolicyLoader.load(latestURL, prefix: "elsewhere") }
        let best = TrainingCheckpointTests.checkpoint(update: 3, seed: 19)
        try best.write(to: checkpoints.appendingPathComponent("best.nbcheckpoint"))
        #expect(try PolicyLoader.load(folder).policy.actor == best.trainer.parameters.actor)
        #expect(try PolicyLoader.load(latestURL).policy.actor == original.trainer.parameters.actor)
    }

    @Test func runContextPreservesTrainingSettingsAndSelectsExactCheckpoint() throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let run = f.folder.appendingPathComponent("run")
        let checkpoints = RunLayout.url(RunLayout.checkpoints, in: run)
        try FileManager.default.createDirectory(at: checkpoints, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: f.characterURL, to: run.appendingPathComponent("character.json"))
        var configuration = try RunConfiguration.defaults(character: .file(path: "character.json"),
                                                           environmentCount: 1, relativeTo: run)
        configuration.simulation.timestep = 0.004
        configuration.environment.actionScale = 0.23
        configuration.evaluation.suite = EvaluationSuite.naturalLocomotionName
        try configuration.write(to: RunLayout.url(RunLayout.configuration, in: run))
        let latest = try EvaluationTesting.constantPolicy(StableBox.character(), action: 0.1)
        try EvaluationTesting.writeCheckpoint(latest, to: checkpoints.appendingPathComponent("latest.nbcheckpoint"))
        let options: Set<String> = ["run", "checkpoint", "character", "policy", "environment", "prefix"]
        func arguments(_ selection: String) throws -> CommandArguments {
            try CommandArguments(["--run", run.path, "--checkpoint", selection], command: "evaluate", options: options, flags: [])
        }
        let context = try CommandHelpers.policyContext(arguments("latest"))
        #expect(context.loaded.policy == latest)
        #expect(try PolicyLoader.load(run).policy == latest)
        #expect(context.character.simulation == configuration.simulation)
        #expect(context.character.environment == configuration.environment)
        #expect(context.suite == EvaluationSuite.naturalLocomotionName)
        #expect(throws: BipedError.self) { try CommandHelpers.policyContext(arguments("best")) }
        try FileManager.default.copyItem(at: f.checkpointURL, to: checkpoints.appendingPathComponent("best.nbcheckpoint"))
        #expect(try CommandHelpers.policyContext(arguments("best")).loaded.policy != latest)
        #expect(try PolicyLoader.load(run).policy == CommandHelpers.policyContext(arguments("best")).loaded.policy)
        let output = CommandOutput()
        try FileManager.default.copyItem(at: f.checkpointURL, to: checkpoints.appendingPathComponent("update-000150.nbcheckpoint"))
        _ = try NeuralBipedCommands.evaluate(["--run", run.path, "--checkpoint", "update-000150", "--suite", "locomotion",
                                               "--stage", "stand", "--episodes", "1"], output: output)
        let reports = try FileManager.default.contentsOfDirectory(atPath: RunLayout.url(RunLayout.evaluations, in: run).path)
        #expect(reports.contains("latest.json"))
        #expect(reports.filter { $0.hasPrefix("manual-") }.count == 1)
        #expect(output.text.contains("Report written to"))
        let recordingURL = RunLayout.url(RunLayout.recording, in: run)
        #expect(FileManager.default.fileExists(atPath: recordingURL.path))
        let index = try FormatsJSON.read(RecordingIndex.self, from: recordingURL.appendingPathExtension("index.json"))
        #expect(index.segments.map(\.scenario) == ["stand"])
        #expect(index.segments.first?.packetCount ?? 0 > 0)
        let source = try #require(index.evidence)
        #expect(source.role == "simulation" && source.engine == "native")
        #expect(source.trainingSeed == configuration.seed)
        // The fixture is a legacy tensor archive without a training checkpoint header.
        #expect(try source.sourceSHA256 == RecordingIndex.digest(Data(contentsOf: f.checkpointURL)))
        #expect(source.checkpointSHA256 == nil)
        #expect(try source.recordingSHA256 == RecordingIndex.digest(Data(contentsOf: recordingURL)))
        try index.validateSource(Data(contentsOf: recordingURL))
        #expect(throws: BipedError.self) { try index.validateSource(Data([0, 1])) }
        let report = RunLayout.url(RunLayout.evaluations, in: run).appendingPathComponent("latest.json")
        #expect(try source.reportSHA256 == RecordingIndex.digest(Data(contentsOf: report)))
        let original = try Data(contentsOf: recordingURL)
        #expect(throws: BipedError.self) {
            try NeuralBipedCommands.evaluate(["--run", run.path, "--record", report.path,
                                              "--stage", "stand", "--episodes", "1"], output: output)
        }
        #expect(try Data(contentsOf: recordingURL) == original)
        #expect(try source.reportSHA256 == RecordingIndex.digest(Data(contentsOf: report)))
        #expect(!FileManager.default.fileExists(atPath: report.appendingPathExtension("index.json").path))
    }

    @Test func evaluatePassesStandAndWritesTheReport() throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let reportURL = f.folder.appendingPathComponent("report.json")
        let recordingURL = f.folder.appendingPathComponent("stand.nbframes")
        let output = CommandOutput()
        let status = try NeuralBipedCommands.evaluate(
            ["--policy", f.checkpointURL.path, "--character", f.characterURL.path, "--stage", "stand", "--episodes", "2",
             "--out", reportURL.path, "--record", recordingURL.path], output: output)
        #expect(status == 0, "\(output.text)")
        let report = try FormatsJSON.read(EvaluationReport.self, from: reportURL)
        #expect(report.passed && report.scenarios.map(\.name) == ["stand"])
        #expect(output.text.contains("PASSED: 1 of 1 scenarios of stage stand"))
        #expect(output.text.contains("Uneven ground"))
        #expect(FileManager.default.fileExists(atPath: recordingURL.path))
    }

    @Test func evaluateFailsTheWholeSuiteAndPrintsJSON() throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let output = CommandOutput()
        let status = try NeuralBipedCommands.evaluate(
            ["--policy", f.checkpointURL.path, "--character", f.characterURL.path, "--stage", "walk", "--episodes", "1",
             "--json"], output: output)
        #expect(status == 1)
        let run = try FormatsJSON.decoder().decode(EvaluationRun.self, from: Data(output.text.utf8))
        #expect(!run.passed && run.stage == "walk" && run.scenarios.count == 4)
    }

    @Test func failedRecordingReplacementCannotLeaveTheOldIndex() throws {
        let root = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: root) }
        let recording = root.appendingPathComponent("blocked.nbframes")
        let index = recording.appendingPathExtension("index.json")
        try FileManager.default.createDirectory(at: recording, withIntermediateDirectories: true)
        try Data([1]).write(to: recording.appendingPathComponent("keep"))
        try Data([2]).write(to: index)
        #expect(throws: BipedError.self) { try EvaluationRecorder(url: recording).finish() }
        #expect(!FileManager.default.fileExists(atPath: index.path))
    }

    @Test func recordingIndexInvalidationCannotRemoveFoldersOrLinks() throws {
        let fm = FileManager.default
        let root = try EvaluationTesting.temporaryFolder()
        defer { try? fm.removeItem(at: root) }
        let recording = root.appendingPathComponent("take.nbframes")
        let index = recording.appendingPathExtension("index.json")
        let keep = index.appendingPathComponent("keep.txt")
        try fm.createDirectory(at: index, withIntermediateDirectories: false)
        try Data("notes".utf8).write(to: keep)
        #expect(throws: BipedError.self) { try EvaluationRecorder(url: recording).finish() }
        #expect(try Data(contentsOf: keep) == Data("notes".utf8))
        #expect(!fm.fileExists(atPath: recording.path))
        let other = root.appendingPathComponent("other.nbframes")
        let link = other.appendingPathExtension("index.json")
        try fm.createSymbolicLink(at: link, withDestinationURL: keep)
        #expect(throws: BipedError.self) { try EvaluationRecorder(url: other).finish() }
        #expect(try fm.destinationOfSymbolicLink(atPath: link.path) == keep.path)
        #expect(!fm.fileExists(atPath: other.path))
    }

    @Test func evaluateRejectsOverlappingPathsBeforeWritingEvenThroughDirectoryAliases() throws {
        let f = try Fixture()
        let fm = FileManager.default
        defer { try? fm.removeItem(at: f.folder) }
        let alias = f.folder.appendingPathComponent("alias")
        try fm.createSymbolicLink(at: alias, withDestinationURL: f.folder)
        let recording = f.folder.appendingPathComponent("new/take.nbframes")
        let indirect = alias.appendingPathComponent("new/take.nbframes")
        for report in [recording, recording.appendingPathExtension("index.json"), indirect,
                       indirect.appendingPathExtension("index.json"), indirect.appendingPathComponent("nested.json")] {
            #expect(throws: BipedError.self) {
                try NeuralBipedCommands.evaluate(
                    ["--policy", f.checkpointURL.path, "--character", f.characterURL.path, "--stage", "stand",
                     "--episodes", "1", "--record", recording.path, "--out", report.path], output: CommandOutput())
            }
            #expect(!fm.fileExists(atPath: recording.deletingLastPathComponent().path))
        }
    }

    @Test func evaluationPreservesInputsAndUnknownFilesButCanRefreshItsOwnOutputs() throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let args = ["--policy", f.checkpointURL.path, "--character", f.characterURL.path,
                    "--stage", "stand", "--episodes", "1"]
        for source in [f.checkpointURL, f.characterURL] {
            let original = try Data(contentsOf: source)
            for option in ["--out", "--record"] {
                #expect(throws: BipedError.self) {
                    try NeuralBipedCommands.evaluate(args + [option, source.path], output: CommandOutput())
                }
                #expect(try Data(contentsOf: source) == original)
            }
        }
        let frames = f.folder.appendingPathComponent("take.nbframes")
        let report = f.folder.appendingPathComponent("result.json")
        let index = frames.appendingPathExtension("index.json")
        let save = args + ["--record", frames.path, "--out", report.path]
        for seed in ["1", "2"] {
            _ = try NeuralBipedCommands.evaluate(save + ["--evaluation-seed", seed], output: CommandOutput())
            let saved = try FormatsJSON.read(RecordingIndex.self, from: index)
            #expect(saved.evidence?.evaluationSeed == UInt64(seed))
            try saved.validateSource(Data(contentsOf: frames))
            #expect(try saved.evidence?.reportSHA256 == RecordingIndex.digest(Data(contentsOf: report)))
        }
        let previous = try Data(contentsOf: frames)
        var reference = try FormatsJSON.read(RecordingIndex.self, from: index)
        reference.evidence?.role = "reference"
        try FormatsJSON.write(reference, to: index)
        #expect(throws: BipedError.self) { try NeuralBipedCommands.evaluate(save, output: CommandOutput()) }
        #expect(try FormatsJSON.read(RecordingIndex.self, from: index) == reference)
        let unrelated = Data("private notes".utf8)
        try unrelated.write(to: index)
        #expect(throws: BipedError.self) { try NeuralBipedCommands.evaluate(save, output: CommandOutput()) }
        // The file could also appear after the command's preflight, during a long simulation.
        #expect(throws: BipedError.self) {
            try EvaluationRecorder(url: frames).finish(report: EvaluationReport(suite: "stand", scenarios: []))
        }
        #expect(try Data(contentsOf: index) == unrelated)
        #expect(try Data(contentsOf: frames) == previous)
    }

    @Test func evaluationOnlyRefreshesAnIndexBesideItsMatchingRecording() throws {
        let f = try Fixture()
        let fm = FileManager.default
        defer { try? fm.removeItem(at: f.folder) }
        let args = ["--policy", f.checkpointURL.path, "--character", f.characterURL.path,
                    "--stage", "stand", "--episodes", "1", "--record"]
        let original = f.folder.appendingPathComponent("original/take.nbframes")
        _ = try NeuralBipedCommands.evaluate(args + [original.path], output: CommandOutput())
        let frames = try Data(contentsOf: original)
        let moved = f.folder.appendingPathComponent("moved/take.nbframes")
        try fm.moveItem(at: original.deletingLastPathComponent(), to: moved.deletingLastPathComponent())
        let index = moved.appendingPathExtension("index.json")
        let originalIndex = try Data(contentsOf: index)
        let refresh = args + [moved.path, "--evaluation-seed", "42"]
        try fm.removeItem(at: moved)
        #expect(throws: BipedError.self) { try NeuralBipedCommands.evaluate(refresh, output: CommandOutput()) }
        #expect(!fm.fileExists(atPath: moved.path))
        try Data().write(to: moved)
        #expect(throws: BipedError.self) { try NeuralBipedCommands.evaluate(refresh, output: CommandOutput()) }
        #expect(try Data(contentsOf: moved).isEmpty)
        let changed = frames + Data([1])
        try changed.write(to: moved)
        #expect(throws: BipedError.self) { try NeuralBipedCommands.evaluate(refresh, output: CommandOutput()) }
        #expect(try Data(contentsOf: moved) == changed)
        #expect(try Data(contentsOf: index) == originalIndex)
        try frames.write(to: moved)
        _ = try NeuralBipedCommands.evaluate(refresh, output: CommandOutput())
        let refreshed = try FormatsJSON.read(RecordingIndex.self, from: index)
        #expect(refreshed.evidence?.evaluationSeed == 42)
        try refreshed.validateSource(Data(contentsOf: moved))
    }

    @Test func evaluationProtectsLegacyReferenceWithOrWithoutAnIndex() throws {
        let f = try Fixture()
        let fm = FileManager.default
        defer { try? fm.removeItem(at: f.folder) }
        let recording = RunLayout.url(RunLayout.recording, in: f.folder)
        let sidecar = recording.appendingPathExtension("index.json")
        let marker = f.folder.appendingPathComponent("reference.nbref")
        let args = ["--policy", f.checkpointURL.path, "--character", f.characterURL.path,
                    "--stage", "stand", "--episodes", "1", "--record"]
        _ = try NeuralBipedCommands.evaluate(args + [recording.path], output: CommandOutput())
        let frames = try Data(contentsOf: recording)
        var legacy = try FormatsJSON.read(RecordingIndex.self, from: sidecar)
        legacy.evidence = nil
        try FormatsJSON.write(legacy, to: sidecar)
        try Data("reference".utf8).write(to: marker)
        #expect(throws: BipedError.self) {
            try NeuralBipedCommands.evaluate(args + [recording.path], output: CommandOutput())
        }
        #expect(try FormatsJSON.read(RecordingIndex.self, from: sidecar) == legacy)
        try fm.removeItem(at: sidecar)
        let alias = f.folder.appendingPathComponent(RunLayout.recording.uppercased())
        for path in [recording, alias] where fm.fileExists(atPath: path.path) {
            #expect(throws: BipedError.self) {
                try NeuralBipedCommands.evaluate(args + [path.path], output: CommandOutput())
            }
        }
        let other = f.folder.appendingPathComponent("trial.nbframes")
        _ = try NeuralBipedCommands.evaluate(args + [other.path], output: CommandOutput())
        #expect(fm.fileExists(atPath: other.path))
        #expect(try Data(contentsOf: recording) == frames)
        #expect(!fm.fileExists(atPath: sidecar.path))
    }

    @Test func evaluateGivesHelpfulErrors() throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let output = CommandOutput()
        #expect(throws: BipedError.self) { try NeuralBipedCommands.evaluate(["--character", "reference-humanoid"], output: output) }
        #expect(throws: BipedError.self) {
            try NeuralBipedCommands.evaluate(["--policy", f.checkpointURL.path, "--bogus"], output: output)
        }
        #expect(throws: BipedError.self) {
            try NeuralBipedCommands.evaluate(["--policy", f.checkpointURL.path, "--character", "no-such-character"], output: output)
        }
        // The box's zero policy does not fit the humanoid.
        #expect(throws: BipedError.self) {
            try NeuralBipedCommands.evaluate(["--policy", f.checkpointURL.path, "--character", "reference-humanoid",
                                              "--stage", "stand"], output: output)
        }
        #expect(throws: BipedError.self) {
            try NeuralBipedCommands.evaluate(["--policy", f.checkpointURL.path, "--character", f.characterURL.path,
                                              "--prefix", "elsewhere"], output: output)
        }
    }

    @Test func policyLoaderFindsAPolicyUnderAnotherPrefix() throws {
        let folder = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("trainer.nbcheckpoint")
        let policy = try EvaluationTesting.constantPolicy(StableBox.character(), action: 0.1)
        try EvaluationTesting.writeCheckpoint(policy, to: url, prefix: "train.policy")
        let loaded = try PolicyLoader.load(url)
        #expect(loaded.prefix == "train.policy" && loaded.policy == policy && loaded.source == .checkpoint)
    }

    @Test func exportPublishesCombinedVerdictAndPreservesEarlierBundleOnFailedRetry() async throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let folder = f.folder.appendingPathComponent("export")
        let loaded = try PolicyLoader.load(f.checkpointURL)
        let character = try StableBox.character()
        let manifest = try NeuralBipedCommands.manifest(for: loaded, character: character, precision: .float32,
                                                       batch: .fixed(1))
        let bundle = try PolicyBundle.write(loaded.policy, manifest: manifest, to: folder)
        // The public parity API retains its documented behavior.
        let parity = try await bundle.validate(computeUnits: .cpuOnly)
        #expect(parity.passed)
        #expect(try bundle.validationReport()?.passed == true)
        do {
            _ = try await NeuralBipedCommands.validateExport(bundle) {
                #expect(try bundle.validationReport() == nil, "parity must remain unpublished while motion is pending")
                throw BipedError("Injected motion evaluation failure")
            }
            Issue.record("Expected evaluation failure")
        } catch let error as BipedError {
            #expect(error.message == "Injected motion evaluation failure")
        }
        #expect(try bundle.validationReport() == nil)
        // A new attempt stages independently. An error loading its input preserves the published generation.
        _ = try await bundle.validate(computeUnits: .cpuOnly)
        #expect(throws: BipedError.self) {
            try NeuralBipedCommands.export(["--policy", f.folder.appendingPathComponent("missing").path,
                                             "--out", folder.path], output: CommandOutput())
        }
        #expect(try bundle.validationReport() == parity)
    }

    @Test func exportRefusesAFailingPolicyThenKeepsItWithAllowFailing() throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let bundle = f.folder.appendingPathComponent("export")
        let base = ["--policy", f.checkpointURL.path, "--character", f.characterURL.path, "--out", bundle.path,
                    "--episodes", "1"]
        let output = CommandOutput()
        #expect(try NeuralBipedCommands.export(base, output: output) == 1, "\(output.text)")
        #expect(output.text.contains("Export refused"))
        let validation = try #require(try PolicyBundle.read(from: bundle).validationReport())
        #expect(!validation.passed)
        #expect(validation.coreMLMaxAbsoluteError <= validation.tolerance, "parity itself passes; the evaluation fails")
        let evaluation = try FormatsJSON.read(EvaluationReport.self,
                                              from: bundle.appendingPathComponent(NeuralBipedCommands.bundleEvaluationName))
        #expect(!evaluation.passed)
        #expect(evaluation.scenarios.first { $0.name == "stand" }?.passed == true, "stand passes through Core ML too")

        let previousManifest = try Data(contentsOf: bundle.appendingPathComponent(PolicyBundle.manifestName))
        let judged = CommandOutput()
        #expect(try NeuralBipedCommands.export(base + ["--json"], output: judged) == 1)
        let attempt = try JSONDecoder().decode(ExportSummaryProbe.self, from: Data(judged.text.utf8))
        #expect(attempt.bundle != bundle.path)
        #expect(try Data(contentsOf: bundle.appendingPathComponent(PolicyBundle.manifestName)) == previousManifest)
        #expect(try PolicyBundle.read(from: URL(fileURLWithPath: attempt.bundle)).validationReport()?.passed == false)
        let kept = CommandOutput()
        let guiOptions = ["--policy", f.checkpointURL.path, "--character", f.characterURL.path,
                          "--output", bundle.path, "--precision", "float32", "--batch", "flexible", "--episodes", "1",
                          "--suite", "locomotion", "--allow-failing", "--json"]
        #expect(try NeuralBipedCommands.export(guiOptions, output: kept) == 0)
        let exported = try PolicyBundle.read(from: bundle)
        #expect(exported.manifest.coreMLBatch == .flexible(maximum: nil))
        #expect(exported.manifest.provenance["evaluationSuite"] == EvaluationSuite.locomotionName)
        let summary = try JSONDecoder().decode(ExportSummaryProbe.self, from: Data(kept.text.utf8))
        #expect(summary.allowedFailing && !summary.passed)
        #expect(try exported.validationReport() == summary.validation)
        #expect((summary.validation.routeSampleCount ?? 0) > 0)
        #expect(try PolicyBundle.read(from: bundle).policy == EvaluationTesting.constantPolicy(StableBox.character()))
    }

    struct ExportSummaryProbe: Decodable {
        var validation: PolicyValidationReport
        var bundle: String
        var passed: Bool
        var allowedFailing: Bool
    }

    @Test func rejectsExcessiveRouteErrorEvenWhenSyntheticParityPasses() async throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let character = try StableBox.character()
        let policy = try PolicyLoader.load(f.checkpointURL)
        let manifest = try NeuralBipedCommands.manifest(for: policy, character: character, precision: .float32,
                                                       batch: .fixed(1))
        let bundle = try PolicyBundle.write(policy.policy, manifest: manifest, to: f.folder.appendingPathComponent("export"))
        let (measured, _) = try await NeuralBipedCommands.validateExport(bundle, requireRoute: true) {
            var suite = EvaluationSuite.locomotion(for: character, episodes: 1)
            suite.scenarios = [suite.scenarios[0]]
            let evaluator = try PolicyEvaluator(character: character, suite: suite)
            let cpu = CPUEvaluationPolicy(policy.policy, capacity: 1)
            let audit = try AuditedPolicy(cpu, reference: policy.policy)
            let result = try evaluator.run(using: audit)
            #expect(result.passed)
            var vectors = audit.vectors
            vectors.maxRouteError = 0.1
            try CommandHelpers.writeJSON(vectors, to: bundle.url.appendingPathComponent(PolicyBundle.routeVectorsName))
            return result
        }
        #expect(measured.coreMLMaxAbsoluteError < measured.tolerance)
        #expect(measured.maxRouteError == 0.1 && !measured.passed)
        #expect(try bundle.validationReport() == measured)
    }

    @Test func inspectDescribesEveryKindOfPath() throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }

        var output = CommandOutput()
        #expect(try NeuralBipedCommands.inspect(["reference-humanoid"], output: output) == 0)
        #expect(output.text.contains("character") && output.text.contains("actuators: 97"))

        output = CommandOutput()
        #expect(try NeuralBipedCommands.inspect([f.characterURL.path, "--json"], output: output) == 0)
        let json = try #require(try JSONSerialization.jsonObject(with: Data(output.text.utf8)) as? [String: Any])
        #expect(json["kind"] as? String == "character")

        output = CommandOutput()
        #expect(try NeuralBipedCommands.inspect([f.checkpointURL.path], output: output) == 0)
        #expect(output.text.contains("policy.actor.layer0.weight float32") && output.text.contains("policies:"))

        // A run folder.
        let run = f.folder.appendingPathComponent("run")
        let fm = FileManager.default
        try fm.createDirectory(at: RunLayout.url(RunLayout.checkpoints, in: run), withIntermediateDirectories: true)
        try fm.createDirectory(at: RunLayout.url(RunLayout.evaluations, in: run), withIntermediateDirectories: true)
        try fm.copyItem(at: f.checkpointURL, to: RunLayout.url(RunLayout.checkpoints, in: run).appendingPathComponent("best.nbcheckpoint"))
        try FormatsJSON.write(RunStatus(state: .training, progress: 0.25, totalSteps: 1000, updateIndex: 3, elapsedSeconds: 12,
                                        samplesPerSecond: 5000, curriculumStage: "walk"),
                              to: RunLayout.url(RunLayout.status, in: run))
        let record = MetricsRecord(updateIndex: 3, totalSteps: 1000, wallTimeSeconds: 12, meanReturn: 1.5, meanEpisodeLength: 90,
                                   policyLoss: 0, valueLoss: 0, approximateKL: 0.01, clipFraction: 0, entropy: 0,
                                   learningRate: 3e-4, gradientNorm: 1, rewardTerms: [:], collectSamplesPerSecond: 5000,
                                   updateSamplesPerSecond: 9000)
        try (String(decoding: try FormatsJSON.compactEncoder().encode(record), as: UTF8.self) + "\n")
            .write(to: RunLayout.url(RunLayout.metrics, in: run), atomically: true, encoding: .utf8)
        let intervention = InterventionRecord(timeSeconds: 5, updateIndex: 2, signal: "kl-spike", action: "lower-learning-rate",
                                              detail: "KL 0.2")
        try (String(decoding: try FormatsJSON.compactEncoder().encode(intervention), as: UTF8.self) + "\n")
            .write(to: RunLayout.url(RunLayout.interventions, in: run), atomically: true, encoding: .utf8)
        try FormatsJSON.write(EvaluationReport(suite: "locomotion", scenarios: [.init(name: "stand", passed: true, metrics: [:])]),
                              to: RunLayout.url(RunLayout.evaluations, in: run).appendingPathComponent("latest.json"))
        output = CommandOutput()
        #expect(try NeuralBipedCommands.inspect([run.path], output: output) == 0)
        for expected in ["run folder", "state: training", "stage: walk", "kl-spike", "latest.json: passed", "best.nbcheckpoint",
                         "mean return: 1.500"] {
            #expect(output.text.contains(expected), "missing \(expected) in\n\(output.text)")
        }
        // evaluate accepts the run folder and finds its best checkpoint.
        #expect(try NeuralBipedCommands.evaluate(["--policy", run.path, "--character", f.characterURL.path, "--stage", "stand",
                                                  "--episodes", "1"], output: CommandOutput()) == 0)

        // A bundle.
        let bundle = f.folder.appendingPathComponent("bundle")
        _ = try NeuralBipedCommands.export(["--policy", f.checkpointURL.path, "--character", f.characterURL.path,
                                            "--out", bundle.path, "--episodes", "1", "--allow-failing"], output: CommandOutput())
        output = CommandOutput()
        #expect(try NeuralBipedCommands.inspect([bundle.path], output: output) == 0)
        for expected in ["policy bundle", "stable_box", "validation:", "passed: no", "evaluation:"] {
            #expect(output.text.contains(expected), "missing \(expected) in\n\(output.text)")
        }
        #expect(throws: BipedError.self) { try NeuralBipedCommands.inspect([f.folder.appendingPathComponent("nothing").path], output: output) }
        #expect(throws: BipedError.self) { try NeuralBipedCommands.inspect([], output: output) }
    }

    @Test func benchmarkCommandWritesItsReport() throws {
        let f = try Fixture()
        defer { try? FileManager.default.removeItem(at: f.folder) }
        let out = f.folder.appendingPathComponent("bench.json")
        let output = CommandOutput()
        #expect(try NeuralBipedCommands.benchmark(["--character", f.characterURL.path, "--quick", "--counts", "2",
                                                   "--seconds", "0.05", "--out", out.path], output: output) == 0)
        let report = try FormatsJSON.read(BenchmarkReport.self, from: out)
        #expect(report.character == "stable_box" && report.quick)
        #expect(output.text.contains("Recommended:"))
        #expect(throws: BipedError.self) { try NeuralBipedCommands.benchmark(["--counts", "zero"], output: output) }
    }
}
