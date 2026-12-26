import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct GaitClockExportTests {
    private func makeManifest(for character: EvaluationCharacter) throws -> (PolicyManifest, PolicySnapshot) {
        let policy = try EvaluationTesting.constantPolicy(character)
        let loaded = LoadedPolicy(policy: policy, source: .checkpoint, url: URL(filePath: "latest.nbcheckpoint"),
                                  prefix: "policy", manifest: nil)
        let manifest = try NeuralBipedCommands.manifest(for: loaded, character: character, precision: .float32,
                                                        batch: .fixed(1))
        return (manifest, policy)
    }

    private func arguments(_ policy: URL, _ extra: [String] = []) throws -> CommandArguments {
        try CommandArguments(["--policy", policy.path] + extra, command: "evaluate",
                             options: ["policy", "character", "environment"], flags: [])
    }

    @Test func standaloneClockedPolicyRetainsItsPhysicsWithoutBorrowingAnotherRun() throws {
        let folder = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let source = CharacterSource.builtIn(name: "humanoid", options: [:])
        var run = try RunConfiguration.defaults(character: source, environmentCount: 4, threadCount: 1, gaitClock: .init())
        run.simulation.timestep = 0.004
        run.environment.controlDecimation = 4
        run.environment.gaitClock?.randomizePhaseAtReset = false
        run.environment.actionScale = 0.23
        let sample = ["angles": [0.3, 0, -0.3, 0], "speeds": [0.1, 0, 0, 0]]
        let data = try JSONEncoder().encode(["samples": Array(repeating: sample, count: 16)])
        run.environment.referenceStride = try JSONDecoder().decode(ReferenceStride.self, from: data)
        let character = try EvaluationCharacter(source.load(relativeTo: nil), simulation: run.simulation,
                                                environment: run.environment)
        let (exported, policy) = try makeManifest(for: character)
        var manifest = exported
        manifest.provenance["evaluationSuite"] = EvaluationSuite.naturalLocomotionName
        let clock = try #require(manifest.clockEvaluation)
        #expect(clock.builtIn == "humanoid")
        #expect(clock.environment.referenceStride == nil)
        #expect(clock.environment.assistStrength == 0)
        #expect(manifest.observationLayout.last?.name == "gaitClock")
        #expect(manifest.observationLayout.last?.count == 4)
        let bundle = folder.appendingPathComponent("Export")
        try PolicyBundle.write(policy, manifest: manifest, to: bundle)
        let archive = folder.appendingPathComponent("Only.nbpolicy")
        try FileManager.default.copyItem(at: bundle.appendingPathComponent(PolicyBundle.archiveName), to: archive)
        let uppercase = folder.appendingPathComponent("Walk.NBPOLICY")
        let renamed = folder.appendingPathComponent("Copied.bin")
        for copy in [uppercase, renamed] { try FileManager.default.copyItem(at: archive, to: copy) }
        let other = try RunConfiguration.defaults(character: .builtIn(name: "humanoid-minimal", options: [:]))
        try other.write(to: RunLayout.url(RunLayout.configuration, in: folder))
        var expected = run.environment
        expected.referenceStride = nil
        for path in [bundle, archive, uppercase, renamed] {
            let context = try CommandHelpers.policyContext(arguments(path))
            #expect(context.run == nil)
            if path != bundle { #expect(context.loaded.source == .policyArchive) }
            #expect(context.suite == EvaluationSuite.naturalLocomotionName)
            #expect(context.character.description == character.description)
            #expect(context.character.simulation == run.simulation)
            #expect(context.character.environment == expected)
            #expect(context.loaded.policy == policy)
            #expect(try EvaluationTesting.sizes(context.character).observations == policy.observationCount)
        }
        // Matching tensor shapes would let the wrong run proceed all the way
        // through evaluation and replace its latest report.
        var compatible = try RunConfiguration.defaults(character: source, environmentCount: 4, threadCount: 1, gaitClock: .init())
        compatible.environment.actionScale = 0.37
        try compatible.write(to: RunLayout.url(RunLayout.configuration, in: folder))
        let output = CommandOutput()
        _ = try NeuralBipedCommands.evaluate(["--policy", renamed.path, "--stage", "stand", "--episodes", "1"],
                                              output: output)
        #expect(output.text.contains("stage stand"))
        #expect(!FileManager.default.fileExists(atPath: RunLayout.url(RunLayout.evaluations, in: folder).path))
        let override = folder.appendingPathComponent("override.json")
        expected.actionScale = 0.19
        try FormatsJSON.write(expected, to: override)
        let selected = try CommandHelpers.policyContext(arguments(archive, ["--environment", override.path,
                                                                          "--character", "humanoid"]))
        #expect(selected.character.environment == expected)
        #expect(selected.character.simulation == run.simulation)
    }

    @Test func malformedStandalonePoliciesNeverFallBackToCheckpointWeights() throws {
        let root = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: root) }
        let (manifest, policy) = try makeManifest(for: StableBox.character())
        var archive = try TensorArchive(header: manifest)
        try archive.store(policy, prefix: "copy.policy")
        let file = root.appendingPathComponent("renamed.bin")
        try archive.write(to: file)
        let loaded = try PolicyLoader.load(file)
        #expect(loaded.source == .policyArchive && loaded.manifest == manifest && loaded.prefix == "copy.policy")

        let checkpoints = RunLayout.url(RunLayout.checkpoints, in: root)
        try FileManager.default.createDirectory(at: checkpoints, withIntermediateDirectories: true)
        try archive.write(to: checkpoints.appendingPathComponent("best.nbcheckpoint"))
        #expect(throws: BipedError.self) { try PolicyLoader.load(root) }

        var inconsistent = manifest
        inconsistent.actionNames.removeLast()
        try archive.setHeader(inconsistent)
        try archive.write(to: file)
        #expect(throws: BipedError.self) { try PolicyLoader.load(file) }
        for schema in [PolicyManifest.currentSchema, "neural-biped-policy/999"] {
            try archive.setHeader(["schema": schema])
            try archive.write(to: file)
            #expect(throws: BipedError.self) { try PolicyLoader.load(file) }
        }
        // A checkpoint-like header cannot bypass the manifest requirement by
        // omitting its schema when the file itself declares a policy export.
        try archive.setHeader(["kind": "custom"])
        for name in ["missing.nbpolicy", "missing.NBPOLICY"] {
            let url = root.appendingPathComponent(name)
            try archive.write(to: url)
            #expect(throws: BipedError.self) { try PolicyLoader.load(url) }
        }
        try archive.write(to: file)
        #expect(try PolicyLoader.load(file).source == .checkpoint)
    }

    @Test func clockMetadataRequiresAConsistentLayoutAndNoAssist() throws {
        let character = try StableBox.character(environment: .natural(gaitClock: true, muscleActuation: false))
        let (manifest, policy) = try makeManifest(for: character)
        try manifest.check(against: policy)
        let clock = try #require(manifest.clockEvaluation)
        #expect(clock.builtIn == nil)
        var invalid = manifest
        invalid.observationLayout[invalid.observationLayout.count - 1].count -= 1
        #expect(throws: BipedError.self) { try invalid.check(against: policy) }
        invalid = manifest
        var settings = clock.environment
        settings.assistStrength = 0.5
        invalid.clockEvaluation = .init(builtIn: nil, simulation: clock.simulation, environment: settings)
        #expect(throws: BipedError.self) { try invalid.check(against: policy) }
    }

    @Test(arguments: CharacterRegistry.nativeNames)
    func portableUnclockedBundleHonoursIdentity(_ name: String) throws {
        let root = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: root) }
        var config = try RunConfiguration.defaults(character: .builtIn(name: name, options: [:]))
        config.environment.actionScale = 0.193
        config.environment.assistStrength = 0.3
        let body = try EvaluationCharacters.resolve(name, environment: config.environment)
        let (manifest, policy) = try makeManifest(for: body)
        let url = root.appendingPathComponent("Copied")
        try PolicyBundle.write(policy, manifest: manifest, to: url)
        let unrelated = try RunConfiguration.defaults(character: .builtIn(name: "humanoid-minimal", options: [:]))
        try unrelated.write(to: RunLayout.url(RunLayout.configuration, in: root))
        for file in [url, url.appendingPathComponent(PolicyBundle.archiveName)] {
            let actual = try CommandHelpers.policyContext(arguments(file))
            #expect(actual.run == nil)
            #expect(actual.character.description == body.description)
            #expect(actual.character.simulation == body.simulation)
            #expect(actual.character.environment.actionScale == 0.193)
            #expect(actual.character.environment.assistStrength == 0)
            let wrong = name == "humanoid" ? "humanoid-heavy" : "humanoid"
            #expect(throws: BipedError.self) { try CommandHelpers.policyContext(arguments(file, ["--character", wrong])) }
        }
        var changed = manifest
        changed.actionNames.swapAt(0, 1)
        let reordered = root.appendingPathComponent("Reordered")
        try PolicyBundle.write(policy, manifest: changed, to: reordered)
        #expect(throws: BipedError.self) { try CommandHelpers.policyContext(arguments(reordered)) }
        changed = manifest
        changed.evaluation = nil
        let legacy = root.appendingPathComponent("Legacy")
        try PolicyBundle.write(policy, manifest: changed, to: legacy)
        let recovered = try CommandHelpers.policyContext(arguments(legacy))
        #expect(recovered.run == nil)
        #expect(recovered.character.description == body.description)
    }

    @Test func clocklessExportsKeepTheOriginalSchemaAndDefaults() throws {
        let (manifest, policy) = try makeManifest(for: StableBox.character())
        let bytes = try FormatsJSON.compactEncoder().encode(manifest)
        #expect(!String(decoding: bytes, as: UTF8.self).contains("clockEvaluation"))
        let legacy = try FormatsJSON.decoder().decode(PolicyManifest.self, from: bytes)
        #expect(legacy == manifest)
        try legacy.check(against: policy)
    }
}

extension GaitClockExportTests {
    @Test func fingeredFloat16RetainsWideSensorInputs() async throws {
        let name = "humanoid-fingered"
        let setup = try RunConfiguration.defaults(character: .builtIn(name: name, options: [:]),
                                                  gaitClock: .init(), terrainSensing: .init())
        let policy = FormatsTestSupport.policy(observations: setup.ppo.network.observationCount,
                                               hidden: [64,64], actions: setup.ppo.network.actionCount,
                                               activation: .elu, seed: 888)
        let character = try EvaluationCharacters.resolve(name, environment: setup.environment)
        let loaded = LoadedPolicy(policy: policy, source: .checkpoint, url: URL(filePath: "fixture.nbcheckpoint"),
                                  prefix: "policy", manifest: nil)
        let manifest = try NeuralBipedCommands.manifest(for: loaded, character: character, precision: .float16,
                                                        batch: .enumerated([1,8]))
        let folder = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let bundle = try PolicyBundle.write(policy, manifest: manifest, to: folder.appendingPathComponent("half"))
        let measured = try await bundle.validate(computeUnits: .cpuOnly)
        print("Fingered half-precision maximum error \(measured.coreMLMaxAbsoluteError)")
        #expect(measured.passed && measured.tolerance == 0.02)
    }

    /// Seeded, untrained weights exercise the full sensor input, unlike a constant
    /// policy. The optional destination is for external runtime parity checks.
    @Test(arguments: CharacterRegistry.nativeNames)
    func sensorBundleInAStandaloneFolder(_ name: String) throws {
        let source = CharacterSource.builtIn(name: name, options: [:])
        var config = try RunConfiguration.defaults(character: source, gaitClock: .init(), terrainSensing: .init())
        config.environment.trainingCourseSeed = 42
        let character = try EvaluationCharacter(source.load(relativeTo: nil), simulation: config.simulation,
                                                environment: config.environment)
        let policy = FormatsTestSupport.policy(observations: config.ppo.network.observationCount, hidden: [64,64],
                                               actions: config.ppo.network.actionCount, activation: .elu, seed: 888)
        let loaded = LoadedPolicy(policy: policy, source: .checkpoint, url: URL(filePath: "untrained.nbcheckpoint"),
                                  prefix: "sensor-fixture", manifest: nil)
        var manifest = try NeuralBipedCommands.manifest(for: loaded, character: character,
                                                        precision: .float32, batch: .fixed(1))
        manifest.provenance["fixture"] = "Random weights, seed 888. Input/output verification only."
        let temp = try EvaluationTesting.temporaryFolder()
        defer { try? FileManager.default.removeItem(at: temp) }
        let target = ProcessInfo.processInfo.environment["NBS_SENSOR_FIXTURES"].map { URL(fileURLWithPath: $0) } ?? temp
        let bundle = target.appendingPathComponent(name)
        try PolicyBundle.write(policy, manifest: manifest, to: bundle)
        let actual = try CommandHelpers.policyContext(arguments(bundle.appendingPathComponent(PolicyBundle.archiveName)))
        #expect(actual.run == nil)
        #expect(actual.character.description == character.description)
        #expect(actual.character.environment.trainingCourseSeed == nil)
        #expect(actual.character.environment.terrainSensing?.version == 1)
        #expect(manifest.observationLayout.last?.name == "terrainHeights")
        #expect(manifest.observationLayout.last?.count == 35)
        let layout = try #require((101...200).first {
            BipedEnvironmentConfiguration.Terrain.course(.stairsUp, seed: UInt64($0)).entryX == 0.8
        })
        try String(layout).write(to: target.appendingPathComponent(name + ".layout"), atomically: true, encoding: .utf8)
    }
}
