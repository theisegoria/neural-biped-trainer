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
        let other = try RunConfiguration.defaults(character: .builtIn(name: "humanoid-minimal", options: [:]))
        try other.write(to: RunLayout.url(RunLayout.configuration, in: folder))
        var expected = run.environment
        expected.referenceStride = nil
        for path in [bundle, archive] {
            let context = try CommandHelpers.policyContext(arguments(path))
            #expect(context.run == nil)
            #expect(context.suite == EvaluationSuite.naturalLocomotionName)
            #expect(context.character.description == character.description)
            #expect(context.character.simulation == run.simulation)
            #expect(context.character.environment == expected)
            #expect(context.loaded.policy == policy)
            #expect(try EvaluationTesting.sizes(context.character).observations == policy.observationCount)
        }
        let output = CommandOutput()
        _ = try NeuralBipedCommands.evaluate(["--policy", archive.path, "--stage", "stand", "--episodes", "1"],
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

    @Test func clocklessExportsKeepTheOriginalSchemaAndDefaults() throws {
        let (manifest, policy) = try makeManifest(for: StableBox.character())
        let bytes = try FormatsJSON.compactEncoder().encode(manifest)
        #expect(!String(decoding: bytes, as: UTF8.self).contains("clockEvaluation"))
        let legacy = try FormatsJSON.decoder().decode(PolicyManifest.self, from: bytes)
        #expect(legacy == manifest)
        try legacy.check(against: policy)
    }
}
