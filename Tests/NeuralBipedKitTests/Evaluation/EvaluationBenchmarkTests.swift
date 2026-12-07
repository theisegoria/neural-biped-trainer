import Foundation
import Testing
@testable import NeuralBipedKit

@Suite(.serialized) struct EvaluationBenchmarkTests {
    static let gpu = ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1"
    static let neuralEngine = ProcessInfo.processInfo.environment["NBS_ANE_TESTS"] == "1"

    /// CPU stages only: the GPU and Neural Engine stages must say "not measured", never give a number.
    @Test func cpuOnlyReportMarksGatedStagesNotMeasured() async throws {
        let character = try StableBox.character()
        let options = ComputeBenchmark.Options(quick: true, environmentCounts: [2, 4], secondsPerMeasurement: 0.05,
                                               measureGPU: false, measureNeuralEngine: false, hiddenWidths: [32, 32])
        let report = try await ComputeBenchmark(character: character, options: options).run()
        let machine = MachineInfo.current()
        let threads = Set([1, machine.performanceCores, machine.totalCores]).count

        #expect(report.schema == BenchmarkReport.currentSchema)
        #expect(report.machine.performanceCores >= 1 && report.machine.totalCores >= report.machine.performanceCores)
        #expect(report.machine.memoryBytes > 0 && !report.machine.chip.isEmpty)
        #expect(report.physics.count == threads * 2)
        #expect(report.physics.allSatisfy { $0.controlStepsPerSecond > 0 })
        for backend in [InferenceBackend.cpu, .coreMLCPU] {
            let rows = report.inference.filter { $0.backend == backend }
            #expect(rows.count == 2 && rows.allSatisfy { $0.status == .measured && ($0.secondsPerBatch ?? 0) > 0 })
            #expect(rows.allSatisfy { ($0.rebuildSeconds ?? -1) >= 0 })
        }
        for backend in [InferenceBackend.coreMLGPU, .coreMLNeuralEngine] {
            let rows = report.inference.filter { $0.backend == backend }
            #expect(rows.count == 2 && rows.allSatisfy { $0.status == .notMeasured && $0.secondsPerBatch == nil })
            let loops = report.wholeLoop.filter { $0.backend == backend }
            #expect(!loops.isEmpty && loops.allSatisfy { $0.status == .notMeasured && $0.samplesPerSecond == nil })
        }
        #expect(report.update.status == .notMeasured && report.update.secondsPerMinibatch == nil)
        #expect(report.notMeasured.contains { $0.contains("NBS_GPU_TESTS=1") })
        #expect(report.notMeasured.contains { $0.contains("NBS_ANE_TESTS=1") })
        #expect([InferenceBackend.cpu, .coreMLCPU].contains(report.recommended.inferenceBackend))
        #expect(report.recommended.samplesPerSecond > 0)
        #expect(report.recommended.reasoning.contains("not measured"))

        let json = String(decoding: try FormatsJSON.prettyEncoder().encode(report), as: UTF8.self)
        #expect(json.contains("\"not measured\""))
        #expect(try FormatsJSON.decoder().decode(BenchmarkReport.self, from: Data(json.utf8)) == report)
    }

    @Test func recommendationPicksTheFastestWholeLoopWithRebuild() {
        let loops = [
            LoopMeasurement(backend: .cpu, environments: 64, threads: 4, status: .measured, samplesPerSecond: 9000,
                            samplesPerSecondWithRebuild: 8900),
            LoopMeasurement(backend: .coreMLNeuralEngine, environments: 128, threads: 6, status: .measured,
                            samplesPerSecond: 12000, samplesPerSecondWithRebuild: 7000),
            LoopMeasurement(backend: .coreMLGPU, environments: 64, threads: 4, status: .notMeasured),
        ]
        let r = ComputeBenchmark.recommend(loops: loops, physics: [], rolloutSteps: 24)
        #expect(r.inferenceBackend == .cpu && r.environmentCount == 64 && r.threadCount == 4)
        #expect(r.reasoning.contains("Core ML, CPU and GPU: not measured"))
    }

    @Test func hardwarePresetIsStoredAndAppliesOnlyToItsMachine() throws {
        let machine = MachineInfo.current()
        let report = BenchmarkReport(
            machine: machine, character: "box", observationCount: 10, actionCount: 2, hiddenWidths: [32, 32], rolloutSteps: 24,
            quick: true, physics: [], inference: [], wholeLoop: [],
            update: UpdateMeasurement(status: .notMeasured, minibatchRows: 384, note: "skipped"),
            recommended: RecommendedSettings(environmentCount: 64, threadCount: 7, inferenceBackend: .cpu,
                                             samplesPerSecond: 5000, reasoning: "test"),
            notMeasured: ["GPU update"])
        let preset = HardwarePreset(report: report, measuredAt: Date(timeIntervalSince1970: 1_800_000_000))
        #expect(preset.threadCount == 7 && preset.environmentCount == 64 && preset.quick && preset.notMeasured == ["GPU update"])

        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("nbs-preset-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("nested/hardware-preset.json")
        #expect(HardwarePreset.load(from: url, for: machine) == nil, "no file, no preset")
        try preset.write(to: url)
        #expect(HardwarePreset.load(from: url, for: machine) == preset)

        var other = machine
        other.chip = "Some other chip"
        #expect(HardwarePreset.load(from: url, for: other) == nil, "a preset from another chip is ignored")
        try Data("not json".utf8).write(to: url)
        #expect(HardwarePreset.load(from: url, for: machine) == nil, "an unreadable preset is ignored")
    }

    @Test(.enabled(if: gpu)) func gpuStagesMeasureWhenEnabled() async throws {
        let character = try StableBox.character()
        let options = ComputeBenchmark.Options(quick: true, environmentCounts: [16], secondsPerMeasurement: 0.1,
                                               measureGPU: true, measureNeuralEngine: false, hiddenWidths: [64, 64])
        let report = try await ComputeBenchmark(character: character, options: options).run()
        #expect(report.update.status == .measured && (report.update.secondsPerMinibatch ?? 0) > 0)
        #expect(report.inference.contains { $0.backend == .coreMLGPU && $0.status == .measured })
    }

    @Test(.enabled(if: neuralEngine)) func neuralEngineStageMeasuresWhenEnabled() async throws {
        let character = try StableBox.character()
        let options = ComputeBenchmark.Options(quick: true, environmentCounts: [16], secondsPerMeasurement: 0.1,
                                               measureGPU: false, measureNeuralEngine: true, hiddenWidths: [64, 64])
        let report = try await ComputeBenchmark(character: character, options: options).run()
        #expect(report.inference.contains { $0.backend == .coreMLNeuralEngine && $0.status == .measured })
        #expect(report.wholeLoop.contains { $0.backend == .coreMLNeuralEngine && $0.status == .measured })
    }
}
