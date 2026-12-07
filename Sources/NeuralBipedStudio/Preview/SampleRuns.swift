import Foundation
import NeuralBipedKit
import SwiftUI

/// Writes realistic run folders, as the training helper would: for previews, offscreen renders and tests. The
/// curves are deterministic functions of the update index.
enum SampleRuns {
    static let rewardTerms = ["alive", "energy", "feet_air_time", "forward_velocity", "upright"]

    static func metrics(_ i: Int, samplesPerUpdate: Int = 2048) -> MetricsRecord {
        let x = Double(i)
        let progress = 1 - exp(-x / 400)
        let wobble = sin(x / 7) * 0.04
        return MetricsRecord(
            updateIndex: i, totalSteps: (i + 1) * samplesPerUpdate, wallTimeSeconds: x * 0.8,
            meanReturn: 40 + 360 * progress + 20 * wobble * 10, meanEpisodeLength: 60 + 900 * progress + 30 * wobble,
            policyLoss: -0.02 + 0.01 * sin(x / 13), valueLoss: 8 * exp(-x / 300) + 0.4 + wobble,
            approximateKL: 0.008 + 0.004 * abs(sin(x / 17)), clipFraction: 0.12, entropy: 1.4 - 0.6 * progress,
            learningRate: 3e-4 * (0.6 + 0.4 * cos(x / 90)), gradientNorm: 0.8,
            rewardTerms: ["alive": 0.2, "energy": -0.05 - 0.02 * progress, "feet_air_time": 0.1 * progress,
                          "forward_velocity": 1.2 * progress, "upright": 0.4 + 0.1 * progress],
            collectSamplesPerSecond: 12_000 + 600 * sin(x / 40), updateSamplesPerSecond: 40_000)
    }

    static let interventions: [InterventionRecord] = [
        InterventionRecord(timeSeconds: 1_830, updateIndex: 412, signal: "kl-spike", action: "lower-learning-rate",
                           detail: "KL 0.051 against a bound of 0.03; learning rate 3e-4 → 1.5e-4."),
        InterventionRecord(timeSeconds: 4_210, updateIndex: 960, signal: "non-finite-loss", action: "rollback",
                           detail: "Value loss became NaN; restored the checkpoint from update 940 with a fresh optimiser."),
    ]

    static func evaluation(passed: Bool, robustness: Bool = false) -> EvaluationReport {
        if robustness {
            return EvaluationReport(suite: "robustness-v1", scenarios: [
                .init(name: "push-100N", passed: true, metrics: ["survival": 0.96]),
                .init(name: "low-friction", passed: passed, metrics: ["survival": passed ? 0.91 : 0.62]),
                .init(name: "observation-noise", passed: true, metrics: ["survival": 0.99, "velocity_error": 0.08]),
            ])
        }
        return EvaluationReport(suite: "nominal-v1", scenarios: [
            .init(name: "walk-forward", passed: true, metrics: ["survival": 1.0, "velocity_error": 0.06, "energy": 212]),
            .init(name: "turn-left", passed: passed, metrics: ["survival": passed ? 0.98 : 0.74, "heading_error": 0.11]),
            .init(name: "stand-still", passed: true, metrics: ["survival": 1.0, "drift": 0.02]),
        ])
    }

    /// Writes a run folder with `updates` metrics lines and the given state.
    @discardableResult
    static func writeRun(at run: URL, state: RunStatus.State, updates: Int, health: RunStatus.Health = .healthy,
                         withInterventions: Bool = false, evaluations: Int = 0, settings: StudioRunSettings = StudioRunSettings()) throws -> URL {
        let fm = FileManager.default
        try fm.createDirectory(at: run, withIntermediateDirectories: true)
        try RunConfigurationMapping.write(settings, to: run)
        guard state != .preparing || updates > 0 else { return run }
        // Rewriting a run replaces its logs rather than appending to them.
        try? fm.removeItem(at: RunLayout.url(RunLayout.metrics, in: run))
        try? fm.removeItem(at: RunLayout.url(RunLayout.interventions, in: run))
        let log = try MetricsLog<MetricsRecord>(url: RunLayout.url(RunLayout.metrics, in: run))
        for i in 0..<updates { try log.append(metrics(i)) }
        if withInterventions {
            let interventionLog = try MetricsLog<InterventionRecord>(url: RunLayout.url(RunLayout.interventions, in: run))
            for record in interventions where record.updateIndex < updates { try interventionLog.append(record) }
        }
        if evaluations > 0 {
            let folder = RunLayout.url(RunLayout.evaluations, in: run)
            try fm.createDirectory(at: folder, withIntermediateDirectories: true)
            for e in 0..<evaluations {
                let index = (e + 1) * max(updates / evaluations, 1)
                try FormatsJSON.write(evaluation(passed: e == evaluations - 1), to: folder.appendingPathComponent("\(index).json"))
            }
            try FormatsJSON.write(evaluation(passed: evaluations > 1, robustness: true), to: folder.appendingPathComponent("robustness-\(updates).json"))
            let checkpoints = RunLayout.url(RunLayout.checkpoints, in: run)
            try fm.createDirectory(at: checkpoints, withIntermediateDirectories: true)
            try Data([0]).write(to: checkpoints.appendingPathComponent("best.nbcheckpoint"))
        }
        let total = settings.budget.totalSteps
        let steps = updates * 2048
        try FormatsJSON.write(RunStatus(
            state: state, progress: min(Double(steps) / Double(total), state == .finished ? 1 : 0.99), totalSteps: steps,
            updateIndex: updates, elapsedSeconds: Double(updates) * 0.8, samplesPerSecond: 12_400,
            curriculumStage: updates > 500 ? "assist 20%" : "assist 80%",
            latestEvaluationScore: evaluations > 0 ? 0.67 : nil, bestEvaluationScore: evaluations > 0 ? (state == .finished ? 1 : 0.67) : nil,
            health: health, message: state == .failed ? "Physics became unstable in 12 of 64 environments." : nil),
            to: RunLayout.url(RunLayout.status, in: run))
        return run
    }

    /// A library with two projects and runs in every interesting state.
    static func writeLibrary(at root: URL) throws {
        let walking = root.appendingPathComponent("Walking", isDirectory: true)
        let turning = root.appendingPathComponent("Turning", isDirectory: true)
        try ProjectDocument(name: "Walking").write(to: walking)
        try ProjectDocument(name: "Turning").write(to: turning)
        try writeRun(at: walking.appendingPathComponent("2026-12-07 09.12.40"), state: .finished, updates: 1_400, evaluations: 6)
        try writeRun(at: walking.appendingPathComponent("2026-12-07 13.05.02"), state: .training, updates: 1_100, health: .recovering,
                     withInterventions: true, evaluations: 3)
        try writeRun(at: walking.appendingPathComponent("2026-12-07 15.40.18"), state: .preparing, updates: 0)
        try writeRun(at: turning.appendingPathComponent("2026-12-06 18.22.51"), state: .failed, updates: 300, health: .failing)
        try writeRun(at: turning.appendingPathComponent("2026-12-06 21.03.09"), state: .stopped, updates: 650, evaluations: 2)
    }

    /// A small recording: a header with a few capsules and frames of them swaying.
    static func recording(frames: Int = 120) -> Recording {
        let header = FrameHeader(bodyNames: ["pelvis", "thigh_l", "thigh_r"], rewardTermNames: rewardTerms, commandCount: 3,
                                 shapes: (0..<3).map { FrameHeader.Shape(bodyIndex: $0, kind: .capsule, size: SIMD3(0.06, 0.2, 0)) })
        let packets = (0..<frames).map { i in
            let t = Double(i) / 60
            return FramePacket(step: UInt64(i), time: t, centerOfMass: SIMD3(Float(t) * 0.8, 0, 0.9),
                               bodyPositions: [Float(t) * 0.8, 0, 1, Float(t) * 0.8, 0.1, 0.6, Float(t) * 0.8, -0.1, 0.6],
                               bodyOrientations: Array(repeating: [1, 0, 0, 0], count: 3).flatMap { $0 },
                               contacts: [], command: [0.8, 0, 0], rewardTerms: [0.2, -0.05, 0.1, 1.0, 0.45])
        }
        return Recording(segments: [Recording.Segment(header: header, frames: packets)])
    }
}

/// A `StudioModel` over a sample library in a temporary folder, for previews.
@MainActor enum PreviewStudio {
    static func make(select runName: String? = "2026-12-07 13.05.02") -> StudioModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("NBSPreview-\(UUID().uuidString)", isDirectory: true)
        try? SampleRuns.writeLibrary(at: root)
        let defaults = UserDefaults(suiteName: "NBSPreview-\(UUID().uuidString)") ?? .standard
        let studio = StudioModel(library: RunLibrary(root: root, watch: false), settings: AppSettings(defaults: defaults),
                                 queue: TrainingQueue(), helper: HelperClient(executable: { nil }))
        Task {
            await studio.library.rescan()
            if let runName, let run = studio.library.runs.first(where: { $0.name == runName }) { studio.selection = [.run(run.id)] }
        }
        return studio
    }
}

#Preview("Main window") {
    ContentView().environment(PreviewStudio.make()).frame(width: 1280, height: 800)
}

#Preview("Welcome") {
    WelcomeView().environment(PreviewStudio.make(select: nil)).frame(width: 1000, height: 760)
}

#Preview("Training tab") {
    TrainingTab().environment(PreviewStudio.make()).frame(width: 360, height: 900)
}

#Preview("Setup tab, draft") {
    SetupTab().environment(PreviewStudio.make(select: "2026-12-07 15.40.18")).frame(width: 360, height: 900)
}

#Preview("Evaluation tab") {
    EvaluationTab().environment(PreviewStudio.make(select: "2026-12-07 09.12.40")).frame(width: 360, height: 800)
}

#Preview("Queue") {
    QueueWindow().environment(PreviewStudio.make()).frame(width: 720, height: 480)
}
