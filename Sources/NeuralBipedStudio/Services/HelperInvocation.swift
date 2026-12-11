import Foundation
import NeuralBipedKit

/// Options for writing a policy bundle.
struct ExportOptions: Codable, Sendable, Equatable {
    enum Batch: String, Codable, Sendable, CaseIterable, Identifiable {
        /// One observation per call: what a game character needs.
        case single
        /// Any batch size: for crowds and server-side inference.
        case flexible
        var id: Self { self }
        var title: String {
            switch self {
            case .single: String(localized: "One character per call")
            case .flexible: String(localized: "Any batch size")
            }
        }
    }

    var precision: CoreMLPolicyExporter.Precision = .float16
    var batch: Batch = .single
    /// Export from the best checkpoint rather than the latest.
    var useBestCheckpoint = true
    var checkpointStem: String?
    var selectedStem: String { checkpointStem ?? (useBestCheckpoint ? "best" : "latest") }
    var requestID: UUID?
    var checkpointSHA256: String?
}

/// A command line for the `neural-biped` helper. All argument spelling lives here, so it changes in one place when
/// the helper's commands change.
enum HelperInvocation: Sendable, Equatable {
    /// Train, or resume, the run in a run folder.
    case train(run: URL, resume: Bool = false)
    /// Run the evaluation suite on a run's best checkpoint.
    case evaluate(run: URL, checkpoint: String? = nil)
    /// Write a policy bundle from a run's checkpoint to `destination`.
    case export(run: URL, destination: URL, options: ExportOptions)

    static func benchmarkArguments(quick: Bool) -> [String] {
        ["benchmark"] + (quick ? ["--quick"] : []) + ["--json", "--save"]
    }

    var run: URL {
        switch self {
        case .train(let run, _), .evaluate(let run, _), .export(let run, _, _): run
        }
    }

    var arguments: [String] {
        switch self {
        case .train(let run, let resume):
            ["train", "--run", run.path, resume ? "--resume" : "--draft"]
        case .evaluate(let run, let checkpoint):
            ["evaluate", "--run", run.path] + (checkpoint.map { ["--checkpoint", $0] } ?? [])
        case .export(let run, let destination, let options):
            ["export", "--run", run.path, "--output", destination.path, "--precision", options.precision.rawValue,
             "--batch", options.batch == .single ? "1" : "flexible",
             "--checkpoint", options.selectedStem]
                + (options.requestID.map { ["--request-id", $0.uuidString] } ?? [])
                + (options.checkpointSHA256.map { ["--checkpoint-sha256", $0] } ?? [])
        }
    }

    var title: String {
        switch self {
        case .train: String(localized: "Training")
        case .evaluate: String(localized: "Evaluation")
        case .export: String(localized: "Export")
        }
    }
}

/// Where the helper is: an explicit override, then next to the app's executable (inside the bundle, or the build
/// products folder when run from SwiftPM or Xcode in development).
enum HelperLocator {
    static let executableName = "neural-biped"

    /// Candidate paths, in the order they are tried.
    static func candidates(override: String?, executable: URL? = Bundle.main.executableURL,
                           environment: [String: String] = ProcessInfo.processInfo.environment) -> [URL] {
        var urls: [URL] = []
        if let override, !override.isEmpty { urls.append(URL(fileURLWithPath: override)) }
        if let env = environment["NBS_HELPER_PATH"], !env.isEmpty { urls.append(URL(fileURLWithPath: env)) }
        if let executable {
            let folder = executable.resolvingSymlinksInPath().deletingLastPathComponent()
            urls.append(folder.appendingPathComponent(executableName))
            urls.append(folder.deletingLastPathComponent().appendingPathComponent("Helpers").appendingPathComponent(executableName))
        }
        return urls
    }

    /// The first candidate that is an executable file.
    static func locate(override: String?, executable: URL? = Bundle.main.executableURL,
                       environment: [String: String] = ProcessInfo.processInfo.environment) -> URL? {
        candidates(override: override, executable: executable, environment: environment)
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }
}
