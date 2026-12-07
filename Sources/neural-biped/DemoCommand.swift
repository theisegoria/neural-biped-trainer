import Foundation
import NeuralBipedKit

/// `neural-biped demo --out <folder> [--scenario NAME | --library] [--seed N]`: writes demo run data for the app
/// without training anything. With `--scenario`, `<folder>` becomes one run folder; with `--library` (the default),
/// it receives a library of runs in project subfolders.
func demoCommand(arguments: [String]) throws -> Int32 {
    let scenarioNames = DemoScenario.allCases.map(\.rawValue).joined(separator: ", ")
    let help = """
        usage: neural-biped demo --out <folder> [--scenario NAME | --library] [--seed N]

        Writes realistic run folders (status, metrics, interventions, evaluations, log, recording) for every state
        the app shows, without training. The folder must be new or empty.

          --out <folder>     where to write
          --scenario NAME    write one run folder: \(scenarioNames)
          --library          write a library of about ten runs in project subfolders (the default)
          --seed N           seed for the curves and the gait (default 1)
        """
    var out: String?
    var scenario: DemoScenario?
    var library = false
    var seed: UInt64 = 1
    var remaining = arguments[...]
    func value(for option: String) throws -> String {
        guard let next = remaining.popFirst(), !next.hasPrefix("--") else {
            throw BipedError("\(option) needs a value.", recovery: "Run 'neural-biped demo --help' for usage.")
        }
        return next
    }
    while let argument = remaining.popFirst() {
        switch argument {
        case "--help", "-h":
            print(help)
            return 0
        case "--out":
            out = try value(for: argument)
        case "--scenario":
            let name = try value(for: argument)
            guard let match = DemoScenario(rawValue: name) else {
                throw BipedError("Unknown scenario '\(name)'.", recovery: "Choose one of: \(scenarioNames).")
            }
            scenario = match
        case "--library":
            library = true
        case "--seed":
            let text = try value(for: argument)
            guard let parsed = UInt64(text) else {
                throw BipedError("--seed must be a non-negative whole number, not '\(text)'.")
            }
            seed = parsed
        default:
            throw BipedError("Unknown option '\(argument)'.", recovery: "Run 'neural-biped demo --help' for usage.")
        }
    }
    guard let out else { throw BipedError("--out is required.", recovery: "Pass the folder to write, e.g. --out ~/Desktop/demo-runs.") }
    if library, scenario != nil { throw BipedError("Pass either --scenario or --library, not both.") }

    let folder = URL(fileURLWithPath: (out as NSString).expandingTildeInPath, isDirectory: true)
    var isDirectory: ObjCBool = false
    if FileManager.default.fileExists(atPath: folder.path, isDirectory: &isDirectory) {
        guard isDirectory.boolValue else { throw BipedError("\(folder.path) is a file, not a folder.") }
        let contents = try FileManager.default.contentsOfDirectory(atPath: folder.path).filter { !$0.hasPrefix(".") }
        guard contents.isEmpty else {
            throw BipedError("\(folder.path) is not empty.", recovery: "Choose a new or empty folder; demo data never overwrites files.")
        }
    }

    let writer = DemoRunWriter(referenceDate: Date())
    let start = Date()
    let summaries: [DemoRunSummary]
    if let scenario {
        summaries = [try writer.write(DemoRunSpec(name: folder.lastPathComponent, project: "demo", scenario: scenario, seed: seed), to: folder)]
    } else {
        summaries = try DemoLibrary.write(to: folder, seed: seed, writer: writer)
    }
    for s in summaries {
        let path = s.folder.path.hasPrefix(folder.path) ? String(s.folder.path.dropFirst(folder.path.count)) : s.folder.path
        print("\(s.spec.scenario.rawValue.padding(toLength: 11, withPad: " ", startingAt: 0)) \(path.isEmpty ? "." : path)  "
              + "\(s.state.rawValue)/\(s.health.rawValue), \(s.metricsLines) updates, \(s.interventions) interventions, "
              + "\(s.evaluations) evaluations, \(s.recordingFrames) frames")
    }
    print(String(format: "Wrote %d run%@ to %@ in %.1f s.", summaries.count, summaries.count == 1 ? "" : "s", folder.path,
                 Date().timeIntervalSince(start)))
    return 0
}
