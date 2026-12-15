import Foundation
import NeuralBipedKit

// The command-line tool and training helper. Each command lives in its own file and has the signature
// `(arguments: [String]) throws -> Int32`, returning the exit status.
let commands: [(name: String, summary: String, run: ([String]) throws -> Int32)] = [
    ("reference", "Map Motion .nbref to a humanoid replay folder.", { arguments in
        guard arguments.count == 3, arguments[1] == "--out" else {
            throw BipedError("Usage: neural-biped reference take.nbref --out new-folder")
        }
        let count = try ReferencePlayback.write(source:URL(fileURLWithPath:arguments[0]),folder:URL(fileURLWithPath:arguments[2]))
        print("Mapped \(count) frames at 60 Hz for kinematic replay.")
        return 0
    }),
    ("train", "Train a policy in a run folder, or resume one.", trainCommand),
    ("evaluate", "Run the evaluation suite on a checkpoint or an exported policy.", evaluateCommand),
    ("export", "Write a policy bundle (Core ML, ONNX) from a checkpoint.", exportCommand),
    ("benchmark", "Measure this Mac: physics, inference on CPU, GPU and Neural Engine, updates.", benchmarkCommand),
    ("inspect", "Describe a character, a run folder, a checkpoint or a policy bundle.", inspectCommand),
    ("demo", "Write demo run folders for every state the app shows, without training.", demoCommand),
]

@MainActor func usage() -> String {
    let width = commands.map(\.name.count).max() ?? 0
    return (["neural-biped \(NeuralBipedKit.version)", "usage: neural-biped <command> [options]", ""]
        + commands.map { "  \($0.name.padding(toLength: width + 2, withPad: " ", startingAt: 0))\($0.summary)" }
        + ["  version".padding(toLength: width + 4, withPad: " ", startingAt: 0) + "Print the version."]).joined(separator: "\n")
}

let arguments = Array(CommandLine.arguments.dropFirst())
guard let name = arguments.first else { print(usage()); exit(0) }
if name == "version" || name == "--version" { print("neural-biped \(NeuralBipedKit.version)"); exit(0) }
guard let command = commands.first(where: { $0.name == name }) else {
    try? FileHandle.standardError.write(contentsOf: Data("neural-biped: unknown command '\(name)'\n\(usage())\n".utf8))
    exit(64)
}
do {
    exit(try command.run(Array(arguments.dropFirst())))
} catch {
    try? FileHandle.standardError.write(contentsOf: Data("neural-biped \(name): \(error)\n".utf8))
    exit(name == "evaluate" || name == "export" ? 64 : 1)
}
