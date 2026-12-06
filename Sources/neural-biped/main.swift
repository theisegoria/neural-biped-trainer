import Foundation
import NeuralBipedKit

// The command-line tool and training helper. Subcommands arrive with the modules that implement them.
let arguments = CommandLine.arguments.dropFirst()
switch arguments.first {
case "--version", "version":
    print("neural-biped \(NeuralBipedKit.version)")
default:
    print("neural-biped \(NeuralBipedKit.version)\nusage: neural-biped <command>\n  version    Print the version.")
}
