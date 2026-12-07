import Foundation
import NeuralBipedKit

/// `neural-biped export`. The command is implemented in NeuralBipedKit (`NeuralBipedCommands.export`) so it can be tested.
func exportCommand(arguments: [String]) throws -> Int32 {
    try NeuralBipedCommands.export(arguments, output: .standard)
}
