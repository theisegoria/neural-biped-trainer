import Foundation
import NeuralBipedKit

/// `neural-biped evaluate`. The command is implemented in NeuralBipedKit (`NeuralBipedCommands.evaluate`) so it can be tested.
func evaluateCommand(arguments: [String]) throws -> Int32 {
    try NeuralBipedCommands.evaluate(arguments, output: .standard)
}
