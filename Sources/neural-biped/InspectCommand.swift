import Foundation
import NeuralBipedKit

/// `neural-biped inspect`. The command is implemented in NeuralBipedKit (`NeuralBipedCommands.inspect`) so it can be tested.
func inspectCommand(arguments: [String]) throws -> Int32 {
    try NeuralBipedCommands.inspect(arguments, output: .standard)
}
