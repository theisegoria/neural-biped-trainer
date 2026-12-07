import Foundation
import NeuralBipedKit

/// `neural-biped benchmark`. The command is implemented in NeuralBipedKit (`NeuralBipedCommands.benchmark`) so it can be tested.
func benchmarkCommand(arguments: [String]) throws -> Int32 {
    try NeuralBipedCommands.benchmark(arguments, output: .standard)
}
