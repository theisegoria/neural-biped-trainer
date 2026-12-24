import Foundation

/// A character the kit can build by name.
public struct BuiltInCharacter: Sendable {
    public var name: String
    public var summary: String
    /// The simulation options the character was designed and tested with.
    public var simulation: SimulationOptions
    /// Builds the description from the character's options (an unknown option is an error).
    public var make: @Sendable ([String: Double]) throws -> CharacterDescription

    public init(name: String, summary: String, simulation: SimulationOptions = SimulationOptions(),
                make: @escaping @Sendable ([String: Double]) throws -> CharacterDescription) {
        self.name = name
        self.summary = summary
        self.simulation = simulation
        self.make = make
    }

    /// Throws if `options` is not empty, for characters that take none.
    public static func requireNoOptions(_ options: [String: Double], character: String) throws {
        guard options.isEmpty else {
            throw BipedError("The character \"\(character)\" takes no options (got \(options.keys.sorted().joined(separator: ", "))).")
        }
    }
}

/// The built-in characters, shared by training, evaluation and the command-line tool. The first is the default.
public enum CharacterRegistry {
    public static let builtIns: [BuiltInCharacter] = [
        humanoid("humanoid", "The standard humanoid: 37 hinges, two-part spine, toes, mitten hands.", .standard),
        humanoid("humanoid-realistic", "The standard humanoid with a rolling foot, shoe contact, self-collision and "
                 + "physiological joints, simulated at 240 Hz.", .realistic, simulation: .realistic),
        humanoid("humanoid-minimal", "The smallest humanoid: 32 hinges, one-part spine, no toes.", .minimal),
        humanoid("humanoid-fingered", "The humanoid with articulated fingers: 77 hinges.", .fingered),
        humanoid("humanoid-heavy", "A heavy, long-armed build: 1.80 m, 105 kg, 37 hinges.", .heavyLongArmed),
        BuiltInCharacter(name: "reference-humanoid",
                         summary: "The original Python model, defects included (97 hinges). For comparison only.",
                         simulation: .reference) { options in
            try BuiltInCharacter.requireNoOptions(options, character: "reference-humanoid")
            return try CharacterDescription.canonicalHumanoid()
        },
    ]

    /// The default character's name.
    public static var defaultName: String { builtIns.first?.name ?? "humanoid" }

    /// Every built-in name, in registry order.
    public static var names: [String] { builtIns.map(\.name) }

    /// Physical humanoids supported by the motion importer. The legacy comparison model has a separate rig.
    public static var nativeNames: [String] { names.filter { $0 != "reference-humanoid" } }

    /// The built-in character with this name, if there is one.
    public static func named(_ name: String) -> BuiltInCharacter? { builtIns.first { $0.name == name } }

    private static func humanoid(_ name: String, _ summary: String, _ options: HumanoidOptions,
                                 simulation: SimulationOptions = SimulationOptions()) -> BuiltInCharacter {
        BuiltInCharacter(name: name, summary: summary, simulation: simulation) { given in
            try BuiltInCharacter.requireNoOptions(given, character: name)
            return try CharacterDescription.humanoid(options)
        }
    }
}
