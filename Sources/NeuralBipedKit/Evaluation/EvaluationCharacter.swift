import CMuJoCo
import Foundation

/// A character as evaluation and benchmarking see it: its description, the world it is simulated in, the
/// environment configuration its policy was trained with, and the roles the environment needs, derived once.
///
/// Every scale the evaluation suite uses (speeds, tolerances, push sizes, added mass) comes from here, so a larger or
/// heavier character is judged by proportionate standards rather than humanoid constants.
public struct EvaluationCharacter: Sendable {
    public let description: CharacterDescription
    public let simulation: SimulationOptions
    /// The training configuration. Evaluation keeps its control rate, action scale, termination and command ranges
    /// and removes everything random or helpful (`withoutPerturbations()`), then applies each scenario's overrides.
    public let environment: BipedEnvironmentConfiguration
    /// The environment roles, from `CharacterRoles(character:)` (the same roles training uses) unless given.
    public let roles: CharacterRoles
    /// The compiled MJCF.
    public let mjcf: String
    let terrainMJCF: String?

    /// Builds the MJCF and derives the roles.
    /// - Parameter roles: overrides the derived roles, for a policy trained with a different root body or axes.
    public init(_ description: CharacterDescription, simulation: SimulationOptions = SimulationOptions(),
                environment: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration(),
                roles: CharacterRoles? = nil) throws {
        self.description = description
        self.simulation = simulation
        self.environment = environment
        mjcf = try MJCFBuilder(options: simulation).build(description)
        terrainMJCF = environment.terrain == nil ? nil : try MJCFBuilder(options: environment.world(simulation)).build(description)
        if let roles {
            self.roles = roles
        } else {
            self.roles = try CharacterRoles(character: description)
        }
    }

    public var name: String { description.name }
    /// Height of the root above flat ground when standing, metres.
    public var nominalHeight: Double { description.roles.standingRootHeight }
    public var totalMass: Double { description.totalMass }
    /// Gravitational acceleration magnitude, m/s².
    public var gravity: Double {
        let g = (simulation.gravity * simulation.gravity).sum().squareRoot()
        return g > 0 ? g : 9.81
    }

    /// The character's natural speed, `sqrt(g h)` (the speed at Froude number 1). Velocity tolerances and push sizes
    /// are fractions of it.
    public var speedScale: Double { (gravity * nominalHeight).squareRoot() }

    /// A fresh compiled model.
    public func makeModel() throws -> MuJoCoModel { try MuJoCoModel(xml: terrainMJCF ?? mjcf) }
}

/// Characters known by name, and character files. The command-line tool resolves `--character` through this.
public enum EvaluationCharacters {
    /// A built-in name, or a path to a `CharacterDescription` JSON file (simulated with default options).
    public static func resolve(_ nameOrPath: String,
                               environment: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration()) throws
        -> EvaluationCharacter {
        if let builtIn = CharacterRegistry.named(nameOrPath) {
            return try EvaluationCharacter(builtIn.make([:]), simulation: builtIn.simulation, environment: environment)
        }
        let url = URL(fileURLWithPath: (nameOrPath as NSString).expandingTildeInPath)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw BipedError("No character named '\(nameOrPath)', and no file at that path.",
                             recovery: "Use one of: \(CharacterRegistry.names.joined(separator: ", ")), or the path to a character JSON file.")
        }
        let description: CharacterDescription
        do {
            description = try JSONDecoder().decode(CharacterDescription.self, from: Data(contentsOf: url))
        } catch let error as BipedError {
            throw error
        } catch {
            throw BipedError("Could not read the character file \(url.lastPathComponent): \(error.localizedDescription)",
                             recovery: "Check that it is a CharacterDescription JSON document.")
        }
        return try EvaluationCharacter(description, environment: environment)
    }
}
