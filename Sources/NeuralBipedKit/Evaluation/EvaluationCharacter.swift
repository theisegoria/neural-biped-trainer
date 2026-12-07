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
    /// The environment roles, derived from `description.roles` and the compiled default pose unless given.
    public let roles: CharacterRoles
    /// The compiled MJCF.
    public let mjcf: String

    /// Builds the MJCF and derives the roles.
    /// - Parameter roles: overrides the derived roles, for a policy trained with a different root body or axes.
    public init(_ description: CharacterDescription, simulation: SimulationOptions = SimulationOptions(),
                environment: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration(),
                roles: CharacterRoles? = nil) throws {
        self.description = description
        self.simulation = simulation
        self.environment = environment
        mjcf = try MJCFBuilder(options: simulation).build(description)
        if let roles {
            self.roles = roles
        } else {
            self.roles = try Self.deriveRoles(description, model: try MuJoCoModel(xml: mjcf))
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
    public func makeModel() throws -> MuJoCoModel { try MuJoCoModel(xml: mjcf) }

    /// The environment roles from a description: the up reference body is the root the observation, rewards and
    /// termination use (it measures uprightness); its up axis is the description's; its forward axis is
    /// `lateral × up` in the world at the default pose, flipped if the feet's contact geoms lie behind the feet,
    /// and expressed in that body's frame.
    static func deriveRoles(_ description: CharacterDescription, model: MuJoCoModel) throws -> CharacterRoles {
        let data = try MuJoCoData(model: model)
        data.reset()
        data.forward()
        let d = data.pointer.pointee
        let rootBody = description.roles.up.body
        let rootID = try model.requireID(of: .body, named: rootBody)
        let r = d.xmat + 9 * rootID
        // Rows of the root's rotation (local to world); world-to-local is the transpose.
        let rows = [SIMD3(r[0], r[1], r[2]), SIMD3(r[3], r[4], r[5]), SIMD3(r[6], r[7], r[8])]
        func toLocal(_ w: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(rows[0].x * w.x + rows[1].x * w.y + rows[2].x * w.z,
                  rows[0].y * w.x + rows[1].y * w.y + rows[2].y * w.z,
                  rows[0].z * w.x + rows[1].z * w.y + rows[2].z * w.z)
        }
        let up = SIMD3<Double>(0, 0, 1)
        let lateral = CharacterGeometry.normalized(description.roles.mirror.lateralAxis)
        var forward = CharacterGeometry.normalized(CharacterGeometry.cross(lateral, up))
        if (forward * forward).sum() < 0.5 { forward = SIMD3(1, 0, 0) }
        // Feet point forward: the mean offset of each foot's contact geoms from the foot's origin decides the sign.
        var offset = SIMD3<Double>.zero
        for foot in description.roles.feet {
            guard let footID = model.id(of: .body, named: foot.body) else { continue }
            let origin = SIMD3(d.xpos[3 * footID], d.xpos[3 * footID + 1], d.xpos[3 * footID + 2])
            for name in foot.contactGeoms {
                guard let geom = model.id(of: .geom, named: name) else { continue }
                offset += SIMD3(d.geom_xpos[3 * geom], d.geom_xpos[3 * geom + 1], d.geom_xpos[3 * geom + 2]) - origin
            }
        }
        if (offset * forward).sum() < 0 { forward = -forward }
        return CharacterRoles(
            rootBody: rootBody, footBodies: description.roles.feet.map(\.body),
            mirrorPairs: description.roles.mirror.jointPairs.map { .init(left: $0.left, right: $0.right) },
            nominalHeight: description.roles.standingRootHeight,
            upAxis: CharacterGeometry.normalized(description.roles.up.axis),
            forwardAxis: CharacterGeometry.normalized(toLocal(forward)))
    }
}

/// Characters known by name, and character files. The command-line tool resolves `--character` through this.
public enum CharacterRegistry {
    /// Built-in characters by name. Each entry builds the character on demand.
    public static let builtIns: [String: @Sendable () throws -> EvaluationCharacter] = [
        "humanoid": { try EvaluationCharacter(.humanoid()) },
        "humanoid-minimal": { try EvaluationCharacter(.humanoid(.minimal)) },
        "humanoid-fingered": { try EvaluationCharacter(.humanoid(.fingered)) },
        "humanoid-heavy": { try EvaluationCharacter(.humanoid(.heavyLongArmed)) },
        "reference-humanoid": { try EvaluationCharacter(.canonicalHumanoid(), simulation: .reference) },
    ]

    public static var builtInNames: [String] { builtIns.keys.sorted() }

    /// A built-in name, or a path to a `CharacterDescription` JSON file (simulated with default options).
    public static func resolve(_ nameOrPath: String,
                               environment: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration()) throws
        -> EvaluationCharacter {
        if let make = builtIns[nameOrPath] {
            let built = try make()
            return try EvaluationCharacter(built.description, simulation: built.simulation, environment: environment)
        }
        let url = URL(fileURLWithPath: (nameOrPath as NSString).expandingTildeInPath)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw BipedError("No character named '\(nameOrPath)', and no file at that path.",
                             recovery: "Use one of: \(builtInNames.joined(separator: ", ")), or the path to a character JSON file.")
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
