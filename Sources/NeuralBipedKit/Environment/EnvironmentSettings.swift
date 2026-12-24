import Foundation

/// The configuration resolved against a character: step counts, weights in term order, observation offsets. Shared
/// read-only by every environment.
struct EnvironmentSettings: Sendable {
    let configuration: BipedEnvironmentConfiguration
    let topology: CharacterTopology
    let surface: TerrainSurface?
    let reference: StrideTracking?
    /// Starts from reference poses; nil unless the probability is above 0.
    let referenceStart: ReferenceStart?
    let lockedActuators: [Int]
    let layout: ObservationLayout
    let randomizer: DomainRandomizer?
    /// Reward weights in `RewardTerm.allCases` order.
    let weights: [Double]
    let physicsTimestep: Double
    let controlTimestep: Double
    let episodeSteps: Int
    let commandResampleSteps: Int
    let pushDurationSteps: Int
    let gravity: Double
    /// The natural-motion options resolved against the character; inactive by default.
    let natural: NaturalMotionSettings

    static func validateLocks(_ names: Set<String>, available: [String]) throws {
        let unknown = names.subtracting(available)
        guard unknown.isEmpty else {
            throw BipedError("Unknown locked joints: " + unknown.sorted().joined(separator: ", "),
                             recovery: "Choose from: " + available.sorted().joined(separator: ", "))
        }
    }

    init(model: MuJoCoModel, roles: CharacterRoles, configuration: BipedEnvironmentConfiguration) throws {
        try configuration.validate()
        self.configuration = configuration
        surface = try configuration.terrain.map { try TerrainSurface($0) }
        if configuration.terrainSensing != nil {
            try (surface ?? TerrainSurface(nil)).validate(model: model)
        }
        reference = try configuration.referenceStride.map { try StrideTracking(stride:$0,model:model) }
        referenceStart = try configuration.referenceInitialisation.flatMap { try ReferenceStart($0, model: model) }
        topology = try CharacterTopology(model: model, roles: roles)
        let names = (0..<model.actuatorCount).map { index in
            model.name(of: .joint, id: Int(model.pointer.pointee.actuator_trnid[2 * index])) ?? ""
        }
        let locks = Set(configuration.lockedJoints ?? [])
        try Self.validateLocks(locks, available: names)
        lockedActuators = names.indices.filter { locks.contains(names[$0]) }
        layout = ObservationLayout(jointCount: topology.observedJoints.count, actionCount: topology.actuatedJoints.count,
                                   footCount: topology.footBodies.count, gaitClock: configuration.gaitClock != nil,
                                   terrainSensing: configuration.terrainSensing != nil)
        randomizer = configuration.randomization.isIdentity
            ? nil : DomainRandomizer(original: model, ranges: configuration.randomization)
        weights = RewardTerm.allCases.map { configuration.rewardWeights[$0.rawValue] ?? 0 }
        physicsTimestep = model.timestep
        let dt = model.timestep * Double(configuration.controlDecimation)
        controlTimestep = dt
        func steps(_ seconds: Double) -> Int { Self.steps(seconds, controlTimestep: dt) }
        episodeSteps = steps(configuration.episodeSeconds)
        commandResampleSteps = steps(configuration.commands.resampleSeconds)
        pushDurationSteps = steps(configuration.pushes.durationSeconds)
        let g = model.pointer.pointee.opt.gravity
        let magnitude = (g.0 * g.0 + g.1 * g.1 + g.2 * g.2).squareRoot()
        gravity = magnitude > 0 ? magnitude : 9.81
        natural = try NaturalMotionSettings(model: model, roles: roles, topology: topology, configuration: configuration,
                                            weights: weights, controlTimestep: dt, gravity: gravity)
    }

    /// Whole control steps in `seconds`, at least one.
    static func steps(_ seconds: Double, controlTimestep: Double) -> Int {
        max(1, Int((seconds / controlTimestep).rounded()))
    }

    func controlSteps(_ seconds: Double) -> Int { Self.steps(seconds, controlTimestep: controlTimestep) }
}
