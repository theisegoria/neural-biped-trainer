import CMuJoCo
import Foundation

/// What a training run trains on. It builds environments for a stage's settings; the run wraps them, drives them
/// through `PPOTrainer`, and uses whatever optional capabilities they have (`AssistControllable`, `FrameProviding`,
/// `InstabilityReporting`, `RewardTermReporting`). `BipedTrainingTask` is the real one; tests use small tasks.
public protocol TrainingTask: Sendable {
    var observationCount: Int { get }
    var actionCount: Int { get }
    /// Mirror maps derived from the character, if it has any.
    var mirror: MirrorSymmetry? { get }
    /// What the viewer socket sends first, if environments can be viewed.
    var frameHeader: FrameHeader? { get }
    /// Estimated memory of one environment, in bytes.
    var bytesPerEnvironment: Int { get }
    /// Builds `count` environments with `configuration` (a stage's settings) on `threads` worker threads.
    func makeEnvironment(configuration: BipedEnvironmentConfiguration, count: Int, threads: Int) throws -> any VectorEnvironment
    /// Checks of the character's physics for the dry run.
    func physicsChecks(configuration: RunConfiguration) -> PhysicsCheckResult
}

extension TrainingTask {
    public var mirror: MirrorSymmetry? { nil }
    public var frameHeader: FrameHeader? { nil }
    public var bytesPerEnvironment: Int { 0 }
    public func physicsChecks(configuration: RunConfiguration) -> PhysicsCheckResult { PhysicsCheckResult() }
}

/// The physics checks' findings.
public struct PhysicsCheckResult: Sendable, Equatable {
    public var checks: [PreflightCheck] = []
    /// How long the character stands under a zero action with no assist, in seconds.
    public var standingSeconds: Double?

    public init(checks: [PreflightCheck] = [], standingSeconds: Double? = nil) {
        self.checks = checks
        self.standingSeconds = standingSeconds
    }
}

/// An environment whose balance assist can change between steps.
public protocol AssistControllable: AnyObject {
    var assistStrength: Double { get set }
}

/// An environment that can be drawn.
public protocol FrameProviding: AnyObject {
    func viewerFrame(environment: Int) -> ViewerFrame
}

/// An environment that counts resets caused by unstable physics.
public protocol InstabilityReporting: AnyObject {
    var instabilityCount: Int { get }
}

/// An environment that reports its weighted reward terms for the last step, in `rewardTermNames` order.
public protocol RewardTermReporting: AnyObject {
    var rewardTermNames: [String] { get }
    func rewardTerms(environment: Int) -> [Double]
}

extension BipedVectorEnvironment: AssistControllable, FrameProviding, InstabilityReporting, RewardTermReporting {
    public var rewardTermNames: [String] { RewardTerm.allCases.map(\.rawValue) }
}

/// Biped locomotion on a character description: MJCF from `MJCFBuilder`, roles and mirror maps from
/// `CharacterRoles(character:)` and `CharacterDescription.environmentMirror(model:gaitClock:)`, environments from
/// `BipedVectorEnvironment`.
public struct BipedTrainingTask: TrainingTask {
    public let character: CharacterDescription
    public let simulation: SimulationOptions
    /// The compiled model's source.
    public let xml: String
    public let roles: CharacterRoles
    public let observationCount: Int
    public let actionCount: Int
    public let mirror: MirrorSymmetry?
    /// Why mirror symmetry is unavailable or approximate, in plain words; empty when it is exact.
    public let mirrorNotes: [String]
    public let frameHeader: FrameHeader?
    public let bytesPerEnvironment: Int

    /// One neutral physics reset for the setup inspector. No trainer, policy, viewer,
    /// project writes or simulated gait. All MuJoCo objects stay on the calling thread.
    public static func setupPreview(character name: String, terrain: BipedEnvironmentConfiguration.Terrain?) throws
        -> (header: FrameHeader, frame: FramePacket, surface: TerrainSurface) {
        guard CharacterRegistry.named(name) != nil else { throw BipedError("Unknown preview character.") }
        var setup = BipedEnvironmentConfiguration().withoutPerturbations()
        setup.terrain = terrain
        setup.resetNoise.yaw = 0
        setup.resetNoise.jointVelocity = 0
        setup.resetNoise.jointPosition = 0
        try setup.validate()
        let character = try EvaluationCharacters.resolve(name, environment: setup)
        let model = try character.makeModel()
        let env = try BipedVectorEnvironment(model: model, roles: character.roles, configuration: setup,
                                             environmentCount: 1, threadCount: 1)
        env.reset(seed: 0, into: StepBuffers(environmentCount: 1, observationCount: env.observationCount))
        let instance = env.instance(0), pose = instance.viewerFrame()
        let packet = FramePacket(step: 0, time: pose.time, centerOfMass: pose.centerOfMass,
                                 bodyPositions: pose.bodyPositions.flatMap { [$0.x, $0.y, $0.z] },
                                 bodyOrientations: instance.data.bodyOrientations.map(Float.init),
                                 contacts: [], command: [0, 0, 0], rewardTerms: env.rewardTerms(environment: 0).map(Float.init))
        return (header(character: character.description, model: model), packet, try TerrainSurface(terrain))
    }

    /// Loads the configuration's character.
    public init(configuration: RunConfiguration, relativeTo folder: URL?) throws {
        try self.init(character: configuration.character.load(relativeTo: folder),
                      simulation: configuration.environment.world(configuration.simulation),
                      environment: configuration.environment)
    }

    public init(character: CharacterDescription, simulation: SimulationOptions,
                environment: BipedEnvironmentConfiguration = .init()) throws {
        self.character = character
        self.simulation = simulation
        xml = try MJCFBuilder(options: simulation).build(character)
        roles = try CharacterRoles(character: character)
        let model = try MuJoCoModel(xml: xml)
        let settings = try EnvironmentSettings(model: model, roles: roles, configuration: environment)
        observationCount = settings.layout.count
        actionCount = settings.topology.actuatedJoints.count
        var notes: [String] = []
        var derived: MirrorSymmetry?
        do {
            if let result = try character.environmentMirror(model: model, gaitClock: environment.gaitClock != nil, terrainSensing: environment.terrainSensing != nil) {
                derived = result.symmetry
                if !result.approximateJoints.isEmpty {
                    notes.append("Mirrored observations are approximate for \(result.approximateJoints.count) joints whose "
                                 + "partner's range is not their mirror image (e.g. \(result.approximateJoints.prefix(3).joined(separator: ", "))).")
                }
            } else {
                notes.append("The character declares no mirror pairs.")
            }
        } catch {
            notes.append("\(error)")
        }
        mirror = derived
        mirrorNotes = notes
        frameHeader = Self.header(character: character, model: model)
        let m = model.pointer.pointee
        // A model copy and its data. MuJoCo reserves `narena` bytes of address space for the data's arena, but a page
        // of it costs memory only once it is used, and a biped uses a small part: the estimate takes three times
        // what a hundred steps from the default pose used (a fallen character has more contacts than a standing one).
        // Counting the whole arena put 1,024 humanoid environments at 16.7 GB; the process peaked under 1 GB.
        let data = try MuJoCoData(model: model)
        for _ in 0..<100 { data.step() }
        let d = data.pointer.pointee
        let arena = min(Int(m.narena), 3 * Int(d.maxuse_arena) + 65_536)
        bytesPerEnvironment = Int(m.nbuffer) + Int(d.nbuffer) + arena
    }

    public func makeEnvironment(configuration: BipedEnvironmentConfiguration, count: Int, threads: Int) throws -> any VectorEnvironment {
        var courses = [(MuJoCoModel, BipedEnvironmentConfiguration)]()
        if let seed = configuration.trainingCourseSeed {
            // Keep worker zero flat for the live stream. Every worker feeds the same policy and optimizer.
            for case let kind? in BipedEnvironmentConfiguration.Terrain.trainingOrder {
                var setup = configuration
                setup.trainingCourseSeed = nil
                setup.terrain = .course(kind, seed: seed)
                let source = try MJCFBuilder(options: setup.world(simulation)).build(character)
                courses.append((try MuJoCoModel(xml: source), setup))
            }
        }
        let environment = try BipedVectorEnvironment(model: MuJoCoModel(xml: xml), roles: roles, configuration: configuration,
                                                     environmentCount: count, threadCount: threads, additionalCourses: courses)
        environment.staggersFirstEpisodes = true
        return environment
    }

    /// Body names in model order (entry 0 is the world) and every geom as a shape on its body.
    static func header(character: CharacterDescription, model: MuJoCoModel) -> FrameHeader {
        let names = (0..<model.bodyCount).map { model.name(of: .body, id: $0) ?? "body\($0)" }
        let shapes: [FrameHeader.Shape] = character.geoms.compactMap { geom in
            guard let body = model.id(of: .body, named: geom.body) else { return nil }
            switch geom.shape {
            case let .sphere(radius, center):
                return FrameHeader.Shape(bodyIndex: body, kind: .sphere, size: SIMD3(Float(radius), 0, 0),
                                         position: SIMD3<Float>(center))
            case let .box(halfExtents, center, orientation):
                return FrameHeader.Shape(bodyIndex: body, kind: .box, size: SIMD3<Float>(halfExtents),
                                         position: SIMD3<Float>(center), orientation: SIMD4<Float>(orientation))
            case let .capsule(radius, from, to):
                let axis = to - from
                let length = (axis * axis).sum().squareRoot()
                return FrameHeader.Shape(bodyIndex: body, kind: .capsule, size: SIMD3(Float(radius), Float(length / 2), 0),
                                         position: SIMD3<Float>((from + to) / 2),
                                         orientation: SIMD4<Float>(Self.rotation(fromZTo: length > 0 ? axis / length : SIMD3(0, 0, 1))))
            }
        }
        return FrameHeader(bodyNames: names, rewardTermNames: RewardTerm.allCases.map(\.rawValue), commandCount: 3,
                           shapes: shapes)
    }

    /// The shortest rotation taking +z to `direction`, as a quaternion (w, x, y, z).
    static func rotation(fromZTo d: SIMD3<Double>) -> SIMD4<Double> {
        let w = 1 + d.z
        if w < 1e-9 { return SIMD4(0, 1, 0, 0) }
        let q = SIMD4(w, -d.y, d.x, 0)
        return q / (q * q).sum().squareRoot()
    }

    // MARK: Physics checks

    /// The default pose for penetration, how long the character stands under a zero action with no assist, and,
    /// with full assist holding balance, which actuated joints sag far from their default targets.
    public func physicsChecks(configuration: RunConfiguration) -> PhysicsCheckResult {
        var result = PhysicsCheckResult()
        do {
            var quiet = configuration.environment.withoutPerturbations()
            quiet.resetNoise.jointPosition = 0
            quiet.resetNoise.jointVelocity = 0
            quiet.resetNoise.yaw = 0
            quiet.episodeSeconds = 30
            quiet.assistStrength = 0
            let model = try MuJoCoModel(xml: xml)
            let environment = try BipedVectorEnvironment(model: model, roles: roles, configuration: quiet,
                                                         environmentCount: 1, threadCount: 1)
            let buffers = StepBuffers(environmentCount: 1, observationCount: environment.observationCount)
            environment.reset(seed: 0, into: buffers)
            result.checks.append(try penetrationCheck(model: model, state: environment.physicsState(environment: 0)))

            let zero = [Float](repeating: 0, count: environment.actionCount)
            let limit = Int((5 / environment.controlTimestep).rounded())
            var steps = 0
            while steps < limit {
                environment.step(actions: zero, into: buffers)
                steps += 1
                if buffers.terminated[0] || buffers.truncated[0] { break }
            }
            let seconds = Double(steps) * environment.controlTimestep
            result.standingSeconds = seconds
            if steps >= limit {
                result.checks.append(PreflightCheck("standing", .pass, "Stands for at least 5 s under a zero action with no assist."))
            } else if seconds >= 1 {
                result.checks.append(PreflightCheck("standing", .pass, String(format: "Stands for %.1f s under a zero action with no assist, then falls.", seconds)))
            } else {
                result.checks.append(PreflightCheck("standing", .warn,
                                                    String(format: "Falls after %.2f s under a zero action with no assist.", seconds),
                                                    fix: "Expected for many characters; the curriculum's balance assist carries the first stage."))
            }
            result.checks.append(try strengthCheck(model: model, quiet: quiet))
        } catch {
            result.checks.append(PreflightCheck("physics", .fail, "The physics check could not run: \(error)"))
        }
        return result
    }

    private func penetrationCheck(model: MuJoCoModel, state: PhysicsState) throws -> PreflightCheck {
        let data = try MuJoCoData(model: model)
        for (i, q) in state.qpos.enumerated() { data.qpos[i] = q }
        for i in data.qvel.indices { data.qvel[i] = 0 }
        data.forward()
        var deepest = 0.0
        var pair = ""
        for contact in data.contacts where -contact.dist > deepest {
            deepest = -contact.dist
            let a = model.name(of: .geom, id: Int(contact.geom.0)) ?? "geom \(contact.geom.0)"
            let b = model.name(of: .geom, id: Int(contact.geom.1)) ?? "geom \(contact.geom.1)"
            pair = "\(a) and \(b)"
        }
        let depth = String(format: "%.1f mm", deepest * 1000)
        if deepest > 0.05 {
            return PreflightCheck("penetration", .fail, "The default pose has \(depth) of penetration between \(pair).",
                                  fix: "Move or shrink those collision geoms, or exclude the pair from collision.")
        }
        if deepest > 0.01 {
            return PreflightCheck("penetration", .warn, "The default pose has \(depth) of penetration between \(pair).",
                                  fix: "Small overlaps push the character at every reset; consider shrinking those geoms.")
        }
        return PreflightCheck("penetration", .pass, "Deepest contact penetration in the default pose: \(depth).")
    }

    private func strengthCheck(model: MuJoCoModel, quiet: BipedEnvironmentConfiguration) throws -> PreflightCheck {
        var held = quiet
        held.assistStrength = 1
        let environment = try BipedVectorEnvironment(model: model, roles: roles, configuration: held, environmentCount: 1,
                                                     threadCount: 1)
        let buffers = StepBuffers(environmentCount: 1, observationCount: environment.observationCount)
        environment.reset(seed: 0, into: buffers)
        let zero = [Float](repeating: 0, count: environment.actionCount)
        for _ in 0..<Int((1 / environment.controlTimestep).rounded()) {
            environment.step(actions: zero, into: buffers)
            if buffers.terminated[0] || buffers.truncated[0] {
                return PreflightCheck("actuator strength", .warn,
                                      "The character falls within 1 s even with full balance assist, so joint strength could not be judged.",
                                      fix: "Check the standing pose and the leg actuators' gains.")
            }
        }
        let state = environment.physicsState(environment: 0)
        let m = model.pointer.pointee
        var weak: [(String, Double)] = []
        for actuator in 0..<model.actuatorCount {
            let joint = Int(m.actuator_trnid[2 * actuator])
            let address = Int(m.jnt_qposadr[joint])
            let lower = m.jnt_range[2 * joint], upper = m.jnt_range[2 * joint + 1]
            let target = m.jnt_limited[joint] ? min(max(m.qpos0[address], lower), upper) : m.qpos0[address]
            let error = abs(state.qpos[address] - target)
            let tolerance = max(0.15, m.jnt_limited[joint] ? 0.25 * (upper - lower) : 0)
            if error > tolerance { weak.append((model.name(of: .joint, id: joint) ?? "joint \(joint)", error)) }
        }
        guard !weak.isEmpty else {
            return PreflightCheck("actuator strength", .pass, "Every actuated joint holds its default pose under gravity.")
        }
        let listed = weak.sorted { $0.1 > $1.1 }.prefix(6).map { String(format: "%@ (%.2f rad)", $0.0, $0.1) }
        return PreflightCheck("actuator strength", .warn,
                              "\(weak.count) actuated joint\(weak.count == 1 ? "" : "s") sag far from the default pose with balance assist on: \(listed.joined(separator: ", ")).",
                              fix: "Raise those actuators' kp (or force limits), or lighten the bodies they carry.")
    }
}
