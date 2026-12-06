import Foundation
@testable import NeuralBipedKit

/// A statically stable test biped: a flat box torso on two short legs ending in wide plates. It cannot fall over,
/// so a policy that outputs zero actions stands. `scale` multiplies every length; masses grow with its cube.
enum StableBox {
    typealias D = CharacterDescription

    static func description(scale s: Double = 1) throws -> D {
        let mass = s * s * s
        var bodies = [D.Body(name: "torso", parent: nil, position: SIMD3(0, 0, 0.27 * s))]
        var joints: [D.Joint] = [.free(name: "root", body: "torso")]
        var geoms = [D.Geom(name: "torso_box", body: "torso",
                            shape: .box(halfExtents: SIMD3(0.25, 0.25, 0.08) * s, center: .zero, orientation: D.identityRotation),
                            massSource: .mass(kilograms: 10 * mass), collisionType: 0, collisionAffinity: 0)]
        var actuators: [D.Actuator] = []
        for (side, y) in [("left", 0.2), ("right", -0.2)] {
            bodies.append(D.Body(name: "\(side)_leg", parent: "torso", position: SIMD3(0, y, -0.08) * s))
            joints.append(D.Joint(name: "\(side)_hip", body: "\(side)_leg", axis: SIMD3(0, 1, 0), range: D.Limits(-0.5, 0.5),
                                  damping: 1, armature: 0.05, defaultAngle: 0))
            geoms.append(D.Geom(name: "\(side)_shank", body: "\(side)_leg",
                                shape: .capsule(radius: 0.03 * s, from: .zero, to: SIMD3(0, 0, -0.15) * s),
                                massSource: .mass(kilograms: 1 * mass), collisionType: 0, collisionAffinity: 0))
            bodies.append(D.Body(name: "\(side)_foot", parent: "\(side)_leg", position: SIMD3(0, 0, -0.17) * s))
            joints.append(D.Joint(name: "\(side)_ankle", body: "\(side)_foot", axis: SIMD3(0, 1, 0), range: D.Limits(-0.3, 0.3),
                                  damping: 1, armature: 0.05, defaultAngle: 0))
            geoms.append(D.Geom(name: "\(side)_plate", body: "\(side)_foot",
                                shape: .box(halfExtents: SIMD3(0.2, 0.1, 0.02) * s, center: SIMD3(0.02, 0, 0) * s,
                                            orientation: D.identityRotation),
                                massSource: .mass(kilograms: 1 * mass), collisionType: 1, collisionAffinity: 1))
            for joint in ["hip", "ankle"] {
                actuators.append(D.Actuator(name: "\(side)_\(joint)_servo", joint: "\(side)_\(joint)", kp: 30 * mass,
                                            kd: 1 * mass))
            }
        }
        let lateral = SIMD3<Double>(0, 1, 0)
        let jointPairs = ["hip", "ankle"].map { D.MirrorPair(left: "left_\($0)", right: "right_\($0)") }
        let mirror = D.MirrorSymmetry(
            lateralAxis: lateral, bodyPairs: ["leg", "foot"].map { D.MirrorPair(left: "left_\($0)", right: "right_\($0)") },
            jointPairs: jointPairs,
            signFlippedJoints: D.MirrorSymmetry.signFlippedJoints(bodies: bodies, joints: joints, jointPairs: jointPairs,
                                                                  lateralAxis: lateral))
        let roles = D.Roles(rootBody: "torso",
                            feet: ["left", "right"].map { D.Foot(body: "\($0)_foot", contactGeoms: ["\($0)_plate"]) },
                            up: D.UpReference(body: "torso"), standingRootHeight: 0.27 * s, mirror: mirror)
        return try D(name: "stable_box\(s == 1 ? "" : "_x\(s)")", bodies: bodies, joints: joints, geoms: geoms,
                     actuators: actuators, roles: roles)
    }

    static func character(scale: Double = 1,
                          environment: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration()) throws -> EvaluationCharacter {
        try EvaluationCharacter(description(scale: scale), environment: environment)
    }
}

enum EvaluationTesting {
    /// Observation and action sizes of a character's environment.
    static func sizes(_ character: EvaluationCharacter) throws -> (observations: Int, actions: Int) {
        let env = try BipedVectorEnvironment(model: character.makeModel(), roles: character.roles,
                                             configuration: character.environment, environmentCount: 1, threadCount: 1)
        return (env.observationCount, env.actionCount)
    }

    /// A one-layer policy whose deterministic action is `tanh(bias)` for every observation: zero weights.
    static func constantPolicy(_ character: EvaluationCharacter, action: Float = 0) throws -> PolicySnapshot {
        let (o, a) = try sizes(character)
        let bias = action == 0 ? 0 : atanh(action)
        let layer = DenseLayer(inputCount: o, outputCount: a, weights: [Float](repeating: 0, count: o * a),
                               biases: [Float](repeating: bias, count: a))
        return PolicySnapshot(actor: MLPWeights(layers: [layer], hiddenActivation: .tanh, outputActivation: .identity),
                              observationNormalizer: .identity(count: o), logStd: [Float](repeating: -1, count: a))
    }

    /// The locomotion suite with every scenario shortened to `seconds` and `episodes` episodes.
    static func shortSuite(_ character: EvaluationCharacter, seconds: Double = 1, episodes: Int = 2) -> EvaluationSuite {
        var suite = EvaluationSuite.locomotion(for: character, episodes: episodes)
        suite.scenarios = suite.scenarios.map { scenario in
            var s = scenario
            s.durationSeconds = seconds
            s.commands = s.commands.filter { $0.startSeconds < seconds }
            s.overrides.pushIntervalSeconds = s.overrides.pushIntervalSeconds.map { _ in seconds / 2 }
            return s
        }
        return suite
    }

    /// A scenario of one constant command.
    static func scenario(_ name: String = "probe", seconds: Double = 1, episodes: Int = 2, command: CommandSegment = CommandSegment(),
                         overrides: EnvironmentOverrides = EnvironmentOverrides(), thresholds: [MetricThreshold] = []) -> EvaluationScenario {
        EvaluationScenario(name: name, stage: "stand", kind: .nominal, summary: "Test.", durationSeconds: seconds,
                           episodes: episodes, seed: 42, commands: [command], overrides: overrides, thresholds: thresholds,
                           scoreScales: ScoreScales(planarVelocity: 0.2, yawRate: 0.5))
    }

    static func suite(_ scenarios: [EvaluationScenario]) -> EvaluationSuite {
        EvaluationSuite(name: "test", stages: ["stand"], scenarios: scenarios)
    }

    static func temporaryFolder() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nbs-eval-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// Writes `policy` as a checkpoint-like archive under `prefix`.
    static func writeCheckpoint(_ policy: PolicySnapshot, to url: URL, prefix: String = "policy") throws {
        struct Header: Codable { var kind = "test-checkpoint" }
        var archive = try TensorArchive(header: Header())
        try archive.store(policy, prefix: prefix)
        try archive.write(to: url)
    }

    static func writeCharacter(_ description: CharacterDescription, to url: URL) throws {
        try JSONEncoder().encode(description).write(to: url)
    }
}
