import CMuJoCo
import Foundation
import simd
import Testing
@testable import NeuralBipedKit

/// Proves each built-in human-shaped character's mirror maps against its physics, not just against index algebra.
///
/// A random, asymmetric state and its mirror image start in two environments. The image is built by hand: the root
/// pose and velocities reflected across a vertical world plane, every hinge moved onto its partner with the
/// declared sign flip. Then, at the start and after each of several control steps with an action `a` in one and
/// `mirror.action(a)` in the other:
/// - every body of the image sits, turns and moves as the reflection of its partner in the original (proves the
///   joint pairs and sign flips, and the free joint's reflection);
/// - every servo target of the image is the mirror of its partner's target (proves the action map and the
///   action-to-target mapping, which depends on each joint's range and default position);
/// - the image's observation equals `mirror.observation` of the original's (proves the observation map, field by
///   field).
/// Noise, randomisation, pushes and action delay are off and commands are fixed (mirrored for the image), so the
/// two runs differ only by the reflection. CPU only.
@Suite struct MirrorDynamicsTests {
    static let characters = ["humanoid", "humanoid-realistic", "humanoid-minimal", "humanoid-fingered", "humanoid-heavy"]

    @Test(arguments: characters, MirrorProbe.Scenario.allCases)
    func mirrorImageObservesAndMovesAsTheMirror(_ name: String, _ scenario: MirrorProbe.Scenario) throws {
        // A character without mirror maps has nothing to prove.
        guard let probe = try MirrorProbe(characterNamed: name) else { return }
        let report = try probe.run(scenario, seed: 11, steps: 8)
        #expect(probe.task.mirrorNotes.isEmpty, "\(name): \(probe.task.mirrorNotes.joined(separator: " "))")
        #expect(report.isEmpty, "\(name), \(scenario.rawValue):\n\(report.joined(separator: "\n"))")
    }
}

/// One character, its derived mirror maps and the physical mirror they must agree with.
struct MirrorProbe {
    enum Scenario: String, CaseIterable, Sendable, CustomTestStringConvertible {
        /// Well above the ground: articulated dynamics and servos only.
        case airborne
        /// Feet pressed 1 mm into the ground: contact forces and the foot-contact observation too.
        case standing
        /// Standing with the curriculum's balance assist on (its tilt and height correction must mirror too).
        case assisted

        var testDescription: String { rawValue }
    }

    /// A hinge or slide joint, in model order (the observation's joint order).
    struct Joint {
        var name: String
        var body: Int
        var qpos: Int
        var dof: Int
        var limited: Bool
        var lower: Double
        var upper: Double
        /// Index (in `joints`) of the joint this one mirrors onto, and the sign of the mirrored angle.
        var mate = 0
        var sign = 1.0
    }

    let task: BipedTrainingTask
    let mirror: MirrorSymmetry
    let model: MuJoCoModel
    let layout: ObservationLayout
    let joints: [Joint]
    /// For each actuator, the index of its joint in `joints`.
    let actuatorJoint: [Int]
    /// For each body, its mirror partner (itself when unpaired).
    let bodyMate: [Int]
    let characterBodies: [Int]
    let collisionGeoms: [Int]
    let freeBody: Int
    let freeQpos: Int
    let freeDof: Int
    let qpos0: [Double]
    let footNames: [String]
    /// Each body's world rotation at the default pose.
    let defaultRotations: [simd_double3x3]
    /// The reflection that builds the image: across the world's x–z plane (any vertical plane would do).
    let worldReflection = simd_double3x3(diagonal: SIMD3(1, -1, 1))
    /// The character's own reflection, across the plane normal to its lateral axis, in default-pose world coordinates.
    let characterReflection: simd_double3x3
    /// The same reflection in the free body's frame.
    let rootReflection: simd_double3x3

    /// Builds the probe, or nil when the character has no mirror maps.
    init?(characterNamed name: String) throws {
        let builtIn = try #require(CharacterRegistry.named(name), "no built-in character \"\(name)\"")
        let character = try builtIn.make([:])
        task = try BipedTrainingTask(character: character, simulation: builtIn.simulation)
        guard let mirror = task.mirror else { return nil }
        self.mirror = mirror
        let model = try MuJoCoModel(xml: task.xml)
        self.model = model
        let m = model.pointer.pointee
        let declared = character.roles.mirror

        var partner: [String: String] = [:]
        for pair in declared.jointPairs {
            partner[pair.left] = pair.right
            partner[pair.right] = pair.left
        }
        let flipped = Set(declared.signFlippedJoints)
        var joints: [Joint] = []
        var free = -1
        for j in 0..<model.jointCount {
            if m.jnt_type[j] == Int32(mjJNT_FREE.rawValue) {
                free = j
                continue
            }
            joints.append(Joint(name: model.name(of: .joint, id: j) ?? "#\(j)", body: Int(m.jnt_bodyid[j]),
                                qpos: Int(m.jnt_qposadr[j]), dof: Int(m.jnt_dofadr[j]), limited: m.jnt_limited[j],
                                lower: m.jnt_range[2 * j], upper: m.jnt_range[2 * j + 1]))
        }
        let jointIndex = Dictionary(joints.enumerated().map { ($1.name, $0) }, uniquingKeysWith: { a, _ in a })
        for i in joints.indices {
            joints[i].mate = jointIndex[partner[joints[i].name] ?? joints[i].name] ?? i
            joints[i].sign = flipped.contains(joints[i].name) ? -1 : 1
        }
        self.joints = joints
        let jointOfID = Dictionary(joints.enumerated().map { (model.id(of: .joint, named: $1.name) ?? -1, $0) },
                                   uniquingKeysWith: { a, _ in a })
        var actuatorJoint: [Int] = []
        for actuator in 0..<model.actuatorCount {
            guard let joint = jointOfID[Int(m.actuator_trnid[2 * actuator])] else {
                throw BipedError("actuator \(actuator) drives no hinge")
            }
            actuatorJoint.append(joint)
        }
        self.actuatorJoint = actuatorJoint

        precondition(free >= 0, "the character has no free joint")
        freeBody = Int(m.jnt_bodyid[free])
        freeQpos = Int(m.jnt_qposadr[free])
        freeDof = Int(m.jnt_dofadr[free])
        var mates = Array(0..<model.bodyCount)
        for pair in declared.bodyPairs {
            if let l = model.id(of: .body, named: pair.left), let r = model.id(of: .body, named: pair.right) {
                mates[l] = r
                mates[r] = l
            }
        }
        bodyMate = mates
        let tree = Int(m.body_rootid[Int(m.jnt_bodyid[free])])
        characterBodies = (1..<model.bodyCount).filter { Int(m.body_rootid[$0]) == tree }
        collisionGeoms = (0..<Int(m.ngeom)).filter {
            m.geom_bodyid[$0] != 0 && (m.geom_contype[$0] != 0 || m.geom_conaffinity[$0] != 0)
        }
        qpos0 = Array(UnsafeBufferPointer(start: m.qpos0, count: model.positionCount))
        footNames = task.roles.footBodies

        let scratch = try MuJoCoData(model: model)
        scratch.reset()
        scratch.forward()
        defaultRotations = (0..<model.bodyCount).map { Self.rotation(scratch, body: $0) }
        let n = simd_normalize(declared.lateralAxis)
        characterReflection = matrix_identity_double3x3 - 2 * simd_double3x3(columns: (n * n.x, n * n.y, n * n.z))
        let q = defaultRotations[freeBody]
        rootReflection = q.transpose * characterReflection * q

        let settings = try EnvironmentSettings(model: model, roles: task.roles, configuration: Self.configuration(mirrored: false))
        layout = settings.layout
    }

    /// The task with nothing random left and a fixed command (mirrored for the image).
    static func configuration(mirrored: Bool) -> BipedEnvironmentConfiguration {
        var configuration = BipedEnvironmentConfiguration().withoutPerturbations()
        let lateral = mirrored ? -0.2 : 0.2, yaw = mirrored ? -0.3 : 0.3
        configuration.commands.forwardVelocity = 0.5...0.5
        configuration.commands.lateralVelocity = lateral...lateral
        configuration.commands.yawRate = yaw...yaw
        configuration.commands.standingProbability = 0
        return configuration
    }

    // MARK: Running

    /// Starts a random state and its image, steps both, and lists every disagreement (empty when the maps are right).
    func run(_ scenario: Scenario, seed: UInt64, steps: Int) throws -> [String] {
        let original = try BipedVectorEnvironment(xml: task.xml, roles: task.roles,
                                                  configuration: Self.configuration(mirrored: false),
                                                  environmentCount: 1, threadCount: 1)
        let image = try BipedVectorEnvironment(xml: task.xml, roles: task.roles,
                                               configuration: Self.configuration(mirrored: true),
                                               environmentCount: 1, threadCount: 1)
        precondition(original.observationCount == mirror.observation.count && original.actionCount == mirror.action.count)
        let a = StepBuffers(environmentCount: 1, observationCount: original.observationCount)
        let b = StepBuffers(environmentCount: 1, observationCount: image.observationCount)
        if scenario == .assisted {
            original.assistStrength = 0.6
            image.assistStrength = 0.6
        }
        var generator = SeededGenerator(seed: seed)
        let state = try makeState(scenario, using: &generator)
        try original.reset(environment: 0, to: state, into: a)
        try image.reset(environment: 0, to: mirrored(state), into: b)

        var report = compare("start", original, image, a.observations, b.observations, targets: false)
        for step in 1...steps {
            let action = (0..<original.actionCount).map { _ in Float.random(in: -0.6...0.6, using: &generator) }
            original.step(actions: action, into: a)
            image.step(actions: Self.apply(mirror.action, action), into: b)
            if a.terminated[0] || a.truncated[0] || b.terminated[0] || b.truncated[0] {
                report.append("step \(step): an episode ended (original terminated \(a.terminated[0]) truncated "
                              + "\(a.truncated[0]); image terminated \(b.terminated[0]) truncated \(b.truncated[0]))")
                break
            }
            report += compare("step \(step)", original, image, a.observations, b.observations, targets: true)
        }
        return report
    }

    private func compare(_ stage: String, _ original: BipedVectorEnvironment, _ image: BipedVectorEnvironment,
                         _ x: [Float], _ y: [Float], targets: Bool) -> [String] {
        var lines: [String] = []
        let bodies = bodyMismatches(original.instance(0), image.instance(0))
        if !bodies.isEmpty { lines.append("\(stage): bodies off the reflection of their partners:\n  " + bodies.joined(separator: "\n  ")) }
        if targets {
            let actions = targetMismatches(original.instance(0), image.instance(0))
            if !actions.isEmpty { lines.append("\(stage): servo targets not mirrored:\n  " + actions.joined(separator: "\n  ")) }
        }
        let observations = observationMismatches(x, y)
        if !observations.isEmpty {
            lines.append("\(stage): observation entries off mirror.observation:\n  " + observations.joined(separator: "\n  "))
        }
        return lines
    }

    // MARK: States

    /// A random, asymmetric state within every joint's range (and its partner's mirrored range), the root yawed,
    /// rolled and pitched a little, with small velocities everywhere.
    func makeState(_ scenario: Scenario, using generator: inout SeededGenerator) throws -> PhysicsState {
        let data = try MuJoCoData(model: model)
        data.reset()
        let qpos = data.qpos, qvel = data.qvel
        let spread = scenario == .airborne ? 0.25 : 0.06
        let speed = scenario == .airborne ? 0.8 : 0.3
        for joint in joints {
            var q: Double
            if joint.limited {
                var lower = joint.lower, upper = joint.upper
                let mate = joints[joint.mate]
                if mate.limited {
                    // q maps to qpos0[mate] + sign (q - qpos0[joint]), which must lie in the mate's range.
                    let ends = [mate.lower, mate.upper].map { qpos0[joint.qpos] + joint.sign * ($0 - qpos0[mate.qpos]) }
                    lower = max(lower, ends.min()!)
                    upper = min(upper, ends.max()!)
                }
                let margin = 0.05 * (upper - lower)
                let center = min(max(qpos0[joint.qpos], lower + margin), upper - margin)
                q = center + Double.random(in: -spread...spread, using: &generator) * (joint.upper - joint.lower)
                q = min(max(q, lower + margin), upper - margin)
            } else {
                q = qpos0[joint.qpos] + Double.random(in: -spread...spread, using: &generator)
            }
            qpos[joint.qpos] = q
            qvel[joint.dof] = speed * Double.random(in: -1...1, using: &generator)
        }

        let tilt = scenario == .airborne ? 0.08 : 0.03
        let yaw = Double.random(in: -0.8...0.8, using: &generator)
        let roll = Double.random(in: 0.5...1, using: &generator) * tilt * (Bool.random(using: &generator) ? 1 : -1)
        let pitch = Double.random(in: -0.5...0.5, using: &generator) * tilt
        let r = Self.rotationZ(yaw) * Self.rotationX(roll) * Self.rotationY(pitch) * defaultRotations[freeBody]
        let quaternion = simd_quatd(r)
        let a = freeQpos
        qpos[a] = Double.random(in: -0.3...0.3, using: &generator)
        qpos[a + 1] = Double.random(in: -0.3...0.3, using: &generator)
        qpos[a + 3] = quaternion.real
        qpos[a + 4] = quaternion.imag.x
        qpos[a + 5] = quaternion.imag.y
        qpos[a + 6] = quaternion.imag.z
        data.forward()
        qpos[a + 2] += (scenario == .airborne ? 0.4 : -0.001) - lowestPoint(data)

        let d = freeDof
        for k in 0..<3 { qvel[d + k] = (k == 2 ? 0.05 : 0.2) * Double.random(in: -1...1, using: &generator) }
        for k in 3..<6 { qvel[d + k] = 0.3 * Double.random(in: -1...1, using: &generator) }
        return PhysicsState(qpos: Array(qpos), qvel: Array(qvel))
    }

    /// The mirror image of `state`: the free body reflected across the world's x–z plane (with the character's own
    /// reflection on its frame so the result is a rotation), every hinge moved onto its partner with its sign.
    func mirrored(_ state: PhysicsState) -> PhysicsState {
        var qpos = state.qpos, qvel = state.qvel
        let a = freeQpos, d = freeDof
        let position = worldReflection * SIMD3(state.qpos[a], state.qpos[a + 1], state.qpos[a + 2])
        let quaternion = simd_quatd(ix: state.qpos[a + 4], iy: state.qpos[a + 5], iz: state.qpos[a + 6], r: state.qpos[a + 3])
        let reflected = simd_quatd(worldReflection * simd_double3x3(quaternion) * rootReflection)
        let linear = worldReflection * SIMD3(state.qvel[d], state.qvel[d + 1], state.qvel[d + 2])
        // Angular velocity is an axial vector: under a reflection it picks up the determinant, -1.
        let angular = -(rootReflection * SIMD3(state.qvel[d + 3], state.qvel[d + 4], state.qvel[d + 5]))
        for k in 0..<3 {
            qpos[a + k] = position[k]
            qvel[d + k] = linear[k]
            qvel[d + 3 + k] = angular[k]
        }
        qpos[a + 3] = reflected.real
        qpos[a + 4] = reflected.imag.x
        qpos[a + 5] = reflected.imag.y
        qpos[a + 6] = reflected.imag.z
        for joint in joints {
            let mate = joints[joint.mate]
            qpos[mate.qpos] = qpos0[mate.qpos] + joint.sign * (state.qpos[joint.qpos] - qpos0[joint.qpos])
            qvel[mate.dof] = joint.sign * state.qvel[joint.dof]
        }
        return PhysicsState(qpos: qpos, qvel: qvel)
    }

    /// Height of the character's lowest collision point above z = 0, from the geoms' bounding boxes (as the
    /// environment places characters on the ground).
    private func lowestPoint(_ data: MuJoCoData) -> Double {
        let m = model.pointer.pointee, d = data.pointer.pointee
        var lowest = Double.infinity
        for geom in collisionGeoms {
            let box = m.geom_aabb + 6 * geom, r = d.geom_xmat + 9 * geom
            let center = d.geom_xpos[3 * geom + 2] + r[6] * box[0] + r[7] * box[1] + r[8] * box[2]
            lowest = min(lowest, center - (abs(r[6]) * box[3] + abs(r[7]) * box[4] + abs(r[8]) * box[5]))
        }
        return lowest
    }

    // MARK: Checks

    /// Bodies of the image that do not sit, turn or move as the reflection of their partner in the original. Only
    /// the topmost failing body of each branch is listed (with the joints that move it): its descendants follow it.
    func bodyMismatches(_ original: EnvironmentInstance, _ image: EnvironmentInstance) -> [String] {
        let m = model.pointer.pointee
        let s = worldReflection, c = characterReflection
        var failing: [Int: String] = [:]
        let x = UnsafeMutablePointer<Double>.allocate(capacity: 6), y = UnsafeMutablePointer<Double>.allocate(capacity: 6)
        defer { x.deallocate(); y.deallocate() }
        for body in characterBodies {
            let mate = bodyMate[body]
            let p = Self.position(original.data, body: body), q = Self.position(image.data, body: mate)
            let position = simd_length(q - s * p)
            let g = Self.rotation(original.data, body: body) * defaultRotations[body].transpose
            let h = Self.rotation(image.data, body: mate) * defaultRotations[mate].transpose
            let turn = Self.norm(h - s * g * c)
            mj_objectVelocity(original.model.pointer, original.data.pointer, Int32(mjOBJ_XBODY.rawValue), Int32(body), x, 0)
            mj_objectVelocity(image.model.pointer, image.data.pointer, Int32(mjOBJ_XBODY.rawValue), Int32(mate), y, 0)
            let spin = simd_length(SIMD3(y[0], y[1], y[2]) + s * SIMD3(x[0], x[1], x[2]))
            let speed = simd_length(SIMD3(y[3], y[4], y[5]) - s * SIMD3(x[3], x[4], x[5]))
            if position > 1e-6 || turn > 1e-6 || spin > 1e-5 || speed > 1e-5 {
                let names = (0..<Int(m.body_jntnum[body])).compactMap {
                    model.name(of: .joint, id: Int(m.body_jntadr[body]) + $0)
                }
                failing[body] = "\(model.name(of: .body, id: body) ?? "#\(body)") ↔ \(model.name(of: .body, id: mate) ?? "#\(mate)")"
                    + " (joints \(names.joined(separator: ", "))): position \(Self.format(position)) m, rotation "
                    + "\(Self.format(turn)), angular velocity \(Self.format(spin)) rad/s, velocity \(Self.format(speed)) m/s"
            }
        }
        return characterBodies.compactMap { body in
            guard let line = failing[body], failing[Int(m.body_parentid[body])] == nil else { return nil }
            return line
        }
    }

    /// Actions whose servo target in the image is not the mirror of its partner's target in the original.
    func targetMismatches(_ original: EnvironmentInstance, _ image: EnvironmentInstance) -> [String] {
        let m = model.pointer.pointee
        var jointActuator: [Int: Int] = [:]
        for (actuator, joint) in actuatorJoint.enumerated() { jointActuator[joint] = actuator }
        var lines: [String] = []
        for (actuator, index) in actuatorJoint.enumerated() {
            let joint = joints[index], mate = joints[joint.mate]
            guard let mateActuator = jointActuator[joint.mate] else {
                lines.append("action \(actuator) (\(joint.name)): its partner \(mate.name) has no actuator")
                continue
            }
            let target = original.data.ctrl[actuator], mirroredTarget = image.data.ctrl[mateActuator]
            let expected = qpos0[mate.qpos] + joint.sign * (target - qpos0[joint.qpos])
            let span = max(m.jnt_range[2 * Int(m.actuator_trnid[2 * mateActuator]) + 1]
                - m.jnt_range[2 * Int(m.actuator_trnid[2 * mateActuator])], 1e-9)
            if abs(mirroredTarget - expected) > 1e-6 * max(1, span) {
                lines.append("action \(actuator) (\(joint.name)) → action \(mateActuator) (\(mate.name)), mirror.action "
                             + "sign \(Int(mirror.action.signs[mateActuator])) from index \(mirror.action.indices[mateActuator]):"
                             + " target \(Self.format(mirroredTarget)) rad, mirror of the partner's is \(Self.format(expected))")
            }
        }
        return lines
    }

    /// Observation entries of the image that differ from `mirror.observation` applied to the original's.
    func observationMismatches(_ x: [Float], _ y: [Float]) -> [String] {
        let expected = Self.apply(mirror.observation, x)
        var lines: [String] = []
        for entry in layout.entries {
            for i in entry.range {
                let e = expected[i], got = y[i]
                guard abs(got - e) > 2e-5 * max(1, abs(e)) else { continue }
                let source = mirror.observation.indices[i]
                lines.append("\(entry.field.rawValue)[\(label(entry, i - entry.range.lowerBound))]: image observes "
                             + "\(got), map gives \(e) = \(Int(mirror.observation.signs[i])) × original "
                             + "\(field(of: source))")
            }
        }
        return lines
    }

    private func field(of index: Int) -> String {
        guard let entry = layout.entries.first(where: { $0.range.contains(index) }) else { return "#\(index)" }
        return "\(entry.field.rawValue)[\(label(entry, index - entry.range.lowerBound))]"
    }

    private func label(_ entry: ObservationLayout.Entry, _ offset: Int) -> String {
        switch entry.field {
        case .projectedGravity, .rootLinearVelocity, .rootAngularVelocity: ["x", "y", "z"][offset]
        case .rootHeight: "z"
        case .jointPositions, .jointVelocities: joints[offset].name
        case .previousAction: joints[actuatorJoint[offset]].name
        case .command: ["forward", "lateral", "yaw rate"][offset]
        case .footContacts: footNames[offset]
        case .terrainHeights: "row \(offset / 5) column \(offset % 5)"
        case .gaitClock: "\(footNames[offset / 2]) \(offset % 2 == 0 ? "sin" : "cos")"
        }
    }

    // MARK: Helpers

    static func apply(_ map: SignedPermutation, _ v: [Float]) -> [Float] {
        (0..<map.count).map { map.signs[$0] * v[map.indices[$0]] }
    }

    static func position(_ data: MuJoCoData, body: Int) -> SIMD3<Double> {
        let p = data.pointer.pointee.xpos + 3 * body
        return SIMD3(p[0], p[1], p[2])
    }

    /// A body's rotation (local to world) from MuJoCo's row-major `xmat`.
    static func rotation(_ data: MuJoCoData, body: Int) -> simd_double3x3 {
        let r = data.pointer.pointee.xmat + 9 * body
        return simd_double3x3(rows: [SIMD3(r[0], r[1], r[2]), SIMD3(r[3], r[4], r[5]), SIMD3(r[6], r[7], r[8])])
    }

    static func norm(_ a: simd_double3x3) -> Double {
        (simd_length_squared(a.columns.0) + simd_length_squared(a.columns.1) + simd_length_squared(a.columns.2)).squareRoot()
    }

    static func rotationX(_ t: Double) -> simd_double3x3 {
        simd_double3x3(rows: [SIMD3(1, 0, 0), SIMD3(0, cos(t), -sin(t)), SIMD3(0, sin(t), cos(t))])
    }

    static func rotationY(_ t: Double) -> simd_double3x3 {
        simd_double3x3(rows: [SIMD3(cos(t), 0, sin(t)), SIMD3(0, 1, 0), SIMD3(-sin(t), 0, cos(t))])
    }

    static func rotationZ(_ t: Double) -> simd_double3x3 {
        simd_double3x3(rows: [SIMD3(cos(t), -sin(t), 0), SIMD3(sin(t), cos(t), 0), SIMD3(0, 0, 1)])
    }

    static func format(_ value: Double) -> String { String(format: "%.3g", value) }
}
