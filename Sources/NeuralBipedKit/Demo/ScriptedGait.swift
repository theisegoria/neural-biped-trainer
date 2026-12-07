import CMuJoCo
import Foundation

/// A scripted walking cycle on the standard humanoid, posed with real MuJoCo kinematics, for demo recordings.
///
/// Nothing here is simulated: each frame sets the free joint and the leg, arm and spine hinges from one gait phase,
/// runs `mj_forward`, and reads body poses, the centre of mass and foot heights back. The root is then raised or
/// lowered so the lowest point of either foot rests on the ground. It looks like a walking figure; it is not a
/// dynamically consistent gait.
///
/// The joint curves follow the usual shape of human walking, by fraction of the stride from heel strike:
/// - hip: flexed at heel strike, extended at mid-stride (a cosine);
/// - knee: a small bend as the leg takes weight, then a large bend in swing to clear the foot;
/// - foot: lands heel first with the toes up, lies flat through stance, rolls up onto the toes before leaving the
///   ground, and swings through level. The ankle angle is whatever gives the foot that pitch for the current hip
///   and knee, and the toes stay flat on the ground while the heel rises;
/// - arms swing against the legs, and the spine turns against the pelvis.
/// The humanoid's frame is z up, +x forward, +y left, and a positive angle is the motion the joint is named for.
public final class ScriptedGait {
    /// Shape of the walking cycle.
    public struct Parameters: Sendable, Equatable {
        /// Full gait cycles (two steps) per second.
        public var strideFrequency: Double = 1.0
        /// Forward speed of the root, in metres per second.
        public var speed: Double = 1.0
        /// Hip swing amplitude, radians.
        public var hipSwing: Double = 0.30
        /// Peak knee bend in swing, radians.
        public var kneeLift: Double = 1.02
        /// Arm swing amplitude, radians.
        public var armSwing: Double = 0.35
        /// Side-to-side pelvis sway, metres.
        public var pelvisSway: Double = 0.02
        /// Pelvis yaw oscillation, radians.
        public var yawSway: Double = 0.06
        /// Constant forward lean at the lumbar joint, radians.
        public var spineLean: Double = 0.03

        public init() {}
    }

    public let parameters: Parameters
    /// The viewer header for the standard humanoid: every body but the world, and its geoms as shapes.
    public let header: FrameHeader
    /// The command every frame carries: forward velocity, lateral velocity, yaw rate.
    public var command: SIMD3<Float>

    private let model: MuJoCoModel
    private let data: MuJoCoData
    private let rootAddress: Int
    private let jointAddresses: [String: Int]
    private let leftFoot: Int, rightFoot: Int
    /// The geoms of each foot and its toes, whose lowest point decides where the ground is.
    private let leftFootGeoms: [Int], rightFootGeoms: [Int]
    private let totalMass: Double

    public init(parameters: Parameters = Parameters()) throws {
        self.parameters = parameters
        command = SIMD3(Float(parameters.speed), 0, 0)
        let character = try CharacterDescription.humanoid()
        model = try MuJoCoModel(xml: MJCFBuilder().build(character))
        data = try MuJoCoData(model: model)
        let m = model.pointer
        let root = try model.requireID(of: .joint, named: character.joints[0].name)
        rootAddress = Int(m.pointee.jnt_qposadr[root])
        var addresses: [String: Int] = [:]
        for name in Self.drivenJoints {
            let id = try model.requireID(of: .joint, named: name)
            addresses[name] = Int(m.pointee.jnt_qposadr[id])
        }
        jointAddresses = addresses
        leftFoot = try model.requireID(of: .body, named: "left_foot")
        rightFoot = try model.requireID(of: .body, named: "right_foot")
        let builtModel = model
        func geoms(of names: [String]) -> [Int] {
            let bodies = Set(names.compactMap { builtModel.id(of: .body, named: $0) })
            return (0..<builtModel.geomCount).filter { bodies.contains(Int(m.pointee.geom_bodyid[$0])) }
        }
        leftFootGeoms = geoms(of: ["left_foot", "left_toes"])
        rightFootGeoms = geoms(of: ["right_foot", "right_toes"])
        header = try Self.makeHeader(model)
        totalMass = (0..<model.bodyCount).reduce(0) { $0 + m.pointee.body_mass[$1] }
    }

    /// The hinges the cycle drives. Every other hinge stays at its default angle.
    static let drivenJoints: [String] = {
        var names = ["lumbar_flexion", "lumbar_rotation", "thoracic_rotation", "neck_flexion"]
        for side in ["left", "right"] {
            names += ["\(side)_hip_flexion", "\(side)_knee_flexion", "\(side)_ankle_dorsiflexion", "\(side)_toe_flexion",
                      "\(side)_shoulder_flexion", "\(side)_shoulder_abduction", "\(side)_elbow_flexion"]
        }
        return names
    }()

    /// The reward term names every frame carries, in order.
    public static var rewardTermNames: [String] { RewardTerm.allCases.map(\.rawValue) }

    private static func makeHeader(_ model: MuJoCoModel) throws -> FrameHeader {
        let m = model.pointer
        let names = (1..<model.bodyCount).map { model.name(of: .body, id: $0) ?? "body\($0)" }
        var shapes: [FrameHeader.Shape] = []
        for g in 0..<model.geomCount {
            let body = Int(m.pointee.geom_bodyid[g])
            guard body > 0 else { continue }
            let s = { Float(m.pointee.geom_size[3 * g + $0]) }
            let kind: FrameHeader.Shape.Kind
            let size: SIMD3<Float>
            switch m.pointee.geom_type[g] {
            case Int32(mjGEOM_CAPSULE.rawValue), Int32(mjGEOM_CYLINDER.rawValue):
                kind = .capsule; size = SIMD3(s(0), s(1), 0)
            case Int32(mjGEOM_BOX.rawValue):
                kind = .box; size = SIMD3(s(0), s(1), s(2))
            case Int32(mjGEOM_SPHERE.rawValue), Int32(mjGEOM_ELLIPSOID.rawValue):
                kind = .sphere; size = SIMD3(s(0), 0, 0)
            default:
                continue
            }
            let p = { Float(m.pointee.geom_pos[3 * g + $0]) }
            let q = { Float(m.pointee.geom_quat[4 * g + $0]) }
            shapes.append(FrameHeader.Shape(bodyIndex: body - 1, kind: kind, size: size, position: SIMD3(p(0), p(1), p(2)),
                                            orientation: SIMD4(q(0), q(1), q(2), q(3))))
        }
        return FrameHeader(bodyNames: names, rewardTermNames: rewardTermNames, commandCount: 3, shapes: shapes)
    }

    /// Poses the figure at `time` seconds into an episode that started with the root at `origin` (x, y on the
    /// ground) and returns the frame. `step` and `time` are written into the packet as given.
    public func frame(time: Double, step: UInt64, origin: SIMD2<Double> = .zero) -> FramePacket {
        let p = parameters
        let cycle = p.strideFrequency * time
        let phase = 2 * Double.pi * cycle
        let c = cos(phase), s = sin(phase)
        var angles: [String: Double] = [:]
        // The left leg strikes its heel at cycle 0; the right leg is half a cycle behind.
        for (side, offset) in [("left", 0.0), ("right", 0.5)] {
            let u = Self.wrap(cycle + offset)
            let hip = p.hipSwing * cos(2 * .pi * u) + 0.06
            let knee = 0.06 + 0.24 * Self.bump(u, at: 0.12, width: 0.07) + (p.kneeLift - 0.06) * Self.bump(u, at: 0.73, width: 0.085)
            let foot = Self.footPitch(u)
            angles["\(side)_hip_flexion"] = hip
            angles["\(side)_knee_flexion"] = knee
            // The foot's pitch in the world is hip - knee + ankle, so the ankle makes up the difference.
            angles["\(side)_ankle_dorsiflexion"] = min(max(foot - (hip - knee), -0.8), 0.5)
            // While the heel is up, the toes stay flat on the ground.
            angles["\(side)_toe_flexion"] = u > 0.42 && u < 0.66 ? max(foot, -0.9) : 0
        }
        // Arms swing against the legs, with the elbow bending a little more on the forward swing.
        angles["left_shoulder_flexion"] = -p.armSwing * c + 0.03
        angles["right_shoulder_flexion"] = p.armSwing * c + 0.03
        angles["left_elbow_flexion"] = 0.30 - 0.20 * c
        angles["right_elbow_flexion"] = 0.30 + 0.20 * c
        angles["left_shoulder_abduction"] = 0.07
        angles["right_shoulder_abduction"] = 0.07
        // The pelvis turns toward the leading leg (left leg forward is a turn to the right) and the spine turns back.
        let yaw = -p.yawSway * c
        angles["lumbar_rotation"] = 0.6 * p.yawSway * c
        angles["thoracic_rotation"] = 0.9 * p.yawSway * c
        angles["lumbar_flexion"] = p.spineLean
        angles["neck_flexion"] = -p.spineLean

        let qpos = data.qpos
        let defaults = model.defaultPositions
        for i in 0..<qpos.count { qpos[i] = defaults[i] }
        for (joint, angle) in angles {
            if let address = jointAddresses[joint] { qpos[address] = angle }
        }
        qpos[rootAddress] = origin.x + p.speed * time
        // The pelvis shifts over the stance foot: toward the left (+y) in the middle of the left leg's stance.
        qpos[rootAddress + 1] = origin.y + p.pelvisSway * s
        qpos[rootAddress + 3] = cos(yaw / 2)
        qpos[rootAddress + 4] = 0
        qpos[rootAddress + 5] = 0
        qpos[rootAddress + 6] = sin(yaw / 2)
        data.forward()
        // Plant the lower foot: shift the root so the lowest point of either foot is on the ground.
        qpos[rootAddress + 2] -= min(lowestPoint(of: leftFootGeoms), lowestPoint(of: rightFootGeoms))
        data.forward()
        return packet(step: step, time: time, phase: phase)
    }

    /// The fractional part of a cycle count, in 0..<1.
    static func wrap(_ cycle: Double) -> Double { cycle - cycle.rounded(.down) }

    /// A smooth bump of height 1 centred on `center`, periodic in the stride.
    static func bump(_ u: Double, at center: Double, width: Double) -> Double {
        var d = abs(u - center)
        d = min(d, 1 - d)
        return exp(-d * d / (2 * width * width))
    }

    /// The foot's pitch in the world by stride fraction, positive with the toes up: toes up at heel strike, flat
    /// through stance, down onto the toes before toe-off, then level again through swing.
    static func footPitch(_ u: Double) -> Double {
        func ease(_ t: Double) -> Double { let x = min(max(t, 0), 1); return x * x * (3 - 2 * x) }
        let strike = 0.25, pushOff = -0.65
        if u < 0.10 { return strike * (1 - ease(u / 0.10)) }
        if u < 0.42 { return 0 }
        if u < 0.62 { return pushOff * ease((u - 0.42) / 0.20) }
        return pushOff + (strike - pushOff) * ease((u - 0.62) / 0.38)
    }

    /// The height of the lowest point of the given geoms, in metres above z = 0.
    private func lowestPoint(of geoms: [Int]) -> Double {
        let m = model.pointer, d = data.pointer
        guard let positions = d.pointee.geom_xpos, let rotations = d.pointee.geom_xmat, let sizes = m.pointee.geom_size,
              let types = m.pointee.geom_type else { return 0 }
        var lowest = Double.infinity
        for g in geoms {
            // The third row of the geom's rotation is how much each local axis points up.
            let up = SIMD3(abs(rotations[9 * g + 6]), abs(rotations[9 * g + 7]), abs(rotations[9 * g + 8]))
            let size = SIMD3(sizes[3 * g], sizes[3 * g + 1], sizes[3 * g + 2])
            let reach: Double
            switch types[g] {
            case Int32(mjGEOM_BOX.rawValue): reach = (up * size).sum()
            case Int32(mjGEOM_CAPSULE.rawValue), Int32(mjGEOM_CYLINDER.rawValue): reach = up.z * size.y + size.x
            default: reach = size.x
            }
            lowest = min(lowest, positions[3 * g + 2] - reach)
        }
        return lowest.isFinite ? lowest : 0
    }

    private func packet(step: UInt64, time: Double, phase: Double) -> FramePacket {
        let bodies = model.bodyCount - 1
        let xpos = data.bodyPositions, xquat = data.bodyOrientations
        var positions = [Float](repeating: 0, count: 3 * bodies)
        var orientations = [Float](repeating: 0, count: 4 * bodies)
        for b in 0..<bodies {
            for k in 0..<3 { positions[3 * b + k] = Float(xpos[3 * (b + 1) + k]) }
            for k in 0..<4 { orientations[4 * b + k] = Float(xquat[4 * (b + 1) + k]) }
        }
        var touching: [Int] = []
        for (foot, geoms) in [(leftFoot, leftFootGeoms), (rightFoot, rightFootGeoms)] where lowestPoint(of: geoms) < 0.012 {
            touching.append(foot)
        }
        let weight = totalMass * 9.81 / Double(max(1, touching.count))
        var contacts: [Float] = []
        for foot in touching {
            contacts += [Float(xpos[3 * foot]), Float(xpos[3 * foot + 1]), 0, Float(weight)]
        }
        let com = data.subtreeCentersOfMass
        let s = sin(phase), c2 = cos(2 * phase)
        // Plausible reward term values for a policy that walks well, in `RewardTerm` order.
        let touchdown = abs(sin(phase)) > 0.995 ? Float(0.12) : 0
        var rewards: [Float] = [Float(0.9 + 0.04 * c2), Float(0.86 + 0.02 * s), Float(0.985 + 0.01 * c2),
                                Float(0.93 + 0.03 * c2), 1, Float(-0.05 - 0.02 * abs(s)), -0.012,
                                Float(-0.42 - 0.12 * abs(s)), Float(-0.02 - 0.01 * c2), touchdown]
        // The natural-gait terms that follow have zero weight in a default run, so they report zero.
        let termCount = Self.rewardTermNames.count
        rewards = Array(rewards.prefix(termCount)) + Array(repeating: 0, count: max(0, termCount - rewards.count))
        return FramePacket(step: step, time: time, centerOfMass: SIMD3(Float(com[0]), Float(com[1]), Float(com[2])),
                           bodyPositions: positions, bodyOrientations: orientations, contacts: contacts,
                           command: [command.x, command.y, command.z], rewardTerms: rewards)
    }
}
