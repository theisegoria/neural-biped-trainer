import CMuJoCo
import Foundation

/// A scripted walking cycle on the canonical humanoid, posed with real MuJoCo kinematics, for demo recordings.
///
/// Nothing here is simulated: each frame sets the free joint and the leg, arm and spine hinges from sinusoids of one
/// gait phase, runs `mj_forward`, and reads body poses, the centre of mass and foot heights back. The root is then
/// raised or lowered so the lower foot rests on the ground. It looks like a walking figure; it is not a dynamically
/// consistent gait.
///
/// What the reference humanoid's axes turned out to be (the reference builder swaps the file's y and z, a reflection):
/// - lateral is x, with the left side at negative x; the toes point along negative y, so forward is -y;
/// - "flexion" hinges turn about y, the forward axis, so they bend sideways (the knees, which have only flexion,
///   fold out to the side and are left straight here);
/// - "abduction" hinges turn about x, the lateral axis, so they swing in the sagittal plane: a negative hip abduction
///   swings the leg forward, and the mid-thigh `*_upper_leg_twist_abduction` hinge stands in for knee bend;
/// - the arms start in a T-pose along x; arm "flexion" (about y) lowers them (negative on the left, positive on the
///   right) and arm "twist" (about the bone) then swings the hanging arm forward and back.
public final class ScriptedGait {
    /// Shape of the walking cycle.
    public struct Parameters: Sendable, Equatable {
        /// Full gait cycles (two steps) per second.
        public var strideFrequency: Double = 1.0
        /// Forward speed of the root, in metres per second.
        public var speed: Double = 1.0
        /// Hip swing amplitude, radians.
        public var hipSwing: Double = 0.30
        /// Peak swing-leg bend at the mid-thigh hinge, radians.
        public var kneeLift: Double = 0.60
        /// Arm swing amplitude, radians.
        public var armSwing: Double = 0.35
        /// How far the upper arms are lowered from the T-pose, radians.
        public var armHang: Double = 1.20
        /// Extra lowering at the clavicles, radians.
        public var clavicleDrop: Double = 0.30
        /// Side-to-side pelvis sway, metres.
        public var pelvisSway: Double = 0.03
        /// Pelvis yaw oscillation, radians.
        public var yawSway: Double = 0.05
        /// Constant forward lean of the spine, radians per spine joint.
        public var spineLean: Double = 0.03

        public init() {}
    }

    public let parameters: Parameters
    /// The viewer header for the canonical humanoid: every body but the world, and its geoms as shapes.
    public let header: FrameHeader
    /// The command every frame carries: forward velocity, lateral velocity, yaw rate.
    public var command: SIMD3<Float>

    private let model: MuJoCoModel
    private let data: MuJoCoData
    private let rootAddress: Int
    private let jointAddresses: [String: Int]
    private let leftFoot: Int, rightFoot: Int
    private let footRestHeight: Double
    private let totalMass: Double

    public init(parameters: Parameters = Parameters()) throws {
        self.parameters = parameters
        command = SIMD3(Float(parameters.speed), 0, 0)
        let character = try CharacterDescription.canonicalHumanoid()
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
        header = try Self.makeHeader(model)
        totalMass = (0..<model.bodyCount).reduce(0) { $0 + m.pointee.body_mass[$1] }
        data.reset()
        data.forward()
        footRestHeight = min(data.bodyPositions[3 * leftFoot + 2], data.bodyPositions[3 * rightFoot + 2])
    }

    /// The hinges the cycle drives. Every other hinge stays at its default angle.
    static let drivenJoints: [String] = {
        var names = ["spine_lower_abduction", "spine_mid_abduction", "spine_upper_abduction", "spine_mid_flexion",
                     "neck_abduction"]
        for side in ["l", "r"] {
            names += ["\(side)_upper_leg_abduction", "\(side)_upper_leg_twist_abduction", "\(side)_foot_abduction",
                      "\(side)_clavicle_flexion", "\(side)_upper_arm_flexion", "\(side)_upper_arm_twist"]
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
        let phase = 2 * Double.pi * p.strideFrequency * time
        let s = sin(phase), c = cos(phase)
        var angles: [String: Double] = [:]
        // Legs: abduction swings the leg (negative is forward); the mid-thigh hinge lifts the swing foot.
        angles["l_upper_leg_abduction"] = -p.hipSwing * s
        angles["r_upper_leg_abduction"] = p.hipSwing * s
        let leftBend = p.kneeLift * pow(max(0, c), 1.5), rightBend = p.kneeLift * pow(max(0, -c), 1.5)
        angles["l_upper_leg_twist_abduction"] = leftBend
        angles["r_upper_leg_twist_abduction"] = rightBend
        angles["l_foot_abduction"] = -min(0.21, 0.4 * leftBend)
        angles["r_foot_abduction"] = -min(0.21, 0.4 * rightBend)
        // Arms: lowered from the T-pose, then swung opposite to the legs about the bone axis.
        angles["l_clavicle_flexion"] = -p.clavicleDrop
        angles["r_clavicle_flexion"] = p.clavicleDrop
        angles["l_upper_arm_flexion"] = -p.armHang
        angles["r_upper_arm_flexion"] = p.armHang
        angles["l_upper_arm_twist"] = -p.armSwing * s
        angles["r_upper_arm_twist"] = -p.armSwing * s
        // Spine: a slight forward lean, a little side sway in time with the steps, the head levelled.
        for joint in ["spine_lower_abduction", "spine_mid_abduction", "spine_upper_abduction"] { angles[joint] = p.spineLean }
        angles["spine_mid_flexion"] = 0.03 * s
        angles["neck_abduction"] = -2 * p.spineLean

        let qpos = data.qpos
        let defaults = model.defaultPositions
        for i in 0..<qpos.count { qpos[i] = defaults[i] }
        for (joint, angle) in angles {
            if let address = jointAddresses[joint] { qpos[address] = angle }
        }
        let yaw = p.yawSway * s
        qpos[rootAddress] = origin.x + p.pelvisSway * s
        qpos[rootAddress + 1] = origin.y - p.speed * time
        qpos[rootAddress + 3] = cos(yaw / 2)
        qpos[rootAddress + 4] = 0
        qpos[rootAddress + 5] = 0
        qpos[rootAddress + 6] = sin(yaw / 2)
        data.forward()
        // Plant the lower foot: shift the root so it rests where it does in the standing pose.
        let positions = data.bodyPositions
        let lowest = min(positions[3 * leftFoot + 2], positions[3 * rightFoot + 2])
        qpos[rootAddress + 2] += footRestHeight - lowest
        data.forward()
        return packet(step: step, time: time, phase: phase)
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
        for foot in [leftFoot, rightFoot] where xpos[3 * foot + 2] < footRestHeight + 0.015 { touching.append(foot) }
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
