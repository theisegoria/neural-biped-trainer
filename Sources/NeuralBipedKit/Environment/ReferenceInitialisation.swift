import Foundation
import simd

/// Reference-state initialisation: some training episodes start from a pose of one walking cycle of an imported
/// reference instead of from the default pose with reset noise. Training only, like the stride guide it needs:
/// evaluation and export remove it (`withoutPerturbations()`). A probability of 0 draws nothing, so such a run steps
/// exactly as one without the field. `neural-biped train --reference` fills `joints` and `frames` from the reference
/// when a configuration asks for this and leaves them out.
public struct ReferenceInitialisation: Codable, Sendable, Equatable {
    /// One reference pose, mapped onto the bundled humanoid as the replay importer maps it.
    public struct Frame: Codable, Sendable, Equatable {
        /// Joint angles in radians, in `joints` order.
        public var positions: [Double]
        /// Joint rates in rad/s, in `joints` order: forward differences at the reference's frame rate.
        public var velocities: [Double]
        /// Root orientation with its heading removed, as (w, x, y, z). The episode's reset-noise heading goes on top.
        public var rootRotation: [Double]
        /// Root velocity in the root's heading frame (forward, left, up), in m/s.
        public var rootVelocity: [Double]

        public init(positions: [Double], velocities: [Double], rootRotation: [Double], rootVelocity: [Double]) {
            self.positions = positions
            self.velocities = velocities
            self.rootRotation = rootRotation
            self.rootVelocity = rootVelocity
        }
    }

    /// Chance, in 0...1, that a training episode starts from a reference frame.
    public var probability: Double
    /// The joints each frame sets; the others keep the default pose.
    public var joints: [String]?
    public var frames: [Frame]?

    public init(probability: Double, joints: [String]? = nil, frames: [Frame]? = nil) {
        self.probability = probability
        self.joints = joints
        self.frames = frames
    }

    /// True when the frames still have to come from a reference.
    public var needsFrames: Bool { frames == nil || joints == nil }

    /// The same setting with `joints` and `frames` taken from the first walking cycle of a reference for the bundled
    /// humanoid, at most `frameCount` frames spread evenly over the cycle.
    public func filled(from source: URL, character: String = CharacterRegistry.defaultName, frameCount: Int = 32) throws -> ReferenceInitialisation {
        try filled(motion: MotionReference.read(Data(contentsOf: source, options: .mappedIfSafe)), character: character, frameCount: frameCount)
    }

    func filled(motion ref: MotionReference, character name: String = CharacterRegistry.defaultName, frameCount: Int = 32) throws -> ReferenceInitialisation {
        try ref.validate()
        guard let cycle = ReferenceStride.firstCycle(in: ref) else {
            throw BipedError("Reference needs one complete left–right–left walking cycle within a single take.")
        }
        guard ReferencePlayback.supports(name) else { throw BipedError("Unsupported reference body.") }
        let character = try EvaluationCharacters.resolve(name)
        let model = try character.makeModel()
        let topology = try CharacterTopology(model: model, roles: character.roles)
        let mapping = try ReferencePoseMapping(model: model, chains: ref.chains)
        let fps = Double(ref.fps)
        let up = SIMD3<Double>(0, 0, 1)
        let count = max(1, min(frameCount, cycle.count))
        var frames = [Frame]()
        for k in 0..<count {
            // `cycle` ends before the take does, so frame i + 1 is in the same take.
            let i = cycle.lowerBound + k * cycle.count / count
            let row = ref.poses[i], next = ref.poses[i + 1]
            let q = ref.rotations(row)
            let angles = mapping.angles(q), following = mapping.angles(ref.rotations(next))
            let heading = Self.heading(of: q[0], forward: topology.forwardAxis)
            let unturn = simd_quatd(angle: -heading, axis: up)
            let level = (unturn * q[0]).normalized
            // The importer's root position: x = reference z, y = -reference x, z = reference y.
            let world = SIMD3(Double(next[2] - row[2]), Double(row[0] - next[0]), Double(next[1] - row[1])) * fps
            let local = unturn.act(world)
            frames.append(Frame(positions: angles, velocities: zip(angles, following).map { ($1 - $0) * fps },
                                rootRotation: [level.real, level.imag.x, level.imag.y, level.imag.z],
                                rootVelocity: [local.x, local.y, local.z]))
        }
        var result = self
        result.joints = mapping.bindings.map { model.name(of: .joint, id: $0.joint) ?? "" }
        result.frames = frames
        try result.validate(hasStride: true)
        return result
    }

    /// The rotation about world vertical that turns the default forward axis to where `rotation` points it.
    static func heading(of rotation: simd_quatd, forward: SIMD3<Double>) -> Double {
        let turned = rotation.act(forward)
        return atan2(turned.y, turned.x) - atan2(forward.y, forward.x)
    }

    /// Rejects settings that cannot work. `hasStride`: whether the configuration also has the stride guide.
    func validate(hasStride: Bool) throws {
        func fail(_ message: String) -> BipedError {
            BipedError("Invalid environment configuration: referenceInitialisation \(message)",
                       recovery: "Train with --reference to fill the reference frames, or remove referenceInitialisation.")
        }
        guard probability.isFinite, (0...1).contains(probability) else { throw fail("probability must be in 0...1.") }
        if let frames {
            guard let joints, !joints.isEmpty, !frames.isEmpty else { throw fail("has frames without joints.") }
            guard Set(joints).count == joints.count, !joints.contains("") else { throw fail("requires distinct, named joints.") }
            for frame in frames {
                guard frame.positions.count == joints.count, frame.velocities.count == joints.count,
                      frame.rootRotation.count == 4, frame.rootVelocity.count == 3,
                      (frame.positions + frame.velocities + frame.rootRotation + frame.rootVelocity).allSatisfy({ $0.isFinite }),
                      abs(frame.rootRotation.reduce(0) { $0 + $1 * $1 } - 1) < 1e-3 else {
                    throw fail("has an incomplete or non-finite frame.")
                }
            }
        }
        if probability > 0 {
            guard hasStride else { throw fail("needs the reference stride guide (referenceStride).") }
            guard !needsFrames else { throw fail("has no frames yet.") }
        }
    }
}

/// Reference-state initialisation resolved against the model. Nil when the probability is 0, so nothing is drawn.
struct ReferenceStart: Sendable {
    let probability: Double
    let frames: [ReferenceInitialisation.Frame]
    let positionAddresses: [Int]
    let velocityAddresses: [Int]
    let lower: [Double], upper: [Double], limited: [Bool]

    init?(_ setting: ReferenceInitialisation, model: MuJoCoModel) throws {
        try setting.validate(hasStride: true)
        guard setting.probability > 0, let joints = setting.joints, let frames = setting.frames else { return nil }
        let m = model.pointer.pointee
        let ids = try joints.map { try model.requireID(of: .joint, named: $0) }
        try checkReferenceHinges(ids, model: model)
        probability = setting.probability
        self.frames = frames
        positionAddresses = ids.map { Int(m.jnt_qposadr[$0]) }
        velocityAddresses = ids.map { Int(m.jnt_dofadr[$0]) }
        lower = ids.map { m.jnt_range[2 * $0] }
        upper = ids.map { m.jnt_range[2 * $0 + 1] }
        limited = ids.map { m.jnt_limited[$0] }
    }

    /// Writes a randomly chosen frame into a freshly reset state, turned to a heading drawn as the reset noise draws
    /// it. The caller then drops the character onto the ground, as after the reset noise.
    func apply(qpos: UnsafeMutableBufferPointer<Double>, qvel: UnsafeMutableBufferPointer<Double>, topology: CharacterTopology,
               yawNoise: Double, using generator: inout SeededGenerator) {
        let frame = frames[Int.random(in: frames.indices, using: &generator)]
        let yaw = yawNoise > 0 ? Double.random(in: -yawNoise...yawNoise, using: &generator) : 0
        let turn = simd_quatd(angle: yaw, axis: SIMD3(0, 0, 1))
        let r = frame.rootRotation
        let root = (turn * simd_quatd(ix: r[1], iy: r[2], iz: r[3], r: r[0])).normalized
        let a = topology.freeQposAddress + 3
        qpos[a] = root.real
        for k in 0..<3 { qpos[a + 1 + k] = root.imag[k] }
        let v = turn.act(SIMD3(frame.rootVelocity[0], frame.rootVelocity[1], frame.rootVelocity[2]))
        for k in 0..<3 { qvel[topology.freeDofAddress + k] = v[k] }
        for k in positionAddresses.indices {
            var angle = frame.positions[k]
            if limited[k] { angle = min(max(angle, lower[k]), upper[k]) }
            qpos[positionAddresses[k]] = angle
            qvel[velocityAddresses[k]] = frame.velocities[k]
        }
    }
}
