import CMuJoCo
import Foundation
import simd

/// Parent-local XYZ + XYZW per joint. Motion owns the source skeleton and the original root track.
struct MotionReference: Decodable {
    let schema: String, fps: Int, units: String, up: String, forward: String
    let names: [String], parents: [Int], chains: [String: [Int]]
    let rest: [Float], clipEndExclusive: [Int], poses: [[Float]], contacts: [Int]

    static func read(_ data: Data) throws -> Self {
        guard data.count <= 256 * 1024 * 1024 else { throw BipedError("Split this motion reference before import.") }
        let ref = try JSONDecoder().decode(Self.self, from: data)
        try ref.validate()
        return ref
    }

    func validate() throws {
        guard schema == "neural-motion.reference/1", fps == 60, units == "m", up == "+Y", forward == "+Z",
              (7...256).contains(names.count), Set(names).count == names.count,
              names.allSatisfy({ !$0.isEmpty && $0.utf8.count <= 256 }), parents.count == names.count,
              parents[0] == -1, parents.indices.dropFirst().allSatisfy({ (0..<$0).contains(parents[$0]) }),
              (2...72000).contains(poses.count), names.count * poses.count < 2_000_000,
              contacts.count == poses.count, contacts.allSatisfy({ (0...3).contains($0) }),
              clipEndExclusive.last == poses.count,
              zip([0] + clipEndExclusive, clipEndExclusive).allSatisfy({ $0 < $1 }) else {
            throw BipedError("Invalid reference version, units, skeleton or clip boundaries.")
        }
        var used = Set<Int>()
        for (role, chain) in chains {
            guard !chain.isEmpty, chain.allSatisfy({ names.indices.contains($0) && $0 > 0 && used.insert($0).inserted }),
                  zip(chain,chain.dropFirst()).allSatisfy({ parents[$1] == $0 }) else {
                throw BipedError("Invalid or overlapping reference chain: \(role).")
            }
        }
        guard chains["leftLeg"]?.count == 3, chains["rightLeg"]?.count == 3 else {
            throw BipedError("Both reference legs need hip, knee and ankle roles.")
        }
        func check(_ row: [Float]) throws {
            guard row.count == 7 * names.count, row.allSatisfy({ $0.isFinite && abs($0) < 1e6 }),
                  names.indices.allSatisfy({ abs(simd_length_squared(Self.rotation(row, $0).vector) - 1) < 0.001 }) else {
                throw BipedError("A motion sample is incomplete or has an invalid rotation.")
            }
        }
        try check(rest)
        for row in poses { try check(row) }
    }

    static func rotation(_ row: [Float], _ j: Int) -> simd_quatd {
        let i = 7*j+3
        return simd_quatd(ix:Double(row[i]), iy:Double(row[i+1]), iz:Double(row[i+2]), r:Double(row[i+3]))
    }

    /// Rest axes are constant across the recording. Stride checks need only four joints
    /// per frame, even when a recording has a large hand or facial skeleton.
    struct RotationBasis {
        private let parents, inverseRest: [simd_quatd]

        init(_ ref: MotionReference) {
            var axes = [simd_quatd](), world = [simd_quatd]()
            for j in ref.names.indices {
                let parent = j == 0 ? simd_quatd(real:1,imag:.zero) : world[ref.parents[j]]
                axes.append(parent)
                world.append((parent * MotionReference.rotation(ref.rest,j)).normalized)
            }
            parents = axes
            inverseRest = world.map { $0.inverse }
        }

        /// Rotate each local delta into the rest axes of the parent. The XYZ -> Z,-X,Y basis
        /// change reverses handedness, so the quaternion's axial vector takes the opposite sign.
        func rotation(_ row: [Float], _ j: Int) -> simd_quatd {
            let delta = (parents[j] * MotionReference.rotation(row,j) * inverseRest[j]).normalized
            let v = delta.imag
            return simd_quatd(ix:-v.z, iy:v.x, iz:-v.y, r:delta.real)
        }

        func rotations(_ row: [Float]) -> [simd_quatd] {
            parents.indices.map { rotation(row, $0) }
        }
    }
}

/// Kinematic example for the bundled humanoid. A reference is never an evaluated policy.
public enum ReferencePlayback {
    public static var characters: [String] { CharacterRegistry.nativeNames }
    public static func supports(_ name: String) -> Bool { characters.contains(name) }

    /// Measurements from the exported take. Never includes jumps between clips.
    public struct Summary: Sendable {
        public let fps: Int
        public let contacts: [UInt8]
        public let cuts: [Int]
        public let distanceMetres: Double
        public let stride: ReferenceStride?
        /// Zero-based source frames used by the optional training objective.
        public let strideFrames: Range<Int>?
        public let strideIssue: String?
        public var duration: Double { Double(contacts.count) / Double(fps) }

        public init(source: URL) throws {
            try self.init(data: Data(contentsOf: source, options: .mappedIfSafe))
        }

        /// Inspect the exact bytes verified against a replay without reopening the path.
        public init(data: Data) throws {
            let ref = try MotionReference.read(data)
            fps = ref.fps
            contacts = ref.contacts.map(UInt8.init)
            cuts = ref.clipEndExclusive
            var metres = 0.0
            for (start, end) in zip([0] + cuts, cuts) {
                for i in (start + 1)..<end {
                    let a = ref.poses[i - 1], b = ref.poses[i]
                    metres += hypot(Double(b[0]) - Double(a[0]), Double(b[2]) - Double(a[2]))
                }
            }
            distanceMetres = metres
            do {
                let selection = try ReferenceStride.firstUsableCycle(in: ref)
                stride = selection.stride
                strideFrames = selection.frames
                strideIssue = nil
            } catch {
                stride = nil
                strideFrames = nil
                strideIssue = error.localizedDescription
            }
        }
    }

    /// Export only the portable training objective. The source skeleton and
    /// frames remain in the replay. The trainer never needs to reopen them.
    public static func writeDraft(_ summary: Summary, folder: URL, character name: String) throws {
        guard supports(name) else { throw BipedError("Unsupported reference target.") }
        guard let stride = summary.stride else { throw BipedError(summary.strideIssue ?? "No complete stride.") }
        var config = try RunConfiguration.defaults(character: .builtIn(name: name, options: [:]))
        config.environment.referenceStride = stride
        try config.validate(evaluatorAvailable: true)
        let fm = FileManager.default
        let stage = folder.deletingLastPathComponent().appendingPathComponent(".draft-\(UUID().uuidString)")
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: stage) }
        let url = RunLayout.url(RunLayout.configuration, in: stage)
        try config.write(to: url)
        let reopened = try RunConfiguration.read(from: url)
        guard reopened.environment.referenceStride == stride else { throw BipedError("Incomplete training draft.") }
        try reopened.validate(evaluatorAvailable: true)
        try fm.moveItem(at: stage, to: folder)
    }

    @discardableResult
    public static func write(source: URL, folder: URL, character name: String = CharacterRegistry.defaultName) throws -> Int {
        guard supports(name) else { throw BipedError("This character has no reference mapping.") }
        let fm = FileManager.default
        guard !fm.fileExists(atPath:folder.path) else { throw BipedError("Choose a new folder for the reference.") }
        let bytes = try Data(contentsOf:source,options:.mappedIfSafe)
        let ref = try MotionReference.read(bytes)
        let character = try EvaluationCharacters.resolve(name)
        let model = try character.makeModel()
        let env = try BipedVectorEnvironment(model:model,roles:character.roles,environmentCount:1,threadCount:1)
        let instance = env.instance(0)
        let recorder = EvaluationRecorder(url:RunLayout.url(RunLayout.recording,in:folder))
        try recorder.prepare(model:model)
        let mapping = try ReferencePoseMapping(model: model, chains: ref.chains)
        let basis = MotionReference.RotationBasis(ref)
        let root = instance.topology.freeQposAddress
        var start = 0
        for (segment,end) in ref.clipEndExclusive.enumerated() {
            recorder.beginSegment("Reference \(segment+1)")
            let first = ref.poses[start]
            for i in start..<end {
                let row = ref.poses[i], q = basis.rotations(row)
                let values = instance.data.qpos
                values[root] = Double(row[2]-first[2])
                values[root+1] = Double(first[0]-row[0])
                values[root+2] = character.nominalHeight + Double(row[1]-first[1])
                values[root+3] = q[0].real
                for k in 0..<3 { values[root+4+k] = q[0].imag[k] }
                for (address,angle) in zip(mapping.positionAddresses,mapping.angles(q)) { values[address] = angle }
                instance.data.time = Double(i-start)/Double(ref.fps)
                instance.data.forward()
                try recorder.record(env,index:0,command:.zero)
            }
            start = end
        }
        let config = try RunConfiguration.defaults(character:.builtIn(name:name,options:[:]))
        try fm.createDirectory(at:folder,withIntermediateDirectories:false)
        var complete = false
        defer { if !complete { try? fm.removeItem(at: folder) } }
        try bytes.write(to:folder.appendingPathComponent("reference.nbref"),options:.withoutOverwriting)
        _ = try recorder.finish(evidence: .init(role: "reference", engine: "kinematic", body: name,
                                                characterSHA256: NeuralBipedCommands.characterHash(character.description),
                                                sourceSHA256: RecordingIndex.digest(bytes)))
        try config.write(to:RunLayout.url(RunLayout.configuration,in:folder))
        complete = true
        return ref.poses.count
    }
}

/// Reads a reference pose onto the bundled humanoid's joints: each reference bone's rotation is split, in order,
/// into twists about the axes of the joints it drives, each clamped to its joint's range. The replay importer and
/// reference-state initialisation both use it, so a pose means the same thing to both.
struct ReferencePoseMapping {
    /// Model joint ids and the reference bone each one reads, in the order the twists are taken.
    let bindings: [(joint: Int, source: Int)]
    let positionAddresses: [Int]
    let velocityAddresses: [Int]
    private let axes: [SIMD3<Double>]
    private let combined: [[Int]]
    private let lower: [Double], upper: [Double]

    init(model: MuJoCoModel, chains: [String: [Int]]) throws {
        let m = model.pointer.pointee
        var bindings = [(joint:Int, source:Int)]()
        for side in ["left","right"] {
            for (role, joints) in [("Leg",[["hip_flexion","hip_abduction","hip_internal_rotation"],["knee_flexion"],["ankle_dorsiflexion","ankle_inversion"]]),
                                   ("Arm",[["shoulder_flexion","shoulder_abduction","shoulder_internal_rotation"],["elbow_flexion","forearm_pronation"],["wrist_flexion","wrist_radial_deviation"]])] {
                for (source, names) in zip(chains[side+role] ?? [],joints) {
                    for name in names { bindings.append((try model.requireID(of:.joint,named:side+"_"+name),source)) }
                }
            }
        }
        // Preserve the net rotation through every source vertebra. Minimal has one spine joint group.
        let spine = model.id(of: .joint, named: "spine_flexion") == nil ? ["lumbar","thoracic"] : ["spine"]
        var groups = [[Int]]()
        for (role,prefixes) in [("spine",spine), ("neck",["neck"])] {
            let chain = chains[role] ?? []
            for (index,prefix) in prefixes.enumerated() where index < chain.count {
                let source = chain[index]
                if index == prefixes.count - 1 && index + 1 < chain.count {
                    groups.append(Array(chain[index...]))
                }
                for suffix in ["_flexion","_lateral_bend","_rotation"] {
                    bindings.append((try model.requireID(of:.joint,named:prefix+suffix),source))
                }
            }
        }
        try checkReferenceHinges(bindings.map(\.joint), model: model)
        self.combined = groups
        self.bindings = bindings
        positionAddresses = bindings.map { Int(m.jnt_qposadr[$0.joint]) }
        velocityAddresses = bindings.map { Int(m.jnt_dofadr[$0.joint]) }
        axes = bindings.map { SIMD3(m.jnt_axis[3*$0.joint],m.jnt_axis[3*$0.joint+1],m.jnt_axis[3*$0.joint+2]) }
        lower = bindings.map { m.jnt_range[2*$0.joint] }
        upper = bindings.map { m.jnt_range[2*$0.joint+1] }
    }

    /// Joint angles for one pose (`MotionReference.RotationBasis.rotations`), in `bindings` order.
    func angles(_ rotations: [simd_quatd]) -> [Double] {
        var remaining = rotations, result = [Double]()
        for group in combined {
            for j in group.dropFirst() { remaining[group[0]] = remaining[group[0]] * rotations[j] }
        }
        result.reserveCapacity(bindings.count)
        for (k,(_,source)) in bindings.enumerated() {
            let axis = axes[k], r = remaining[source]
            let twist = 2 * atan2(simd_dot(r.imag,axis),r.real)
            let angle = min(upper[k],max(lower[k],atan2(sin(twist),cos(twist))))
            result.append(angle)
            remaining[source] = simd_quatd(angle:-angle,axis:axis) * r
        }
        return result
    }
}

/// A phase-independent, opt-in training objective. Score both support orders so
/// that mirrored observations receive the same score. Never supplies joint targets
/// to the simulator or to the evaluation policy.
public struct ReferenceStride: Codable, Sendable, Equatable {
    struct Sample: Codable, Sendable, Equatable {
        let angles: SIMD4<Double>
        let speeds: SIMD4<Double>
    }
    let samples: [Sample]
    fileprivate init(samples: [Sample]) { self.samples = samples }

    fileprivate static let jointNames = ["left_hip_flexion", "left_knee_flexion", "right_hip_flexion", "right_knee_flexion"]

    // The draft body can change after review. Check each distinct set of bundled
    // joint limits once per candidate, using the same ranges supplied to MuJoCo.
    private static let nativeLimits = Result<[[CharacterDescription.Limits]], any Error> {
        var ranges = [[CharacterDescription.Limits]]()
        for body in CharacterRegistry.builtIns where ReferencePlayback.supports(body.name) {
            let description = try body.make([:])
            let limits = try jointNames.map { name in
                guard let range = description.joints.first(where: { $0.name == name })?.range else {
                    throw BipedError("Missing reference joint limits for \(name) on \(body.name).")
                }
                return range
            }
            if !ranges.contains(limits) { ranges.append(limits) }
        }
        return ranges
    }

    fileprivate func bounded(by limits: [CharacterDescription.Limits]) -> Self {
        let mapped = samples.map { sample in
            var a = sample.angles, s = sample.speeds
            for (i, limit) in limits.enumerated() {
                let next = min(limit.upper, max(limit.lower, a[i] + s[i] / 60))
                a[i] = min(limit.upper, max(limit.lower, a[i]))
                s[i] = (next - a[i]) * 60
            }
            return Sample(angles: a, speeds: s)
        }
        return Self(samples: mapped)
    }

    public init(from source: URL) throws {
        let ref = try MotionReference.read(Data(contentsOf:source,options:.mappedIfSafe))
        try self.init(motion:ref)
    }

    /// Keep the review range, training guide and reference starting poses on the same step.
    static func firstUsableCycle(in ref: MotionReference) throws -> (frames: Range<Int>, stride: Self) {
        try ref.validate()
        let ranges = try nativeLimits.get()
        let basis = MotionReference.RotationBasis(ref)
        func touchdown(_ i: Int, _ foot: Int) -> Bool {
            ref.contacts[i] & foot != 0 && ref.contacts[i - 1] & foot == 0
        }
        var start = 0
        var issue: BipedError?
        for end in ref.clipEndExclusive {
            var previous: Int?
            for i in (start + 1)..<end where touchdown(i, 1) {
                defer { previous = i }
                guard let old = previous, (18...150).contains(i - old),
                      ((old + 1)..<i).contains(where: { touchdown($0, 2) }) else { continue }
                do {
                    let candidate = try Self(motion: ref, cycle: old..<i, basis: basis, ranges: ranges)
                    for limits in ranges {
                        let mapped = candidate.bounded(by: limits)
                        try mapped.validate()
                        try mapped.checkPhaseMovement()
                    }
                    return (old..<i, candidate)
                } catch let error as BipedError {
                    // A static lead-in or a bad sample must not hide the next usable step.
                    issue = error
                }
            }
            start = end
        }
        throw issue ?? BipedError("Reference needs one complete left–right–left walking cycle within a single take.")
    }

    init(motion ref: MotionReference) throws {
        self = try Self.firstUsableCycle(in: ref).stride
    }

    private init(motion ref: MotionReference, cycle: Range<Int>, basis: MotionReference.RotationBasis,
                 ranges: [[CharacterDescription.Limits]]) throws {
        guard let left = ref.chains["leftLeg"], let right = ref.chains["rightLeg"] else {
            throw BipedError("Both reference legs need hip, knee and ankle roles.")
        }
        func angles(at i: Int) -> SIMD4<Double> {
            func flex(_ joint: Int) -> Double {
                let q = basis.rotation(ref.poses[i], joint)
                let angle = 2 * atan2(q.imag.y, q.real)
                return atan2(sin(angle),cos(angle))
            }
            return SIMD4(-flex(left[0]), flex(left[1]), -flex(right[0]), flex(right[1]))
        }
        // The guide stores 16 phases, but a reset can start at any source frame.
        // Include the transition into the next landing, never one across a take cut.
        var rows: [Sample] = []
        var a = angles(at: cycle.lowerBound)
        for i in cycle {
            let b = angles(at: i + 1)
            var speed = SIMD4<Double>.zero
            for j in 0..<4 {
                let d = b[j] - a[j]
                speed[j] = atan2(sin(d),cos(d)) * 60
                guard abs(speed[j]) <= 60 else {
                    throw BipedError("Reference hip or knee exceeds 60 rad/s at frame \(i + 1).")
                }
                // Clamping cannot enlarge an ordinary step. Across ±π, the shortest
                // source arc can send a limited hinge from one end stop to the other.
                if abs(d) > .pi {
                    for limits in ranges {
                        let limit = limits[j]
                        let start = min(limit.upper, max(limit.lower, a[j]))
                        let end = min(limit.upper, max(limit.lower, b[j]))
                        guard abs((end - start) * 60) <= 60 else {
                            throw BipedError("Mapped hip or knee exceeds 60 rad/s at frame \(i + 1).")
                        }
                    }
                }
            }
            if i == cycle.lowerBound + rows.count * cycle.count / 16 {
                rows.append(Sample(angles:a,speeds:speed))
            }
            a = b
        }
        samples = rows
        try validate()
    }

    // New imports must still move after clipping. Leave saved settings on their
    // original validation rules so a previously saved run can reopen unchanged.
    private func checkPhaseMovement() throws {
        guard samples.dropFirst().contains(where: { sample in
            (0..<4).contains { abs(sample.angles[$0] - samples[0].angles[$0]) > Double(Float.ulpOfOne) }
        }) else { throw BipedError("Reference stride has no hip or knee movement within the joint limits.") }
    }

    func validate() throws {
        guard samples.count == 16, samples.allSatisfy({ sample in
            (0..<4).allSatisfy { abs(sample.angles[$0]) <= .pi && abs(sample.speeds[$0]) <= 60 }
        }), samples.contains(where:{ abs($0.angles.x - $0.angles.z) > 0.1 }) else {
            throw BipedError("Expected a moving reference stride with finite hip and knee angles and velocities.")
        }
    }

    /// Compare angles in radians and joint rates in rad/s. Velocity distinguishes
    /// passing through a pose from standing still in it.
    func match(angles: SIMD4<Double>, speeds: SIMD4<Double>) -> Double {
        var best = Double.infinity
        for sample in samples {
            let a = (angles - sample.angles) / 0.35
            let v = (speeds - sample.speeds) / 3.0
            best = min(best,(a*a + v*v).sum())
        }
        return exp(-best / 8)
    }
}

/// Free roots and ball joints do not have a one-to-one position and velocity address.
func checkReferenceHinges(_ ids: [Int], model: MuJoCoModel) throws {
    let m = model.pointer.pointee
    guard Set(ids).count == ids.count, ids.allSatisfy({ j in
        m.jnt_type[j] == Int32(mjJNT_HINGE.rawValue) && m.jnt_limited[j]
            && m.jnt_range[2*j].isFinite && m.jnt_range[2*j+1].isFinite && m.jnt_range[2*j] < m.jnt_range[2*j+1]
    }) else { throw BipedError("Motion targets require distinct, limited hinge joints.") }
}

struct StrideTracking: Sendable {
    let stride: ReferenceStride
    let positions, velocities: SIMD4<Int>

    init(stride: ReferenceStride, model: MuJoCoModel) throws {
        try stride.validate()
        var limits = [CharacterDescription.Limits]()
        var p = SIMD4<Int>.zero, v = SIMD4<Int>.zero
        let m = model.pointer.pointee
        for (i,name) in ReferenceStride.jointNames.enumerated() {
            let joint = try model.requireID(of:.joint,named:name)
            try checkReferenceHinges([joint], model: model)
            limits.append(.init(m.jnt_range[2*joint], m.jnt_range[2*joint+1]))
            p[i] = Int(m.jnt_qposadr[joint])
            v[i] = Int(m.jnt_dofadr[joint])
        }
        self.stride = stride.bounded(by: limits)
        try self.stride.validate()
        positions = p
        velocities = v
    }

    func multiplier(_ data: MuJoCoData) -> Double {
        let p = data.qpos, v = data.qvel
        let a = SIMD4(p[positions.x],p[positions.y],p[positions.z],p[positions.w])
        let s = SIMD4(v[velocities.x],v[velocities.y],v[velocities.z],v[velocities.w])
        let direct = stride.match(angles:a,speeds:s)
        let mirrored = stride.match(angles:SIMD4(a.z,a.w,a.x,a.y),speeds:SIMD4(s.z,s.w,s.x,s.y))
        return 0.7 + 0.3 * max(direct,mirrored)
    }
}
