import Foundation
import Synchronization
import simd

/// Which body the stage draws for a human-shaped character.
enum StageBodyStyle: String, CaseIterable, Identifiable, Sendable {
    /// Rigid, articulated panels on the same 18 links as the modelled bodies.
    case mannequin
    /// A modelled human body (see `Resources/Bodies/PROVENANCE.md`), fitted to the character's skeleton.
    case male, female
    /// The body the app generates from the character's collision shapes.
    case generated

    var id: String { rawValue }

    var title: String {
        switch self {
        case .mannequin: String(localized: "Studio mannequin")
        case .male: "Blender Studio · Male"
        case .female: "Blender Studio · Female"
        case .generated: "Neutral mannequin"
        }
    }
}

/// A modelled human body in its own A-pose, with its joints and skin weights, read from a `.nbsbody` file.
/// Stage axes: x forward, y up, the figure's left at -z; metres; soles on y = 0.
///
/// File layout (little-endian): `NBSBODY1`; vertex, triangle and bone counts and a zero (UInt32 each); per bone its
/// start and end (six Float32); positions (three Float32 a vertex); bones (four UInt8 a vertex, the fourth unused);
/// weights (four UInt8 a vertex, the first three sum to 255); triangles (three UInt16 each).
struct StageBodyAsset: Sendable {
    /// The bones, in file order.
    enum Bone: Int, CaseIterable, Sendable {
        case pelvis, abdomen, chest, head
        case upperArmL, forearmL, handL, upperArmR, forearmR, handR
        case thighL, shankL, footL, toesL, thighR, shankR, footR, toesR

        var role: StageSkinRole {
            switch self {
            case .pelvis: .pelvis
            case .abdomen: .abdomen
            case .chest: .chest
            case .head: .head
            case .upperArmL, .upperArmR: .upperArm
            case .forearmL, .forearmR: .forearm
            case .handL, .handR: .hand
            case .thighL, .thighR: .thigh
            case .shankL, .shankR: .shank
            case .footL, .footR: .foot
            case .toesL, .toesR: .toes
            }
        }

        /// Nil on the midline.
        var isLeft: Bool? {
            switch self {
            case .pelvis, .abdomen, .chest, .head: nil
            case .upperArmL, .forearmL, .handL, .thighL, .shankL, .footL, .toesL: true
            default: false
            }
        }

        /// The bone whose body takes over when the character has no body for this one; nil when the character
        /// must have it.
        var fallback: Bone? {
            switch self {
            case .abdomen: .pelvis
            case .handL: .forearmL
            case .handR: .forearmR
            case .toesL: .footL
            case .toesR: .footR
            default: nil
            }
        }
    }

    static let influences = 3

    var positions: [SIMD3<Float>]
    /// Per vertex, `influences` bones, heaviest first, and their weights (which sum to 1).
    var bones: [UInt8]
    var weights: [Float]
    var indices: [UInt32]
    /// Per bone, where it starts (its joint) and ends.
    var heads: [SIMD3<Float>]
    var tails: [SIMD3<Float>]
    /// The eyeballs and, per vertex, how open it is to its surroundings (1 is fully open); filled by
    /// `prepareShading()`, empty until then.
    var eyes: [Eye] = []
    var openness: [Float] = []
    var coatings: [SIMD2<Float>] = []

    func head(_ b: Bone) -> SIMD3<Float> { heads[b.rawValue] }
    func tail(_ b: Bone) -> SIMD3<Float> { tails[b.rawValue] }

    init?(data: Data) {
        let magic = Array("NBSBODY1".utf8)
        let boneCount = Bone.allCases.count
        guard data.count >= 24, Array(data.prefix(8)) == magic else { return nil }
        let parsed: StageBodyAsset? = data.withUnsafeBytes { raw in
            func u32(_ o: Int) -> Int { Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt32.self))) }
            func f32(_ o: Int) -> Float { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt32.self))) }
            func vector(_ o: Int) -> SIMD3<Float> { SIMD3(f32(o), f32(o + 4), f32(o + 8)) }
            let n = u32(8), t = u32(12)
            guard u32(16) == boneCount, n > 0, n <= 65_536, t > 0, t <= 1_000_000,
                  raw.count == 24 + boneCount * 24 + n * 20 + t * 6 else { return nil }
            var o = 24
            var heads: [SIMD3<Float>] = [], tails: [SIMD3<Float>] = []
            for _ in 0..<boneCount { heads.append(vector(o)); tails.append(vector(o + 12)); o += 24 }
            var positions = [SIMD3<Float>](repeating: .zero, count: n)
            for i in 0..<n { positions[i] = vector(o); o += 12 }
            var bones = [UInt8](repeating: 0, count: n * Self.influences)
            for i in 0..<n {
                for s in 0..<Self.influences { bones[i * Self.influences + s] = raw[o + s] }
                o += 4
            }
            var weights = [Float](repeating: 0, count: n * Self.influences)
            for i in 0..<n {
                for s in 0..<Self.influences { weights[i * Self.influences + s] = Float(raw[o + s]) / 255 }
                o += 4
            }
            var indices = [UInt32](repeating: 0, count: t * 3)
            for i in 0..<(t * 3) {
                indices[i] = UInt32(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt16.self)))
                o += 2
            }
            guard positions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
                  (heads + tails).allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
                  bones.allSatisfy({ Int($0) < boneCount }), indices.allSatisfy({ Int($0) < n }) else { return nil }
            return StageBodyAsset(positions: positions, bones: bones, weights: weights, indices: indices, heads: heads, tails: tails)
        }
        guard let parsed else { return nil }
        self = parsed
    }

    private init(positions: [SIMD3<Float>], bones: [UInt8], weights: [Float], indices: [UInt32],
                 heads: [SIMD3<Float>], tails: [SIMD3<Float>]) {
        self.positions = positions
        self.bones = bones
        self.weights = weights
        self.indices = indices
        self.heads = heads
        self.tails = tails
    }

    // MARK: Bundled bodies

    /// Where the body files live: `<resources>/Bodies` in the app, the repository's `Resources/Bodies` in a
    /// development build.
    static var bundledDirectory: URL? {
        if let url = Bundle.main.resourceURL?.appendingPathComponent("Bodies"), FileManager.default.fileExists(atPath: url.path) { return url }
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Resources/Bodies")
        return FileManager.default.fileExists(atPath: source.path) ? source : nil
    }

    private static let cache = Mutex<[StageBodyStyle: StageBodyAsset]>([:])

    /// The bundled body for a style, read once; nil for `.generated` and when the file is missing or unreadable.
    static func bundled(_ style: StageBodyStyle) -> StageBodyAsset? {
        guard style != .generated else { return nil }
        if let hit = cache.withLock({ $0[style] }) { return hit }
        guard let url = bundledDirectory?.appendingPathComponent("\(style.rawValue).nbsbody"),
              let data = try? Data(contentsOf: url), var asset = StageBodyAsset(data: data) else { return nil }
        let baked = try? Data(contentsOf: url.deletingPathExtension().appendingPathExtension("nbsshade"))
        if style == .mannequin {
            guard let baked, let coatings = StageSkinShading.coatings(baked, count: asset.positions.count) else { return nil }
            asset.coatings = coatings
        } else {
            asset.prepareShading(baked: baked)
        }
        cache.withLock { $0[style] = asset }
        return asset
    }
}

/// Fits a modelled body to a character: each part of the body is scaled to the character's own bone lengths, joint
/// widths and limb thicknesses, then bound to the character's bodies with the body's skin weights.
///
/// The fit is made in the modelled body's pose. The character's skeleton is put into that pose first (arms out,
/// legs a little apart, feet turned out), so that posing the character back to its own stance carries the mesh with
/// it: the feet then point forward and stand on the collision soles.
enum StageBodyFit {
    typealias Bone = StageBodyAsset.Bone

    /// How far a limb's thickness may depart from the body's own proportions, as a factor of its length scale.
    static let girthRange: ClosedRange<Float> = 0.85...1.3

    /// Nil when the character lacks a body the fit needs: a pelvis, a chest, a head, and both upper arms, forearms,
    /// thighs, shanks and feet.
    static func skin(asset: StageBodyAsset, plan: StageScenePlan, skeleton k: StageSkeleton) -> StageSkin? {
        let n = plan.bodyCount
        let zero = k.zeroPosition
        let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var order = [k.root]
        var next = 0
        while next < order.count { order.append(contentsOf: k.children[order[next]]); next += 1 }

        // The character's body for each bone: the first of its role and side, counting out from the root.
        let rootZ = zero[k.root].z
        var target = [Int?](repeating: nil, count: Bone.allCases.count)
        for bone in Bone.allCases {
            target[bone.rawValue] = order.first { b in
                guard k.roles[b] == bone.role else { return false }
                guard let left = bone.isLeft else { return true }
                let z = zero[b].z - rootZ
                return abs(z) > 0.01 && (z < 0) == left
            }
        }
        // A spine of several bodies none of which is called a chest: the highest is the chest, the lowest the
        // abdomen.
        if target[Bone.chest.rawValue] == nil {
            let spine = order.filter { k.roles[$0] == .abdomen }
            if spine.count >= 2, let top = spine.max(by: { zero[$0].y < zero[$1].y }), let bottom = spine.min(by: { zero[$0].y < zero[$1].y }) {
                target[Bone.chest.rawValue] = top
                target[Bone.abdomen.rawValue] = bottom
            }
        }
        var own = [Bool](repeating: true, count: Bone.allCases.count)
        for bone in Bone.allCases where target[bone.rawValue] == nil {
            guard let fallback = bone.fallback, let b = target[fallback.rawValue] else { return nil }
            target[bone.rawValue] = b
            own[bone.rawValue] = false
        }
        func body(_ bone: Bone) -> Int { target[bone.rawValue]! }

        // The collision shapes of each body, as a box in the zero pose.
        var lo = [SIMD3<Float>](repeating: SIMD3(repeating: .infinity), count: n)
        var hi = [SIMD3<Float>](repeating: SIMD3(repeating: -.infinity), count: n)
        var shapes = [[StageShapePlan]](repeating: [], count: n)
        for s in plan.shapes {
            shapes[s.bodyIndex].append(s)
            let b = StageSkin.volume(for: s, bodyPosition: zero[s.bodyIndex], bodyOrientation: identity, inset: 1).bounds
            lo[s.bodyIndex] = simd_min(lo[s.bodyIndex], b.lo)
            hi[s.bodyIndex] = simd_max(hi[s.bodyIndex], b.hi)
        }
        func center(_ b: Int) -> SIMD3<Float> { lo[b].x.isFinite ? (lo[b] + hi[b]) / 2 : zero[b] }
        /// Where a body's bone ends: the next bone's joint, else twice as far as the middle of its shapes.
        func end(_ bone: Bone, next: Bone) -> SIMD3<Float> {
            let b = body(bone)
            if own[next.rawValue] { return zero[body(next)] }
            return zero[b] + (center(b) - zero[b]) * 2
        }
        func unit(_ v: SIMD3<Float>) -> SIMD3<Float>? {
            let l = simd_length(v)
            return l > 1e-5 && l.isFinite ? v / l : nil
        }

        struct Side {
            let upperArm, forearm, hand, thigh, shank, foot, toes: Bone
        }
        let sides = [Side(upperArm: .upperArmL, forearm: .forearmL, hand: .handL, thigh: .thighL, shank: .shankL, foot: .footL, toes: .toesL),
                     Side(upperArm: .upperArmR, forearm: .forearmR, hand: .handR, thigh: .thighR, shank: .shankR, foot: .footR, toes: .toesR)]

        // The character in the modelled body's pose. A limb bone turns the shortest way from where its parent
        // leaves it to the modelled bone's direction; a leg first turns out with the modelled foot, and the foot
        // itself only turns about the vertical, so the sole stays level.
        var turned: [Int: simd_quatf] = [:]
        var lengths = [Float](repeating: 1, count: Bone.allCases.count)
        for s in sides {
            func aim(_ bone: Bone, next: Bone, from parent: simd_quatf) -> simd_quatf? {
                let reach = end(bone, next: next) - zero[body(bone)]
                guard let d0 = unit(reach), let da = unit(asset.tail(bone) - asset.head(bone)) else { return nil }
                lengths[bone.rawValue] = simd_length(reach) / simd_length(asset.tail(bone) - asset.head(bone))
                return simd_quatf(from: parent.act(d0), to: da) * parent
            }
            var flat = asset.tail(s.foot) - asset.head(s.foot)
            flat.y = 0
            guard let footDirection = unit(flat) else { return nil }
            let yaw = simd_quatf(from: SIMD3(1, 0, 0), to: footDirection)
            guard let thigh = aim(s.thigh, next: s.shank, from: yaw), let shank = aim(s.shank, next: s.foot, from: thigh),
                  let upperArm = aim(s.upperArm, next: s.forearm, from: identity),
                  let forearm = aim(s.forearm, next: s.hand, from: upperArm) else { return nil }
            turned[body(s.thigh)] = thigh
            turned[body(s.shank)] = shank
            turned[body(s.foot)] = yaw
            if own[s.toes.rawValue] { turned[body(s.toes)] = yaw }
            turned[body(s.upperArm)] = upperArm
            turned[body(s.forearm)] = forearm
            if own[s.hand.rawValue] {
                let h = body(s.hand)
                if let d0 = unit(center(h) - zero[h]), let da = unit(asset.tail(s.hand) - asset.head(s.hand)) {
                    turned[h] = simd_quatf(from: forearm.act(d0), to: da) * forearm
                }
            }
        }
        var bindPosition = zero
        var bindOrientation = [simd_quatf](repeating: identity, count: n)
        for b in order {
            if let p = k.parent[b] {
                bindPosition[b] = bindPosition[p] + bindOrientation[p].act(zero[b] - zero[p])
                bindOrientation[b] = bindOrientation[p]
            }
            if let q = turned[b] { bindOrientation[b] = q }
        }

        // Measurements of the modelled body: each limb's thickness about its middle, and each foot's extents.
        let primary = (0..<asset.positions.count).map { Bone(rawValue: Int(asset.bones[$0 * StageBodyAsset.influences]))! }
        func thickness(_ bone: Bone) -> Float {
            let a = asset.head(bone), axis = asset.tail(bone) - a
            let length = simd_length(axis), d = axis / length
            var sum: Float = 0, count: Float = 0
            for (i, p) in asset.positions.enumerated() where primary[i] == bone {
                let q = p - a, t = simd_dot(q, d)
                if t > length * 0.3, t < length * 0.7 { sum += simd_length(q - d * t); count += 1 }
            }
            return count > 0 ? sum / count : 0.05
        }

        // The trunk: one map for pelvis, abdomen and chest, which puts the modelled hip joints and shoulders on the
        // character's, with the width passing from the hip ratio to the shoulder ratio between them.
        let hipsA = asset.head(.pelvis)
        let shouldersA = (asset.head(.upperArmL) + asset.head(.upperArmR)) / 2
        let hipsC = (zero[body(.thighL)] + zero[body(.thighR)]) / 2
        let shouldersC = (zero[body(.upperArmL)] + zero[body(.upperArmR)]) / 2
        let trunkA = shouldersA.y - hipsA.y, trunkC = shouldersC.y - hipsC.y
        guard trunkA > 0.1, trunkC > 0.05 else { return nil }
        let vertical = trunkC / trunkA
        func ratio(_ c: Float, _ a: Float) -> Float { a > 0.01 && c > 0.01 ? min(max(c / a, vertical * 0.75), vertical * 1.35) : vertical }
        let hipRatio = ratio(abs(zero[body(.thighL)].z - zero[body(.thighR)].z), abs(asset.head(.thighL).z - asset.head(.thighR).z))
        let shoulderRatio = ratio(abs(zero[body(.upperArmL)].z - zero[body(.upperArmR)].z), abs(asset.head(.upperArmL).z - asset.head(.upperArmR).z))
        let depth = (vertical + (hipRatio + shoulderRatio) / 2) / 2
        func trunk(_ p: SIMD3<Float>) -> SIMD3<Float> {
            let t = (p.y - hipsA.y) / trunkA
            let lean = min(max(t, -0.5), 1.3), across = min(max(t, 0), 1)
            return SIMD3(simd_mix(hipsC.x, shouldersC.x, lean) + (p.x - simd_mix(hipsA.x, shouldersA.x, lean)) * depth,
                         hipsC.y + (p.y - hipsA.y) * vertical,
                         hipsC.z + (p.z - hipsA.z) * simd_mix(hipRatio, shoulderRatio, across))
        }

        typealias Map = (SIMD3<Float>) -> SIMD3<Float>
        var maps = [Map?](repeating: nil, count: Bone.allCases.count)
        for bone in [Bone.pelvis, .abdomen, .chest] { maps[bone.rawValue] = trunk }

        // The head keeps its shape at the trunk's scale, with its crown at the top of the character's head shapes
        // (where the character has its own neck joint, the neck stretches between them).
        let crownA = asset.tail(.head)
        let crownC: SIMD3<Float> = hi[body(.head)].y.isFinite
            ? SIMD3(center(body(.head)).x, hi[body(.head)].y, zero[body(.head)].z)
            : zero[body(.head)] + (crownA - asset.head(.head)) * vertical
        let headScale = vertical
        // Below the jaw the head passes into the trunk's map, so the neck spans whatever lies between them.
        let neckA = asset.head(.head).y, jawA = neckA + (crownA.y - neckA) * 0.3
        maps[Bone.head.rawValue] = { p in
            let t = min(max((p.y - neckA) / (jawA - neckA), 0), 1)
            return simd_mix(trunk(p), crownC + (p - crownA) * headScale, SIMD3(repeating: t * t * (3 - 2 * t)))
        }

        var girths = [Float](repeating: 1, count: Bone.allCases.count)
        for s in sides {
            // A limb bone: stretched along itself to the character's length, and across to its thickness.
            for bone in [s.upperArm, s.forearm, s.thigh, s.shank] {
                let a = asset.head(bone), c = bindPosition[body(bone)]
                let d = simd_normalize(asset.tail(bone) - a)
                let along = lengths[bone.rawValue]
                let wanted = StageAnatomy.limbRadius(shapes: shapes[body(bone)]) / thickness(bone)
                let across = wanted > 0 ? min(max(wanted, along * girthRange.lowerBound), along * girthRange.upperBound) : along
                girths[bone.rawValue] = across
                maps[bone.rawValue] = { p in
                    let q = p - a, t = simd_dot(q, d)
                    return c + d * (t * along) + (q - d * t) * across
                }
            }
            // The hand keeps its shape, at the wrist's thickness. Without a hand body it goes with the forearm.
            if own[s.hand.rawValue] {
                let a = asset.head(s.hand), c = bindPosition[body(s.hand)], scale = girths[s.forearm.rawValue]
                maps[s.hand.rawValue] = { c + ($0 - a) * scale }
            } else {
                maps[s.hand.rawValue] = maps[s.forearm.rawValue]
            }
            // The foot: scaled along its own direction to the character's heel and toe, and in height so that the
            // sole lands on the collision sole.
            let foot = body(s.foot), toes = body(s.toes)
            let ankleA = asset.head(s.foot)
            var flat = asset.tail(s.foot) - ankleA
            flat.y = 0
            let forward = simd_normalize(flat), sideways = simd_cross(forward, SIMD3(0, 1, 0))
            var front: Float = 0.01, back: Float = 0.01, half: Float = 0.01, sole = ankleA.y
            for (i, p) in asset.positions.enumerated() where primary[i] == s.foot || primary[i] == s.toes {
                let q = p - ankleA
                front = max(front, simd_dot(q, forward)); back = max(back, -simd_dot(q, forward))
                half = max(half, abs(simd_dot(q, sideways))); sole = min(sole, p.y)
            }
            let ankleC = zero[foot]
            let soleC = min(lo[foot].y, lo[toes].y), toeC = max(hi[foot].x, hi[toes].x), heelC = lo[foot].x
            let halfC = (hi[foot].z - lo[foot].z) / 2
            guard soleC.isFinite, toeC.isFinite, heelC.isFinite, ankleA.y - sole > 0.01 else { return nil }
            let rise = max(ankleC.y - soleC, 0.01) / (ankleA.y - sole)
            let ahead = max(toeC - ankleC.x, 0.02) / front
            let behind = min(max(max(ankleC.x - heelC, 0.01) / back, ahead * 0.6), ahead * 1.6)
            let wide = min(max(halfC / half, ahead * 0.75), ahead * 1.3)
            let c = bindPosition[foot]
            let footMap: Map = { p in
                let q = p - ankleA, t = simd_dot(q, forward), w = simd_dot(q, sideways)
                return c + forward * (t * (t >= 0 ? ahead : behind)) + SIMD3(0, q.y * rise, 0) + sideways * (w * wide)
            }
            maps[s.foot.rawValue] = footMap
            maps[s.toes.rawValue] = footMap
        }

        // Every vertex: where its bones' maps put it, blended by its weights, then bound to those bones' bodies.
        let count = asset.positions.count
        let slots = StageBodyAsset.influences
        var fitted = [SIMD3<Float>](repeating: .zero, count: count)
        for i in 0..<count {
            var p = SIMD3<Float>.zero
            for s in 0..<slots {
                let w = asset.weights[i * slots + s]
                if w > 0, let map = maps[Int(asset.bones[i * slots + s])] { p += map(asset.positions[i]) * w }
            }
            fitted[i] = p
        }
        var normals = [SIMD3<Float>](repeating: .zero, count: count)
        var spread = [Float](repeating: 0, count: count)
        for t in stride(from: 0, to: asset.indices.count, by: 3) {
            let a = Int(asset.indices[t]), b = Int(asset.indices[t + 1]), c = Int(asset.indices[t + 2])
            let face = simd_cross(fitted[b] - fitted[a], fitted[c] - fitted[a])
            normals[a] += face; normals[b] += face; normals[c] += face
            let area = simd_length(face)
            spread[a] += area; spread[b] += area; spread[c] += area
        }
        // Where the surface folds back on itself (the corner of an eye or of the mouth, a nostril, between toes)
        // the faces about a vertex cancel and their sum points anywhere. Such a vertex takes its normal from its
        // neighbours instead, and is shaded as a crease.
        var firmness = [Float](repeating: 1, count: count)
        for i in 0..<count {
            let length = simd_length(normals[i])
            firmness[i] = spread[i] > 0 ? StageGeometry.smoothstep(0.3, 0.75, length / spread[i]) : 0
            normals[i] = length > 0 ? normals[i] / length : .zero
        }
        for _ in 0..<4 {
            var around = [SIMD3<Float>](repeating: .zero, count: count)
            for t in stride(from: 0, to: asset.indices.count, by: 3) {
                let a = Int(asset.indices[t]), b = Int(asset.indices[t + 1]), c = Int(asset.indices[t + 2])
                let na = normals[a] * firmness[a], nb = normals[b] * firmness[b], nc = normals[c] * firmness[c]
                around[a] += nb + nc; around[b] += na + nc; around[c] += na + nb
            }
            for i in 0..<count where firmness[i] < 1 {
                if let blended = unit(normals[i] * firmness[i] + (unit(around[i]) ?? .zero) * (1 - firmness[i])) { normals[i] = blended }
            }
        }
        // Shading: openness on the body; on an eyeball, the angle from straight ahead, and a normal straight out
        // from its centre.
        var shade = [SIMD2<Float>](repeating: StageSkinShading.open, count: count)
        if asset.coatings.count == count {
            shade = asset.coatings
        } else if asset.openness.count == count {
            for i in 0..<count { shade[i] = SIMD2(asset.openness[i] * firmness[i], StageSkinShading.skinRow) }
            for eye in asset.eyes {
                guard let first = eye.vertices.first, let map = maps[Int(asset.bones[first * slots])] else { continue }
                let center = map(eye.center)
                for i in eye.vertices {
                    let out = (asset.positions[i] - eye.center) / eye.radius
                    shade[i] = StageSkinShading.eye(angle: acos(min(max(out.x, -1), 1)), openness: asset.openness[i])
                    normals[i] = fitted[i] - center
                }
            }
        }
        var bodies = [Int32](repeating: 0, count: count * StageSkin.influences)
        var weights = [Float](repeating: 0, count: count * StageSkin.influences)
        var localPositions = [SIMD3<Float>](repeating: .zero, count: count * StageSkin.influences)
        var localNormals = [SIMD3<Float>](repeating: .zero, count: count * StageSkin.influences)
        let inverse = bindOrientation.map(\.inverse)
        var reach: Float = 0
        var chain = [Float](repeating: 0, count: n)
        for b in order { if let p = k.parent[b] { chain[b] = chain[p] + simd_length(zero[b] - zero[p]) } }
        for i in 0..<count {
            let normal = unit(normals[i]) ?? SIMD3(0, 1, 0)
            for s in 0..<min(slots, StageSkin.influences) {
                let w = asset.weights[i * slots + s]
                guard w > 0 else { continue }
                let b = body(Bone(rawValue: Int(asset.bones[i * slots + s]))!)
                let o = i * StageSkin.influences + s
                bodies[o] = Int32(b)
                weights[o] = w
                localPositions[o] = inverse[b].act(fitted[i] - bindPosition[b])
                localNormals[o] = inverse[b].act(normal)
                reach = max(reach, chain[b] + simd_length(localPositions[o]))
            }
        }
        return StageSkin(vertexCount: count, indices: asset.indices, bodies: bodies, weights: weights,
                         localPositions: localPositions, localNormals: localNormals, root: k.root, reach: reach, shade: shade)
    }
}
