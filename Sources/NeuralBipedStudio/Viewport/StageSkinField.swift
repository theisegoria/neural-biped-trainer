import Foundation
import simd

// The figure's body as one continuous surface.
//
// The stage is told only body names, each body's collision shapes, and a pose per frame. From those it builds a
// skin: it works out which body hangs from which, lays anatomical volumes over the collision shapes (tapered limbs,
// muscle masses, a rib cage, a head with a jaw, hands and feet), blends them into one implicit surface, turns that
// into a mesh, and binds every vertex to the bodies near it. Each frame the vertices are moved with their bodies.
// A body whose name is not recognised keeps its collision shapes, blended into the same surface, so any character
// gets a skin; the anatomy is added where the names allow it.

/// One volume of the body's implicit surface, in stage axes (x forward, y up, z to the figure's right).
struct StageSkinVolume: Sendable {
    enum Kind: Sendable {
        /// A capsule whose two ends may have different radii.
        case roundCone(a: SIMD3<Float>, b: SIMD3<Float>, ra: Float, rb: Float)
        /// `basis` columns are the ellipsoid's axes; `radii` are along them.
        case ellipsoid(center: SIMD3<Float>, basis: simd_float3x3, radii: SIMD3<Float>)
        /// A box with half extents `half` along the basis columns, its edges rounded by `radius`.
        case roundBox(center: SIMD3<Float>, basis: simd_float3x3, half: SIMD3<Float>, radius: Float)
    }

    var body: Int
    var kind: Kind
    /// Part of the trunk's core, which is blended more widely so the chest, waist and hips read as one mass.
    var isCore = false

    /// Signed distance to the volume's surface: exact for cones and boxes, a close estimate for ellipsoids.
    @inline(__always)
    func distance(_ p: SIMD3<Float>) -> Float {
        switch kind {
        case .roundCone(let a, let b, let r1, let r2):
            let ba = b - a
            let l2 = simd_dot(ba, ba)
            let pa = p - a
            if l2 < 1e-10 { return simd_length(pa) - max(r1, r2) }
            let rr = r1 - r2
            let a2 = l2 - rr * rr
            let il2 = 1 / l2
            let y = simd_dot(pa, ba)
            let z = y - l2
            let x2 = simd_length_squared(pa * l2 - ba * y)
            let y2 = y * y * l2, z2 = z * z * l2
            let k = (rr < 0 ? -1 : 1) * rr * rr * x2
            if (z < 0 ? -1 : 1) * a2 * z2 > k { return (x2 + z2).squareRoot() * il2 - r2 }
            if (y < 0 ? -1 : 1) * a2 * y2 < k { return (x2 + y2).squareRoot() * il2 - r1 }
            return ((x2 * a2 * il2).squareRoot() + y * rr) * il2 - r1
        case .ellipsoid(let c, let basis, let r):
            let q = basis.transpose * (p - c)
            let k0 = simd_length(q / r)
            let k1 = simd_length(q / (r * r))
            if k1 < 1e-9 { return -min(r.x, r.y, r.z) }
            return k0 * (k0 - 1) / k1
        case .roundBox(let c, let basis, let half, let radius):
            let q = simd_abs(basis.transpose * (p - c)) - (half - SIMD3(repeating: radius))
            return simd_length(simd_max(q, .zero)) + min(max(q.x, max(q.y, q.z)), 0) - radius
        }
    }

    /// An axis-aligned box that contains the volume.
    var bounds: (lo: SIMD3<Float>, hi: SIMD3<Float>) {
        switch kind {
        case .roundCone(let a, let b, let ra, let rb):
            return (simd_min(a - ra, b - rb), simd_max(a + ra, b + rb))
        case .ellipsoid(let c, let basis, let r):
            let e = Self.extent(basis, r)
            return (c - e, c + e)
        case .roundBox(let c, let basis, let half, _):
            let e = simd_abs(basis.columns.0) * half.x + simd_abs(basis.columns.1) * half.y + simd_abs(basis.columns.2) * half.z
            return (c - e, c + e)
        }
    }

    private static func extent(_ basis: simd_float3x3, _ r: SIMD3<Float>) -> SIMD3<Float> {
        let x = basis.columns.0 * r.x, y = basis.columns.1 * r.y, z = basis.columns.2 * r.z
        return (x * x + y * y + z * z).squareRoot()
    }

    /// The volume moved rigidly: rotated by `rotation` about `pivot`, then translated by `translation`.
    func moved(rotation: simd_quatf, about pivot: SIMD3<Float>, translation: SIMD3<Float>) -> StageSkinVolume {
        func m(_ p: SIMD3<Float>) -> SIMD3<Float> { rotation.act(p - pivot) + pivot + translation }
        let rm = simd_float3x3(rotation)
        switch kind {
        case .roundCone(let a, let b, let ra, let rb):
            return StageSkinVolume(body: body, kind: .roundCone(a: m(a), b: m(b), ra: ra, rb: rb), isCore: isCore)
        case .ellipsoid(let c, let basis, let r):
            return StageSkinVolume(body: body, kind: .ellipsoid(center: m(c), basis: rm * basis, radii: r), isCore: isCore)
        case .roundBox(let c, let basis, let half, let radius):
            return StageSkinVolume(body: body, kind: .roundBox(center: m(c), basis: rm * basis, half: half, radius: radius), isCore: isCore)
        }
    }
}

/// What a body is anatomically, from its name. `other` keeps its collision shapes.
enum StageSkinRole: Equatable, Sendable {
    case pelvis, abdomen, chest, head, upperArm, forearm, hand, thigh, shank, foot, toes, other

    init(name: String) {
        let w = Set(StageBodyNames.words(name).map(String.init))
        func has(_ words: String...) -> Bool { !w.isDisjoint(with: words) }
        if has("finger", "fingers", "thumb", "index", "middle", "ring", "little", "pinky", "knuckle") { self = .other }
        else if has("toe", "toes") { self = .toes }
        else if has("foot", "feet") { self = .foot }
        else if has("hand", "palm") { self = .hand }
        else if has("forearm", "elbow") || (has("lower") && has("arm")) { self = .forearm }
        else if has("humerus", "shoulder", "arm") { self = .upperArm }
        else if has("thigh", "femur") || (has("upper") && has("leg")) { self = .thigh }
        else if has("shank", "shin", "calf", "tibia") || (has("lower") && has("leg")) { self = .shank }
        else if has("head", "skull") { self = .head }
        else if has("pelvis", "hips", "hip", "root") { self = .pelvis }
        else if has("abdomen", "waist", "lumbar", "belly", "spine") { self = .abdomen }
        else if has("thorax", "chest", "torso", "ribs", "trunk") { self = .chest }
        else { self = .other }
    }
}

/// Which body hangs from which, worked out from the collision shapes and one pose, and the pose the skin is built
/// in: every body unrotated (the character's zero configuration), with the arms and legs spread a little so that
/// surfaces which only touch, such as an arm against the ribs, are not fused.
struct StageSkeleton: Equatable, Sendable {
    var root: Int
    var parent: [Int?]
    var children: [[Int]]
    /// Each body's origin with every body unrotated, the root at the origin.
    var zeroPosition: [SIMD3<Float>]
    var bindPosition: [SIMD3<Float>]
    var bindOrientation: [simd_quatf]
    var roles: [StageSkinRole]

    /// A joint further than this from every other body's shapes means the bodies are not one connected figure.
    static let maximumJointGap: Float = 0.3
    static let armSpread: Float = 0.6
    static let legSpread: Float = 0.12

    /// Nil when the bodies cannot be read as one tree: fewer than two bodies with shapes, a pose that is too
    /// short, or a body that is not near any other. Bodies without shapes, such as MuJoCo's world body, are left
    /// out of the tree.
    init?(plan: StageScenePlan, pose: StagePose) {
        let n = plan.bodyCount
        guard let root = plan.rootBody, n >= 2, pose.bodyCount >= n else { return nil }
        var shapes = [[StageSkinVolume]](repeating: [], count: n)
        for s in plan.shapes {
            shapes[s.bodyIndex].append(StageSkin.core(of: s, bodyPosition: pose.positions[s.bodyIndex],
                                                      bodyOrientation: pose.orientations[s.bodyIndex]))
        }
        let shaped = (0..<n).filter { !shapes[$0].isEmpty }
        guard shaped.count >= 2, !shapes[root].isEmpty else { return nil }
        // A joint sits at the end of its parent's bone. So a body's parent is the body whose middle (a capsule's
        // axis, a sphere's centre, a box's central plane) its origin is nearest to: the forearm for a wrist, even
        // while the hand passes through the thigh.
        func gap(_ child: Int, _ parent: Int) -> Float {
            shapes[parent].map { $0.distance(pose.positions[child]) }.min() ?? .infinity
        }
        var parent = [Int?](repeating: nil, count: n)
        for c in shaped where c != root {
            var best: (parent: Int, distance: Float)?
            for p in shaped where p != c {
                let d = gap(c, p)
                if d < (best?.distance ?? .infinity) { best = (p, d) }
            }
            guard let best, best.distance < Self.maximumJointGap else { return nil }
            parent[c] = best.parent
        }
        // That must be a tree hanging from the root. If two bodies chose each other, grow the tree outward from
        // the root instead, attaching the nearest unattached body each time.
        let isTree = shaped.allSatisfy { start in
            var at = start, steps = 0
            while let p = parent[at], steps <= n { at = p; steps += 1 }
            return at == root && steps <= n
        }
        if !isTree {
            parent = [Int?](repeating: nil, count: n)
            var attached = [Bool](repeating: false, count: n)
            attached[root] = true
            for _ in 1..<shaped.count {
                var best: (child: Int, parent: Int, distance: Float)?
                for c in shaped where !attached[c] {
                    for p in shaped where attached[p] {
                        let d = gap(c, p)
                        if d < (best?.distance ?? .infinity) { best = (c, p, d) }
                    }
                }
                guard let best, best.distance < Self.maximumJointGap else { return nil }
                parent[best.child] = best.parent
                attached[best.child] = true
            }
        }
        var children = [[Int]](repeating: [], count: n)
        for (c, p) in parent.enumerated() { if let p { children[p].append(c) } }
        // Bodies in parent-before-child order.
        var order = [root]
        var next = 0
        while next < order.count { order.append(contentsOf: children[order[next]]); next += 1 }

        var zero = [SIMD3<Float>](repeating: .zero, count: n)
        for b in order.dropFirst() {
            guard let p = parent[b] else { continue }
            zero[b] = zero[p] + pose.orientations[p].inverse.act(pose.positions[b] - pose.positions[p])
        }
        let roles = plan.bodyNames.map(StageSkinRole.init(name:))
        var bindPosition = zero
        var bindOrientation = [simd_quatf](repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: n)
        for b in order {
            if let p = parent[b] {
                bindPosition[b] = bindPosition[p] + bindOrientation[p].act(zero[b] - zero[p])
                bindOrientation[b] = bindOrientation[p]
            }
            let spread: Float
            switch roles[b] {
            case .upperArm: spread = Self.armSpread
            case .thigh: spread = Self.legSpread
            default: spread = 0
            }
            // The figure's left is -z. Turning about +x (forward) by a positive angle swings a hanging limb to -z.
            let side = zero[b].z - zero[root].z
            if spread > 0, abs(side) > 0.01 {
                bindOrientation[b] = simd_quatf(angle: side < 0 ? spread : -spread, axis: SIMD3(1, 0, 0)) * bindOrientation[b]
            }
        }
        self.root = root
        self.parent = parent
        self.children = children
        self.zeroPosition = zero
        self.bindPosition = bindPosition
        self.bindOrientation = bindOrientation
        self.roles = roles
    }
}

/// The skin's mesh and its binding to the bodies.
struct StageSkin: Sendable {
    /// How many bodies move one vertex.
    static let influences = 3

    var vertexCount: Int
    /// Triangle list.
    var indices: [UInt32]
    /// Per vertex, `influences` entries: the body, its weight, and the vertex's position and normal in that body's
    /// frame. Unused entries have weight zero.
    var bodies: [Int32]
    var weights: [Float]
    var localPositions: [SIMD3<Float>]
    var localNormals: [SIMD3<Float>]
    var root: Int
    /// Radius about the root body's origin that holds the figure in any pose.
    var reach: Float
    /// Per vertex, what the material looks up (`StageSkinShading`); empty for plain skin everywhere.
    var shade: [SIMD2<Float>] = []

    /// Blend radius of the implicit surface, in metres: how far apart two volumes still flow into each other.
    static let blend: Float = 0.022
    /// Distance over which a vertex's binding passes from one body to its neighbour at a joint.
    static let jointBlend: Float = 0.045

    // MARK: Volumes

    /// A collision shape as a volume in the world of a body pose. `inset` scales its radius.
    static func volume(for s: StageShapePlan, bodyPosition: SIMD3<Float>, bodyOrientation: simd_quatf, inset: Float) -> StageSkinVolume {
        let c = bodyPosition + bodyOrientation.act(s.localPosition)
        let q = bodyOrientation * s.localOrientation
        switch s.mesh {
        case .capsule(let radius, let cylinderHeight):
            let half = q.act(SIMD3(0, cylinderHeight / 2, 0))
            return StageSkinVolume(body: s.bodyIndex, kind: .roundCone(a: c - half, b: c + half, ra: radius * inset, rb: radius * inset))
        case .sphere(let radius):
            return StageSkinVolume(body: s.bodyIndex, kind: .roundCone(a: c, b: c, ra: radius * inset, rb: radius * inset))
        case .box(let size):
            let half = size / 2
            return StageSkinVolume(body: s.bodyIndex, kind: .roundBox(center: c, basis: simd_float3x3(q), half: half,
                                                                    radius: min(half.x, half.y, half.z) * 0.6))
        }
    }

    /// A collision shape reduced to its middle: a capsule's axis, a sphere's centre, a box shrunk by its thinnest
    /// half extent.
    static func core(of s: StageShapePlan, bodyPosition: SIMD3<Float>, bodyOrientation: simd_quatf) -> StageSkinVolume {
        let c = bodyPosition + bodyOrientation.act(s.localPosition)
        let q = bodyOrientation * s.localOrientation
        switch s.mesh {
        case .capsule(_, let cylinderHeight):
            let half = q.act(SIMD3(0, cylinderHeight / 2, 0))
            return StageSkinVolume(body: s.bodyIndex, kind: .roundCone(a: c - half, b: c + half, ra: 0, rb: 0))
        case .sphere:
            return StageSkinVolume(body: s.bodyIndex, kind: .roundCone(a: c, b: c, ra: 0, rb: 0))
        case .box(let size):
            let half = size / 2
            return StageSkinVolume(body: s.bodyIndex, kind: .roundBox(center: c, basis: simd_float3x3(q),
                                                                    half: half - min(half.x, half.y, half.z), radius: 0))
        }
    }

    /// Every volume of the figure in the bind pose.
    static func volumes(plan: StageScenePlan, skeleton k: StageSkeleton) -> [StageSkinVolume] {
        let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var shapes = [[StageShapePlan]](repeating: [], count: plan.bodyCount)
        for s in plan.shapes { shapes[s.bodyIndex].append(s) }
        let radii = shapes.map(StageAnatomy.limbRadius(shapes:))
        var out: [StageSkinVolume] = []
        for b in 0..<plan.bodyCount where !shapes[b].isEmpty {
            // Built with every body unrotated, then carried into the bind pose with the body.
            let raw = shapes[b].map { volume(for: $0, bodyPosition: k.zeroPosition[b], bodyOrientation: identity, inset: 1) }
            let anatomy = StageAnatomy(body: b, skeleton: k, shapes: shapes[b], raw: raw, radii: radii).volumes()
            for v in anatomy {
                out.append(v.moved(rotation: k.bindOrientation[b], about: k.zeroPosition[b],
                                   translation: k.bindPosition[b] - k.zeroPosition[b]))
            }
        }
        return out
    }

    /// Blend radius among the trunk's core volumes.
    static let coreBlend: Float = 0.07

    /// The surface's field at `p` from `volumes`: the core blended widely, then everything else blended onto it.
    @inline(__always)
    static func surface(_ p: SIMD3<Float>, _ volumes: [StageSkinVolume]) -> Float {
        var core = Float.greatestFiniteMagnitude, d = Float.greatestFiniteMagnitude
        for v in volumes {
            if v.isCore { core = smoothMin(core, v.distance(p), coreBlend) } else { d = smoothMin(d, v.distance(p), blend) }
        }
        return smoothMin(d, core, blend)
    }

    /// Polynomial smooth minimum: the two surfaces flow together within `k` of each other.
    @inline(__always)
    static func smoothMin(_ a: Float, _ b: Float, _ k: Float) -> Float {
        let h = max(k - abs(a - b), 0) / k
        return min(a, b) - h * h * k * 0.25
    }

    // MARK: Building

    /// Mesh resolution in metres. Unoptimised builds run this code about ten times slower, so they use a coarser
    /// mesh to keep the wait for the figure short.
    #if DEBUG
    static let defaultCell: Float = 0.012
    #else
    static let defaultCell: Float = 0.006
    #endif

    /// Builds the skin, or nil when the bodies cannot be read as one figure or the surface is empty.
    /// `cell` is the mesh resolution in metres.
    /// With a modelled `style`, a human-shaped character gets that body fitted to it; any other character, and
    /// `.generated`, gets the body generated from its collision shapes.
    static func build(plan: StageScenePlan, pose: StagePose, style: StageBodyStyle = .generated,
                      cell: Float = StageSkin.defaultCell) -> StageSkin? {
        guard let skeleton = StageSkeleton(plan: plan, pose: pose) else { return nil }
        if let asset = StageBodyAsset.bundled(style), let fitted = StageBodyFit.skin(asset: asset, plan: plan, skeleton: skeleton) {
            return fitted
        }
        return build(plan: plan, skeleton: skeleton, cell: cell)
    }

    /// Bound each dimension before integer conversion, then check the product before allocating.
    static func gridDimensions(extent: SIMD3<Float>, cell: Float) -> (Int, Int, Int)? {
        let limit = 39_999_999
        guard cell.isFinite, cell > 0 else { return nil }
        func dimension(_ length: Float) -> Int? {
            guard let cells = Int(exactly: (length / cell).rounded(.up)), cells >= 2, cells < limit else { return nil }
            return cells + 1
        }
        guard let x = dimension(extent.x), let y = dimension(extent.y), let z = dimension(extent.z),
              x <= limit / y / z else { return nil }
        return (x, y, z)
    }

    static func build(plan: StageScenePlan, skeleton: StageSkeleton, cell h: Float = StageSkin.defaultCell) -> StageSkin? {
        let volumes = volumes(plan: plan, skeleton: skeleton)
        guard !volumes.isEmpty, h > 0 else { return nil }
        let boxes = volumes.map(\.bounds)
        var lo = boxes[0].lo, hi = boxes[0].hi
        for b in boxes {
            guard (0..<3).allSatisfy({ b.lo[$0].isFinite && b.hi[$0].isFinite }) else { return nil }
            lo = simd_min(lo, b.lo)
            hi = simd_max(hi, b.hi)
        }
        let margin = coreBlend + 3 * h
        lo -= margin; hi += margin
        guard let (nx, ny, nz) = gridDimensions(extent: hi - lo, cell: h) else { return nil }

        // The field at every grid point. Space is cut into blocks; a block is evaluated only against the volumes
        // that can reach it, and one that no volume reaches is outside.
        let block = 8
        let count = nx * ny * nz
        let field = UnsafeMutablePointer<Float>.allocate(capacity: count)
        defer { field.deallocate() }
        field.initialize(repeating: 1, count: count)
        let blocksZ = (nz + block - 1) / block
        let reachMargin = coreBlend + h
        nonisolated(unsafe) let fieldPointer = field
        DispatchQueue.concurrentPerform(iterations: blocksZ) { [lo] bz in
            var candidates: [StageSkinVolume] = []
            let z0 = bz * block, z1 = min(z0 + block, nz)
            for y0 in stride(from: 0, to: ny, by: block) {
                let y1 = min(y0 + block, ny)
                for x0 in stride(from: 0, to: nx, by: block) {
                    let x1 = min(x0 + block, nx)
                    let blo = lo + SIMD3(Float(x0), Float(y0), Float(z0)) * h - reachMargin
                    let bhi = lo + SIMD3(Float(x1 - 1), Float(y1 - 1), Float(z1 - 1)) * h + reachMargin
                    candidates.removeAll(keepingCapacity: true)
                    for (i, v) in volumes.enumerated() where all(boxes[i].lo .<= bhi) && all(boxes[i].hi .>= blo) {
                        candidates.append(v)
                    }
                    if candidates.isEmpty { continue }
                    for z in z0..<z1 {
                        for y in y0..<y1 {
                            for x in x0..<x1 {
                                let p = lo + SIMD3(Float(x), Float(y), Float(z)) * h
                                fieldPointer[(z * ny + y) * nx + x] = surface(p, candidates)
                            }
                        }
                    }
                }
            }
        }

        // Surface nets: one vertex in every cell the surface crosses, at the mean of its edge crossings, and one
        // quad around every grid edge the surface crosses.
        let cx = nx - 1, cy = ny - 1, cz = nz - 1
        var cellVertex = [Int32](repeating: -1, count: cx * cy * cz)
        var positions: [SIMD3<Float>] = []
        let corners: [(Int, Int, Int)] = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
        let edges: [(Int, Int)] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        var values = [Float](repeating: 0, count: 8)
        for z in 0..<cz {
            for y in 0..<cy {
                for x in 0..<cx {
                    var inside = 0
                    for (i, c) in corners.enumerated() {
                        let v = field[((z + c.2) * ny + (y + c.1)) * nx + (x + c.0)]
                        values[i] = v
                        if v < 0 { inside += 1 }
                    }
                    if inside == 0 || inside == 8 { continue }
                    var sum = SIMD3<Float>.zero
                    var crossings: Float = 0
                    for (a, b) in edges where (values[a] < 0) != (values[b] < 0) {
                        let t = values[a] / (values[a] - values[b])
                        let pa = SIMD3(Float(corners[a].0), Float(corners[a].1), Float(corners[a].2))
                        let pb = SIMD3(Float(corners[b].0), Float(corners[b].1), Float(corners[b].2))
                        sum += pa + (pb - pa) * t
                        crossings += 1
                    }
                    cellVertex[(z * cy + y) * cx + x] = Int32(positions.count)
                    positions.append(lo + (SIMD3(Float(x), Float(y), Float(z)) + sum / crossings) * h)
                }
            }
        }
        guard positions.count >= 3 else { return nil }
        var indices: [UInt32] = []
        indices.reserveCapacity(positions.count * 6)
        func cell(_ x: Int, _ y: Int, _ z: Int) -> UInt32 { UInt32(cellVertex[(z * cy + y) * cx + x]) }
        func quad(_ a: UInt32, _ b: UInt32, _ c: UInt32, _ d: UInt32, flip: Bool) {
            if flip { indices += [a, c, b, a, d, c] } else { indices += [a, b, c, a, c, d] }
        }
        for z in 1..<cz {
            for y in 1..<cy {
                for x in 1..<cx {
                    let v0 = field[(z * ny + y) * nx + x]
                    let inside0 = v0 < 0
                    if inside0 != (field[(z * ny + y) * nx + x + 1] < 0) {
                        quad(cell(x, y - 1, z - 1), cell(x, y, z - 1), cell(x, y, z), cell(x, y - 1, z), flip: !inside0)
                    }
                    if inside0 != (field[(z * ny + y + 1) * nx + x] < 0) {
                        quad(cell(x - 1, y, z - 1), cell(x - 1, y, z), cell(x, y, z), cell(x, y, z - 1), flip: !inside0)
                    }
                    if inside0 != (field[((z + 1) * ny + y) * nx + x] < 0) {
                        quad(cell(x - 1, y - 1, z), cell(x, y - 1, z), cell(x, y, z), cell(x - 1, y, z), flip: !inside0)
                    }
                }
            }
        }

        // Normals from the field's gradient, and the binding: a vertex belongs to the body whose volumes it is
        // nearest, shared near a joint with that body's parent and children.
        let bodyCount = plan.bodyCount
        var byBody = [[StageSkinVolume]](repeating: [], count: bodyCount)
        for v in volumes { byBody[v.body].append(v) }
        let vertexCount = positions.count
        var bodies = [Int32](repeating: 0, count: vertexCount * influences)
        var weights = [Float](repeating: 0, count: vertexCount * influences)
        var localPositions = [SIMD3<Float>](repeating: .zero, count: vertexCount * influences)
        var localNormals = [SIMD3<Float>](repeating: .zero, count: vertexCount * influences)
        let inverseBind = skeleton.bindOrientation.map(\.inverse)
        let e = h * 0.5
        bodies.withUnsafeMutableBufferPointer { bodiesOut in
            weights.withUnsafeMutableBufferPointer { weightsOut in
                localPositions.withUnsafeMutableBufferPointer { positionsOut in
                    localNormals.withUnsafeMutableBufferPointer { normalsOut in
                        nonisolated(unsafe) let bodiesOut = bodiesOut, weightsOut = weightsOut, positionsOut = positionsOut, normalsOut = normalsOut
                        let chunk = 2048
                        DispatchQueue.concurrentPerform(iterations: (vertexCount + chunk - 1) / chunk) { [positions, byBody] c in
                            var distance = [Float](repeating: .infinity, count: bodyCount)
                            var near: [StageSkinVolume] = []
                            for i in (c * chunk)..<min((c + 1) * chunk, vertexCount) {
                                let p = positions[i]
                                near.removeAll(keepingCapacity: true)
                                for (j, v) in volumes.enumerated() where all(boxes[j].lo .<= p + reachMargin) && all(boxes[j].hi .>= p - reachMargin) {
                                    near.append(v)
                                }
                                func f(_ q: SIMD3<Float>) -> Float { surface(q, near) }
                                let g = SIMD3(f(p + SIMD3(e, 0, 0)) - f(p - SIMD3(e, 0, 0)),
                                              f(p + SIMD3(0, e, 0)) - f(p - SIMD3(0, e, 0)),
                                              f(p + SIMD3(0, 0, e)) - f(p - SIMD3(0, 0, e)))
                                let normal = simd_length_squared(g) > 1e-12 ? simd_normalize(g) : SIMD3<Float>(0, 1, 0)

                                var nearest = -1
                                for b in 0..<bodyCount {
                                    var d = Float.infinity
                                    for v in byBody[b] { d = min(d, v.distance(p)) }
                                    distance[b] = d
                                    if d < (nearest < 0 ? .infinity : distance[nearest]) { nearest = b }
                                }
                                // The nearest body, then its two strongest neighbours.
                                var picks: [(body: Int, weight: Float)] = [(nearest, 1)]
                                var neighbours = skeleton.children[nearest]
                                if let parent = skeleton.parent[nearest] { neighbours.append(parent) }
                                for b in neighbours {
                                    let t = max(1 - (distance[b] - distance[nearest]) / jointBlend, 0)
                                    if t > 0 { picks.append((b, t * t * (3 - 2 * t))) }
                                }
                                picks.sort { $0.weight > $1.weight }
                                let kept = picks.prefix(influences)
                                let total = kept.reduce(0) { $0 + $1.weight }
                                for (slot, pick) in kept.enumerated() {
                                    let o = i * influences + slot
                                    bodiesOut[o] = Int32(pick.body)
                                    weightsOut[o] = pick.weight / total
                                    positionsOut[o] = inverseBind[pick.body].act(p - skeleton.bindPosition[pick.body])
                                    normalsOut[o] = inverseBind[pick.body].act(normal)
                                }
                            }
                        }
                    }
                }
            }
        }
        // Reach: the furthest a vertex can get from the root, as the sum down its chain.
        var reach: Float = 0
        for i in 0..<vertexCount {
            let b = Int(bodies[i * influences])
            var d = simd_length(localPositions[i * influences])
            var at = b
            while let p = skeleton.parent[at] { d += simd_length(skeleton.zeroPosition[at] - skeleton.zeroPosition[p]); at = p }
            reach = max(reach, d)
        }
        return StageSkin(vertexCount: vertexCount, indices: indices, bodies: bodies, weights: weights,
                         localPositions: localPositions, localNormals: localNormals, root: skeleton.root, reach: reach)
    }

    // MARK: Posing

    /// Bytes per vertex written by `write`: position then normal, three floats each.
    static let vertexStride = 24

    /// Writes every vertex for a pose, relative to `origin`, as position and normal.
    func write(pose: StagePose, origin: SIMD3<Float>, into buffer: UnsafeMutableRawBufferPointer) {
        var scratch: [simd_float3x3] = []
        write(pose: pose, origin: origin, into: buffer, scratch: &scratch)
    }

    /// The same, reusing `scratch` between calls so that a frame allocates nothing.
    func write(pose: StagePose, origin: SIMD3<Float>, into buffer: UnsafeMutableRawBufferPointer, scratch rotations: inout [simd_float3x3]) {
        guard buffer.count >= vertexCount * Self.vertexStride else { return }
        let n = pose.bodyCount
        if rotations.count != n { rotations = Array(repeating: matrix_identity_float3x3, count: n) }
        for b in 0..<n { rotations[b] = simd_float3x3(pose.orientations[b]) }
        let out = buffer.bindMemory(to: Float.self)
        let k = Self.influences
        for i in 0..<vertexCount {
            var p = SIMD3<Float>.zero, normal = SIMD3<Float>.zero
            for slot in 0..<k {
                let o = i * k + slot
                let w = weights[o]
                if w == 0 { break }
                let b = Int(bodies[o])
                if b >= n { continue }
                p += (rotations[b] * localPositions[o] + pose.positions[b] - origin) * w
                normal += rotations[b] * localNormals[o] * w
            }
            let l = simd_length_squared(normal)
            if l > 1e-12 { normal /= l.squareRoot() }
            let o = i * 6
            out[o] = p.x; out[o + 1] = p.y; out[o + 2] = p.z
            out[o + 3] = normal.x; out[o + 4] = normal.y; out[o + 5] = normal.z
        }
    }
}
