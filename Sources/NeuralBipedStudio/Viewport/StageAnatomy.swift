import simd

/// The volumes that give one body its anatomical form, sized from its collision shapes and its joints, with every
/// body unrotated (x forward, y up, the figure's left at -z). Proportions are fractions of the body's own size, so
/// a heavier or longer-limbed character gets heavier or longer forms. These are an artist's simplification of
/// surface anatomy (the masses a figure-drawing book teaches), not measured data.
struct StageAnatomy {
    let body: Int
    let skeleton: StageSkeleton
    let shapes: [StageShapePlan]
    /// The collision shapes as volumes, in the same space.
    let raw: [StageSkinVolume]
    /// Every body's limb radius (see `limbRadius`), for forms that span a joint.
    let radii: [Float]

    private static let up = SIMD3<Float>(0, 1, 0)
    private static let forward = SIMD3<Float>(1, 0, 0)
    private static let left = SIMD3<Float>(0, 0, -1)
    /// Columns: left, up, forward. An ellipsoid's radii are then (width, height, depth).
    private static let upright = simd_float3x3(columns: (left, up, forward))

    private var joint: SIMD3<Float> { skeleton.zeroPosition[body] }
    private var role: StageSkinRole { skeleton.roles[body] }

    /// +1 for a body on the figure's left, -1 on its right, 0 on the midline.
    private var side: Float {
        let z = joint.z - skeleton.zeroPosition[skeleton.root].z
        return abs(z) < 0.01 ? 0 : (z < 0 ? 1 : -1)
    }

    /// Box around the collision shapes: centre and half extents (width, height, depth).
    private var box: (center: SIMD3<Float>, half: SIMD3<Float>) {
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for v in raw { let b = v.bounds; lo = simd_min(lo, b.lo); hi = simd_max(hi, b.hi) }
        let h = (hi - lo) / 2
        return ((lo + hi) / 2, SIMD3(h.z, h.y, h.x))
    }

    private var radius: Float { radii[body] }

    /// A body's thickness as a limb: its thickest capsule or sphere radius, else half its box's middle side.
    static func limbRadius(shapes: [StageShapePlan]) -> Float {
        var r: Float = 0
        var boxSide: Float = 0
        for s in shapes {
            switch s.mesh {
            case .capsule(let radius, _): r = max(r, radius)
            case .sphere(let radius): r = max(r, radius)
            case .box(let size): boxSide = max(boxSide, [size.x, size.y, size.z].sorted()[1] / 2)
            }
        }
        return r > 0 ? r : boxSide
    }

    private func child(_ role: StageSkinRole) -> Int? { skeleton.children[body].first { skeleton.roles[$0] == role } }
    private func children(_ role: StageSkinRole) -> [Int] { skeleton.children[body].filter { skeleton.roles[$0] == role } }

    /// The far end of a limb segment: the next joint down, else twice as far as the middle of its shapes.
    private func end(next: StageSkinRole) -> SIMD3<Float> {
        if let c = child(next) ?? skeleton.children[body].first { return skeleton.zeroPosition[c] }
        return joint + (box.center - joint) * 2
    }

    private func cone(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ ra: Float, _ rb: Float) -> StageSkinVolume {
        StageSkinVolume(body: body, kind: .roundCone(a: a, b: b, ra: ra, rb: rb))
    }

    /// An upright ellipsoid: `radii` are (width, height, depth).
    private func mass(_ center: SIMD3<Float>, _ radii: SIMD3<Float>) -> StageSkinVolume {
        StageSkinVolume(body: body, kind: .ellipsoid(center: center, basis: Self.upright, radii: radii))
    }

    /// An ellipsoid lying along a limb from `a` to `b`: centred `along` of the way, pushed `offset` forward,
    /// with radii (across, along the limb, front to back).
    private func muscle(_ a: SIMD3<Float>, _ b: SIMD3<Float>, along: Float, offset: Float, radii: SIMD3<Float>) -> StageSkinVolume {
        let axis = simd_normalize(b - a)
        var front = Self.forward - axis * simd_dot(axis, Self.forward)
        if simd_length_squared(front) < 1e-6 { front = Self.left }
        front = simd_normalize(front)
        let across = simd_cross(axis, front)
        return StageSkinVolume(body: body, kind: .ellipsoid(center: a + (b - a) * along + front * offset,
                                                            basis: simd_float3x3(columns: (across, axis, front)), radii: radii))
    }

    private func slab(_ center: SIMD3<Float>, half: SIMD3<Float>, radius: Float, core: Bool = false) -> StageSkinVolume {
        StageSkinVolume(body: body, kind: .roundBox(center: center, basis: Self.upright, half: half,
                                                    radius: min(radius, min(half.x, half.y, half.z))), isCore: core)
    }

    func volumes() -> [StageSkinVolume] {
        let u = Self.up, f = Self.forward, l = Self.left
        let j = joint
        switch role {
        case .other:
            return raw

        case .pelvis:
            let (c, h) = box
            // The trunk is three rounded blocks that keep their width to their ends, so they join without a pinch.
            var out = [slab(c - u * h.y * 0.1, half: SIMD3(h.x * 0.96, h.y * 1.2, h.z * 1.0), radius: h.z, core: true)]
            for s: Float in [1, -1] {
                out.append(mass(c + l * s * h.x * 0.42 - u * h.y * 0.7 - f * h.z * 0.6, SIMD3(h.x * 0.5, h.y * 1.0, h.z * 0.8))) // buttock
            }
            return out

        case .abdomen:
            let (c, h) = box
            // The waist: narrower than the hips and the ribs, reaching well into both.
            return [slab(c + f * h.z * 0.03, half: SIMD3(h.x * 0.9, h.y * 1.5, h.z * 0.95), radius: h.z, core: true)]

        case .chest:
            let (c, h) = box
            var out = [slab(c - u * h.y * 0.1, half: SIMD3(h.x * 0.9, h.y * 1.25, h.z * 0.98), radius: h.z, core: true)]
            for s: Float in [1, -1] {
                // Chest muscle in front, shoulder blade and back muscle behind: low reliefs on the rib cage.
                out.append(mass(c + l * s * h.x * 0.4 + u * h.y * 0.45 + f * h.z * 0.62, SIMD3(h.x * 0.42, h.y * 0.5, h.z * 0.36)))
                out.append(mass(c + l * s * h.x * 0.42 + u * h.y * 0.35 - f * h.z * 0.6, SIMD3(h.x * 0.4, h.y * 0.8, h.z * 0.36)))
            }
            let neck = child(.head).map { skeleton.zeroPosition[$0] }
            for a in children(.upperArm) {
                let shoulder = skeleton.zeroPosition[a]
                let armRadius = radii[a] > 0 ? radii[a] : h.z * 0.42
                // The rounded cap of the shoulder, and the slope from the neck down to it.
                out.append(mass(shoulder + u * armRadius * 0.05, SIMD3(armRadius * 1.2, armRadius * 1.3, armRadius * 1.3)))
                if let neck {
                    out.append(cone(neck - u * h.y * 0.35, shoulder + u * armRadius * 0.1, h.z * 0.5, armRadius * 0.9))
                }
            }
            return out

        case .head:
            // The skull is the largest sphere among the shapes, else the top of the box.
            var skull: (center: SIMD3<Float>, radius: Float)?
            for (s, v) in zip(shapes, raw) {
                if case .sphere(let r) = s.mesh, r > (skull?.radius ?? 0), case .roundCone(let a, _, _, _) = v.kind { skull = (a, r) }
            }
            let (c, h) = box
            let r = (skull?.radius ?? min(h.x, h.z)) * 1.06
            let s = skull?.center ?? (c + u * (h.y - r))
            var out = [
                cone(j - u * r * 0.3, s - u * r * 0.5, r * 0.54, r * 0.5),                         // neck
                mass(s + u * r * 0.14 - f * r * 0.08, SIMD3(r * 0.82, r * 0.98, r * 1.02)),        // cranium
                mass(s - u * r * 0.4 + f * r * 0.16, SIMD3(r * 0.68, r * 0.8, r * 0.78)),          // face and jaw
                mass(s - u * r * 0.28 + f * r * 0.88, SIMD3(r * 0.1, r * 0.2, r * 0.12)),          // nose
            ]
            for side: Float in [1, -1] {
                out.append(mass(s + l * side * r * 0.82 - u * r * 0.15 - f * r * 0.05, SIMD3(r * 0.07, r * 0.22, r * 0.13))) // ear
            }
            return out

        case .upperArm:
            let e = end(next: .forearm), r = radius, length = simd_length(e - j)
            return [
                cone(j, e, r * 1.1, r * 0.9),
                muscle(j, e, along: 0.5, offset: r * 0.32, radii: SIMD3(r * 0.8, length * 0.3, r * 0.78)),   // biceps
                muscle(j, e, along: 0.45, offset: -r * 0.32, radii: SIMD3(r * 0.82, length * 0.32, r * 0.72)), // triceps
            ]

        case .forearm:
            let e = end(next: .hand), r = radius, length = simd_length(e - j)
            return [
                cone(j, e, r * 1.08, r * 0.74),
                muscle(j, e, along: 0.27, offset: r * 0.08, radii: SIMD3(r * 1.12, length * 0.3, r * 1.0)),
            ]

        case .hand:
            let (c, h) = box
            // The hand hangs with its palm toward the body: thin across, broad front to back.
            let thin = h.x, broad = h.z
            return [
                cone(j, c + u * h.y * 0.7, thin * 1.9, thin * 1.6),                                              // wrist
                mass(c + u * h.y * 0.38, SIMD3(thin * 1.25, h.y * 0.66, broad * 0.95)),                          // palm
                mass(c - u * h.y * 0.42, SIMD3(thin * 0.95, h.y * 0.62, broad * 0.82)),                          // fingers
                cone(c + u * h.y * 0.55 + f * broad * 0.55, c + f * broad * 1.2, thin * 0.95, thin * 0.7),       // thumb
            ]

        case .thigh:
            let e = end(next: .shank), r = radius, length = simd_length(e - j)
            return [
                cone(j, e, r * 1.14, r * 0.8),
                muscle(j, e, along: 0.42, offset: r * 0.24, radii: SIMD3(r * 0.9, length * 0.36, r * 0.9)),   // front of the thigh
                muscle(j, e, along: 0.45, offset: -r * 0.22, radii: SIMD3(r * 0.85, length * 0.34, r * 0.8)), // back of the thigh
                muscle(j, e, along: 1.0, offset: r * 0.28, radii: SIMD3(r * 0.62, r * 0.7, r * 0.6)),         // kneecap
            ]

        case .shank:
            let e = end(next: .foot), r = radius, length = simd_length(e - j)
            return [
                cone(j, e, r * 1.02, r * 0.68),
                muscle(j, e, along: 0.3, offset: -r * 0.4, radii: SIMD3(r * 0.98, length * 0.27, r * 0.9)),   // calf
            ]

        case .foot:
            let (c, h) = box
            let sole = c - u * h.y
            return [
                slab(c, half: SIMD3(h.x * 0.95, h.y, h.z), radius: h.y),
                mass(c - f * h.z * 0.7 + u * h.y * 0.5, SIMD3(h.x * 0.7, h.y * 1.9, h.z * 0.36)),                 // heel
                cone(j - u * 0.005, sole + f * h.z * 0.5 + u * h.y * 1.6, h.x * 0.8, h.y * 1.05),                 // instep
                mass(j, SIMD3(repeating: h.x * 0.82)),                                                             // ankle
            ]

        case .toes:
            let (c, h) = box
            return [mass(c - f * h.z * 0.25, SIMD3(h.x * 0.98, h.y * 1.05, h.z * 1.3))]
        }
    }
}
