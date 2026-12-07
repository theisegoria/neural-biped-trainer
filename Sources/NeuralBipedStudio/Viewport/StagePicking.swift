import simd

/// A ray in stage coordinates; `direction` is unit length.
struct StageRay: Equatable, Sendable {
    var origin: SIMD3<Float>
    var direction: SIMD3<Float>

    func at(_ t: Float) -> SIMD3<Float> { origin + direction * t }
}

extension StageCamera {
    /// The ray under a point of a view `viewSize` points large (origin top-left, y down).
    func ray(at point: SIMD2<Float>, viewSize: SIMD2<Float>) -> StageRay {
        let (r, u, f) = basis
        let aspect = viewSize.x / max(viewSize.y, 1)
        let ndc = SIMD2(2 * point.x / max(viewSize.x, 1) - 1, 1 - 2 * point.y / max(viewSize.y, 1))
        let t = tanHalfFieldOfView
        return StageRay(origin: eye, direction: simd_normalize(r * (ndc.x * t * aspect) + u * (ndc.y * t) + f))
    }

    /// Where the drag plane through `point`, facing the camera, meets a ray.
    func dragPlaneHit(_ ray: StageRay, through point: SIMD3<Float>) -> SIMD3<Float>? {
        let n = basis.forward
        let denom = simd_dot(ray.direction, n)
        guard abs(denom) > 1e-6 else { return nil }
        let t = simd_dot(point - ray.origin, n) / denom
        return t > 0 ? ray.at(t) : nil
    }
}

/// Ray casts against the analytic shapes the stage draws, so picking is exact and needs no render.
enum StagePicking {
    /// The nearest body hit by `ray`, with the hit point, or nil.
    static func pick(_ ray: StageRay, plan: StageScenePlan, pose: StagePose) -> (body: Int, point: SIMD3<Float>)? {
        var best: (body: Int, t: Float)?
        for s in plan.shapes where s.bodyIndex < pose.bodyCount {
            let bodyQ = pose.orientations[s.bodyIndex]
            let center = pose.positions[s.bodyIndex] + bodyQ.act(s.localPosition)
            let q = bodyQ * s.localOrientation
            // Quick reject with the bounding sphere.
            guard let tb = sphere(ray, center: center, radius: s.mesh.boundingRadius), tb < (best?.t ?? .infinity) else { continue }
            let local = StageRay(origin: q.inverse.act(ray.origin - center), direction: q.inverse.act(ray.direction))
            let t: Float?
            switch s.mesh {
            case .sphere(let r): t = sphere(local, center: .zero, radius: r)
            case .capsule(let r, let h): t = capsule(local, radius: r, cylinderHeight: h)
            case .box(let size): t = box(local, halfExtents: size / 2)
            }
            if let t, t < (best?.t ?? .infinity) { best = (s.bodyIndex, t) }
        }
        return best.map { ($0.body, ray.at($0.t)) }
    }

    /// Distance along the ray to a sphere, or nil. A ray starting inside reports 0.
    static func sphere(_ ray: StageRay, center: SIMD3<Float>, radius: Float) -> Float? {
        let oc = ray.origin - center
        let b = simd_dot(oc, ray.direction)
        let c = simd_dot(oc, oc) - radius * radius
        if c <= 0 { return 0 }
        let disc = b * b - c
        guard disc >= 0 else { return nil }
        let t = -b - disc.squareRoot()
        return t >= 0 ? t : nil
    }

    /// Distance to a capsule along local y, centred at the origin.
    static func capsule(_ ray: StageRay, radius r: Float, cylinderHeight h: Float) -> Float? {
        var best: Float?
        func take(_ t: Float?) { if let t, t < (best ?? .infinity) { best = t } }
        // Infinite cylinder around y, limited to |y| <= h / 2.
        let o = SIMD2(ray.origin.x, ray.origin.z), d = SIMD2(ray.direction.x, ray.direction.z)
        let a = simd_dot(d, d)
        if a > 1e-12 {
            let b = simd_dot(o, d), c = simd_dot(o, o) - r * r
            let disc = b * b - a * c
            if disc >= 0 {
                let t = (-b - disc.squareRoot()) / a
                if t >= 0, abs(ray.at(t).y) <= h / 2 { take(t) }
            }
        }
        take(sphere(ray, center: SIMD3(0, h / 2, 0), radius: r))
        take(sphere(ray, center: SIMD3(0, -h / 2, 0), radius: r))
        return best
    }

    /// Distance to an axis-aligned box centred at the origin (slab test).
    static func box(_ ray: StageRay, halfExtents e: SIMD3<Float>) -> Float? {
        var tmin: Float = 0, tmax = Float.infinity
        for axis in 0..<3 {
            let o = ray.origin[axis], d = ray.direction[axis]
            if abs(d) < 1e-9 {
                if abs(o) > e[axis] { return nil }
                continue
            }
            var t1 = (-e[axis] - o) / d, t2 = (e[axis] - o) / d
            if t1 > t2 { swap(&t1, &t2) }
            tmin = max(tmin, t1); tmax = min(tmax, t2)
            if tmin > tmax { return nil }
        }
        return tmin
    }

    /// The push force for an Option-drag from `start` to `end` (stage coordinates), in MuJoCo world coordinates and
    /// newtons: `gain` newtons per metre of drag, clamped to `maximum`.
    static func pushForce(from start: SIMD3<Float>, to end: SIMD3<Float>, gain: Float = 400, maximum: Float = 600) -> SIMD3<Double> {
        var f = (end - start) * gain
        let m = simd_length(f)
        guard m.isFinite, m > 1e-3 else { return .zero }
        if m > maximum { f *= maximum / m }
        let w = StageAxes.mujoco(f)
        return SIMD3(Double(w.x), Double(w.y), Double(w.z))
    }
}
