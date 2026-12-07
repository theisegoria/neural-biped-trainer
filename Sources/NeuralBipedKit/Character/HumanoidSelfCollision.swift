import Foundation

/// Finds the body pairs to exclude from self-collision: those whose geoms touch, or nearly touch, at the default
/// pose. MuJoCo already filters parent–child pairs, so those are skipped.
///
/// Shapes are measured as unions of capsules: a sphere is a capsule of zero length and a box is swept by capsules of
/// its smallest half extent along its longest axis, spaced across the middle axis; this is exact for spheres and
/// capsules and slightly generous at a box's edges and corners, so it can only exclude more, never miss a
/// resting contact.
enum HumanoidSelfCollision {
    typealias D = CharacterDescription

    /// A capsule in world coordinates.
    struct Segment {
        var a: SIMD3<Double>
        var b: SIMD3<Double>
        var radius: Double
    }

    /// Body pairs, in body order, whose geoms come within `clearance` of each other at the default pose.
    static func restingPairs(bodies: [D.Body], geoms: [D.Geom], clearance: Double) -> [D.BodyPair] {
        let rotations = CharacterGeometry.worldRotations(bodies: bodies)
        var positions: [String: SIMD3<Double>] = [:]
        var parents: [String: String] = [:]
        for body in bodies {
            if let parent = body.parent {
                parents[body.name] = parent
                positions[body.name] = (positions[parent] ?? .zero)
                    + CharacterGeometry.rotate(body.position, by: rotations[parent] ?? D.identityRotation)
            } else {
                positions[body.name] = body.position
            }
        }
        let order = Dictionary(uniqueKeysWithValues: bodies.enumerated().map { ($1.name, $0) })
        let colliding = geoms.filter { $0.collisionType != 0 || $0.collisionAffinity != 0 }
        let segments = colliding.map { geom in
            capsules(of: geom.shape).map { local in
                let q = rotations[geom.body] ?? D.identityRotation, origin = positions[geom.body] ?? .zero
                return Segment(a: origin + CharacterGeometry.rotate(local.a, by: q),
                               b: origin + CharacterGeometry.rotate(local.b, by: q), radius: local.radius)
            }
        }
        var pairs: Set<D.BodyPair> = []
        for i in colliding.indices {
            for j in colliding.indices where j > i {
                let first = colliding[i].body, second = colliding[j].body
                guard first != second, parents[first] != second, parents[second] != first else { continue }
                let (low, high) = (order[first] ?? 0) < (order[second] ?? 0) ? (first, second) : (second, first)
                let pair = D.BodyPair(low, high)
                guard !pairs.contains(pair) else { continue }
                let gap = segments[i].lazy.flatMap { s in segments[j].lazy.map { t in
                    distance(s.a, s.b, t.a, t.b) - s.radius - t.radius
                } }.min() ?? .infinity
                if gap < clearance { pairs.insert(pair) }
            }
        }
        return pairs.sorted { (order[$0.first] ?? 0, order[$0.second] ?? 0) < (order[$1.first] ?? 0, order[$1.second] ?? 0) }
    }

    /// The shape as capsules in its body's frame.
    static func capsules(of shape: D.Shape) -> [Segment] {
        switch shape {
        case let .sphere(radius, center):
            return [Segment(a: center, b: center, radius: radius)]
        case let .capsule(radius, from, to):
            return [Segment(a: from, b: to, radius: radius)]
        case let .box(half, center, orientation):
            let axes = [SIMD3<Double>(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
            let sorted = (0..<3).sorted { half[$0] < half[$1] }
            let (thin, middle, long) = (sorted[0], sorted[1], sorted[2])
            let radius = half[thin]
            let across = max(0, half[middle] - radius)
            let count = max(1, Int((2 * across / radius).rounded(.up)) + 1)
            return (0..<count).map { k in
                let offset = count == 1 ? 0 : -across + 2 * across * Double(k) / Double(count - 1)
                let base = offset * axes[middle], along = half[long] * axes[long]
                return Segment(a: center + CharacterGeometry.rotate(base - along, by: orientation),
                               b: center + CharacterGeometry.rotate(base + along, by: orientation), radius: radius)
            }
        }
    }

    /// The shortest distance between segments `p1 q1` and `p2 q2` (Ericson, "Real-Time Collision Detection", 5.1.9).
    static func distance(_ p1: SIMD3<Double>, _ q1: SIMD3<Double>, _ p2: SIMD3<Double>, _ q2: SIMD3<Double>) -> Double {
        func dot(_ u: SIMD3<Double>, _ v: SIMD3<Double>) -> Double { (u * v).sum() }
        let d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2
        let a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r)
        let epsilon = 1e-12
        var s = 0.0, t = 0.0
        if a <= epsilon && e <= epsilon {
            s = 0; t = 0
        } else if a <= epsilon {
            t = min(max(f / e, 0), 1)
        } else {
            let c = dot(d1, r)
            if e <= epsilon {
                s = min(max(-c / a, 0), 1)
            } else {
                let b = dot(d1, d2), denominator = a * e - b * b
                s = denominator > epsilon ? min(max((b * f - c * e) / denominator, 0), 1) : 0
                t = (b * s + f) / e
                if t < 0 {
                    t = 0; s = min(max(-c / a, 0), 1)
                } else if t > 1 {
                    t = 1; s = min(max((b - c) / a, 0), 1)
                }
            }
        }
        let gap = (p1 + d1 * s) - (p2 + d2 * t)
        return dot(gap, gap).squareRoot()
    }
}
