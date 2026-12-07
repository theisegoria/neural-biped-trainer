import simd

/// The one place where MuJoCo's world (z up, x forward, y left, metres) meets RealityKit's (y up, z toward the
/// viewer). The mapping is a rotation of -90° about x: (x, y, z) ↦ (x, z, -y). It is proper (determinant +1), so
/// handedness, lengths and angles are preserved, and a rotation's quaternion maps by rotating its vector part the
/// same way.
enum StageAxes {
    /// A MuJoCo position or direction in stage (RealityKit) coordinates.
    @inline(__always)
    static func stage(_ p: SIMD3<Float>) -> SIMD3<Float> { SIMD3(p.x, p.z, -p.y) }

    /// A stage position or direction in MuJoCo coordinates (the inverse of `stage(_:)`).
    @inline(__always)
    static func mujoco(_ p: SIMD3<Float>) -> SIMD3<Float> { SIMD3(p.x, -p.z, p.y) }

    /// A MuJoCo quaternion stored as (w, x, y, z) in a `SIMD4`'s (x, y, z, w) lanes, as a unit stage rotation. A
    /// zero or non-finite quaternion becomes the identity, so a corrupt frame cannot poison a transform.
    @inline(__always)
    static func stage(wxyz q: SIMD4<Float>) -> simd_quatf {
        let lengthSquared = simd_length_squared(q)
        guard lengthSquared > 1e-12, lengthSquared.isFinite else { return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) }
        let s = 1 / lengthSquared.squareRoot()
        // Scalar w = q.x; vector (x, y, z) = (q.y, q.z, q.w) maps to (x, z, -y).
        return simd_quatf(ix: q.y * s, iy: q.w * s, iz: -q.z * s, r: q.x * s)
    }

    /// Body `b` of a frame's flat arrays, in stage coordinates. The caller checks the arrays are long enough.
    @inline(__always)
    static func bodyPose(positions: [Float], orientations: [Float], index b: Int) -> (SIMD3<Float>, simd_quatf) {
        let p = SIMD3(positions[3 * b], positions[3 * b + 1], positions[3 * b + 2])
        let q = SIMD4(orientations[4 * b], orientations[4 * b + 1], orientations[4 * b + 2], orientations[4 * b + 3])
        return (stage(p), stage(wxyz: q))
    }
}
