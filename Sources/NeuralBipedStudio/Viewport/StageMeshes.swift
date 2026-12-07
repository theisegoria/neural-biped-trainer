import CoreGraphics
import Foundation
import RealityKit
import simd

/// Mesh and texture resources the stage builds once: shape meshes (cached by size), the ground's grid texture and
/// the studio lighting environment.
@MainActor
final class StageMeshes {
    private var cache: [StageMesh: MeshResource] = [:]

    /// The resource for a shape mesh; equal sizes share one resource.
    func resource(for mesh: StageMesh) -> MeshResource {
        let key = mesh.cacheKey
        if let r = cache[key] { return r }
        let r: MeshResource
        switch key {
        case .sphere(let radius):
            r = .generateSphere(radius: radius)
        case .box(let size):
            r = .generateBox(size: size, cornerRadius: min(size.x, size.y, size.z) * 0.12)
        case .capsule(let radius, let height):
            r = Self.capsuleResource(radius: radius, cylinderHeight: height) ?? .generateSphere(radius: radius)
        }
        cache[key] = r
        return r
    }

    /// Number of distinct mesh resources built so far.
    var cachedCount: Int { cache.count }

    private static func capsuleResource(radius: Float, cylinderHeight: Float) -> MeshResource? {
        let g = StageGeometry.capsule(radius: radius, cylinderHeight: cylinderHeight)
        var d = MeshDescriptor(name: "capsule")
        d.positions = MeshBuffers.Positions(g.positions)
        d.normals = MeshBuffers.Normals(g.normals)
        d.primitives = .triangles(g.indices)
        return try? MeshResource.generate(from: [d])
    }
}

/// Plain geometry and pixel generators, without RealityKit, so they can be tested.
enum StageGeometry {
    /// A capsule along y centred at the origin: a cylinder of `cylinderHeight` capped by hemispheres.
    static func capsule(radius r: Float, cylinderHeight h: Float, segments: Int = 28, capRings: Int = 8)
        -> (positions: [SIMD3<Float>], normals: [SIMD3<Float>], indices: [UInt32]) {
        // Rings from the top pole to the bottom pole: capRings per hemisphere plus the two cylinder edges.
        var positions: [SIMD3<Float>] = [], normals: [SIMD3<Float>] = []
        var ringY: [(offset: Float, phi: Float)] = []
        for i in 0...capRings { ringY.append((h / 2, Float(i) / Float(capRings) * .pi / 2)) }        // top cap, pole to equator
        for i in 0...capRings { ringY.append((-h / 2, .pi / 2 + Float(i) / Float(capRings) * .pi / 2)) } // bottom cap
        for (offset, phi) in ringY {
            let y = cos(phi), ring = sin(phi)
            for s in 0...segments {
                let a = Float(s) / Float(segments) * 2 * .pi
                let n = SIMD3(ring * cos(a), y, ring * sin(a))
                normals.append(n)
                positions.append(n * r + SIMD3(0, offset, 0))
            }
        }
        var indices: [UInt32] = []
        let stride = segments + 1
        for ring in 0..<(ringY.count - 1) {
            for s in 0..<segments {
                let a = UInt32(ring * stride + s), b = a + UInt32(stride)
                // Counter-clockwise seen from outside.
                indices += [a, a + 1, b, a + 1, b + 1, b]
            }
        }
        return (positions, normals, indices)
    }

    /// RGBA8 pixels of the ground: a dark floor with anti-aliased 1 m lines and faint 0.25 m lines, in a square of
    /// `metres` metres sampled at `size` pixels. Alpha falls off radially so the floor fades into the backdrop.
    static func groundPixels(size: Int, metres: Float, fadeStart: Float, fadeEnd: Float) -> [UInt8] {
        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        let metresPerPixel = metres / Float(size)
        func coverage(_ coordinate: Float, spacing: Float, widthPixels: Float) -> Float {
            let d = abs(coordinate / spacing - (coordinate / spacing).rounded()) * spacing / metresPerPixel
            return min(max(widthPixels / 2 + 0.5 - d, 0), 1)
        }
        for py in 0..<size {
            let z = (Float(py) + 0.5) * metresPerPixel - metres / 2
            for px in 0..<size {
                let x = (Float(px) + 0.5) * metresPerPixel - metres / 2
                let r = (x * x + z * z).squareRoot()
                let major = max(coverage(x, spacing: 1, widthPixels: 1.0), coverage(z, spacing: 1, widthPixels: 1.0))
                // Minor lines fade out early: they help scale near the figure but turn to noise in the distance.
                let minorFade = 1 - smoothstep(2, 5, r)
                let minor = max(coverage(x, spacing: 0.25, widthPixels: 1), coverage(z, spacing: 0.25, widthPixels: 0.6)) * minorFade
                var c = StagePalette.ground
                c = simd_mix(c, StagePalette.gridMinor, SIMD3(repeating: minor * 0.45))
                c = simd_mix(c, StagePalette.gridMajor, SIMD3(repeating: major * 0.6))
                let alpha = 1 - smoothstep(fadeStart, fadeEnd, r)
                let o = 4 * (py * size + px)
                pixels[o] = UInt8(min(max(c.x, 0), 1) * 255)
                pixels[o + 1] = UInt8(min(max(c.y, 0), 1) * 255)
                pixels[o + 2] = UInt8(min(max(c.z, 0), 1) * 255)
                pixels[o + 3] = UInt8(alpha * 255)
            }
        }
        return pixels
    }

    static func smoothstep(_ a: Float, _ b: Float, _ x: Float) -> Float {
        let t = min(max((x - a) / (b - a), 0), 1)
        return t * t * (3 - 2 * t)
    }

    /// An sRGB image from RGBA8 pixels; `alpha` false ignores the fourth byte.
    static func image(_ pixels: [UInt8], width: Int, height: Int, alpha: Bool) -> CGImage? {
        guard pixels.count >= width * height * 4, let provider = CGDataProvider(data: Data(pixels) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let info = alpha ? CGImageAlphaInfo.last.rawValue : CGImageAlphaInfo.noneSkipLast.rawValue
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * width,
                       space: space, bitmapInfo: CGBitmapInfo(rawValue: info), provider: provider, decode: nil,
                       shouldInterpolate: true, intent: .defaultIntent)
    }

    /// A soft studio for image-based light: a cool bright zenith, a dim warm horizon and a dark floor, with one
    /// broad soft box. Kept dim so the stage stays dark and the direct lights do the shaping.
    static func studioPixels(width w: Int, height h: Int) -> [UInt8] {
        var pixels = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            let v = Float(y) / Float(h - 1)
            for x in 0..<w {
                let u = Float(x) / Float(w)
                var c: SIMD3<Float>
                if v < 0.5 {
                    let t = v / 0.5
                    c = simd_mix(SIMD3(0.62, 0.66, 0.78), SIMD3(0.30, 0.28, 0.27), SIMD3(repeating: t * t))
                } else {
                    c = simd_mix(SIMD3(0.16, 0.15, 0.15), SIMD3(0.04, 0.04, 0.05), SIMD3(repeating: min((v - 0.5) / 0.2, 1)))
                }
                let du = min(abs(u - 0.2), 1 - abs(u - 0.2)), dv = v - 0.22
                c += SIMD3(repeating: 1.4 * exp(-(du * du / 0.006 + dv * dv / 0.008)))
                let o = 4 * (y * w + x)
                pixels[o] = UInt8(min(c.x, 1) * 255); pixels[o + 1] = UInt8(min(c.y, 1) * 255); pixels[o + 2] = UInt8(min(c.z, 1) * 255)
            }
        }
        return pixels
    }
}
