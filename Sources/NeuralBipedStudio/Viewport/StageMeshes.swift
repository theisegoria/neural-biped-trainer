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
        let majorWidth = max(1, 0.009 / metresPerPixel)
        let minorWidth = max(0.8, 0.004 / metresPerPixel)
        let markWidth = max(2.4, 0.027 / metresPerPixel)
        func coverage(_ coordinate: Float, spacing: Float, widthPixels: Float) -> Float {
            let d = abs(coordinate / spacing - (coordinate / spacing).rounded()) * spacing / metresPerPixel
            return min(max(widthPixels / 2 + 0.5 - d, 0), 1)
        }
        for py in 0..<size {
            let z = (Float(py) + 0.5) * metresPerPixel - metres / 2
            for px in 0..<size {
                let x = (Float(px) + 0.5) * metresPerPixel - metres / 2
                let r = (x * x + z * z).squareRoot()
                let major = max(coverage(x, spacing: 1, widthPixels: majorWidth), coverage(z, spacing: 1, widthPixels: majorWidth))
                // Minor lines fade out early: they help scale near the figure but turn to noise in the distance.
                let minorFade = 1 - smoothstep(1.4, 4.5, r)
                let minor = max(coverage(x, spacing: 0.25, widthPixels: minorWidth), coverage(z, spacing: 0.25, widthPixels: minorWidth)) * minorFade
                // A metre mark at every intersection. Keep the centre of the stage brighter
                // without drawing a hard boundary that could be mistaken for a step.
                let tick = min(coverage(x, spacing: 1, widthPixels: markWidth), coverage(z, spacing: 1, widthPixels: markWidth))
                let wash = 1 - smoothstep(0.3, 4.7, r)
                var c = StagePalette.ground * (0.81 + 0.22 * wash)
                c = simd_mix(c, StagePalette.gridMinor, SIMD3(repeating: minor * 0.32))
                c = simd_mix(c, StagePalette.gridMajor, SIMD3(repeating: max(tick * wash * 0.63, major * (0.42 - 0.30 * smoothstep(2.5, fadeEnd, r)))))
                // Zero slope and curvature at both ends keep the studio floor from forming a visible ring.
                let t = min(max((r - fadeStart) / (fadeEnd - fadeStart), 0), 1)
                let alpha = 1 - t * t * t * (t * (6 * t - 15) + 10)
                let o = 4 * (py * size + px)
                pixels[o] = UInt8(min(max(c.x, 0), 1) * 255)
                pixels[o + 1] = UInt8(min(max(c.y, 0), 1) * 255)
                pixels[o + 2] = UInt8(min(max(c.z, 0), 1) * 255)
                pixels[o + 3] = UInt8(min(max(alpha, 0), 1) * 255)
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

    /// Linear radiance from broad studio lights. Floating point retains highlights above display white.
    static func studioEnvironment(width: Int = 256, height: Int = 128) -> CGImage? {
        guard width > 1, height > 1, let space = CGColorSpace(name: CGColorSpace.extendedLinearSRGB) else { return nil }
        let key = simd_normalize(SIMD3<Float>(2.4, 3.8, 0.25))
        let rim = simd_normalize(SIMD3<Float>(-1.8, 2.4, 1.5))
        var pixels: [SIMD4<Float>] = []
        pixels.reserveCapacity(width * height)
        for y in 0..<height {
            let latitude = .pi * ((Float(y) + 0.5) / Float(height))
            for x in 0..<width {
                let longitude = 2 * Float.pi * ((Float(x) + 0.5) / Float(width) - 0.5)
                let ray = SIMD3(sin(latitude) * cos(longitude), cos(latitude), sin(latitude) * sin(longitude))
                let surround = 0.13 + 0.24 * smoothstep(-0.2, 0.75, ray.y)
                let softbox = 4.2 * pow(max(simd_dot(ray, key), 0), 18)
                let strip = 2.8 * pow(max(simd_dot(ray, rim), 0), 32)
                // A tall strip in the visor, with a cooler fill reflected by the bearings.
                let panel = 2.6 * smoothstep(0.82, 0.9, abs(ray.z))
                    * (1 - smoothstep(0.035, 0.085, abs(ray.x - 0.15)))
                    * (1 - smoothstep(0.22, 0.41, abs(ray.y - 0.1)))
                let fill = SIMD3<Float>(0.68, 0.84, 1) * (strip + panel)
                let light = SIMD3<Float>(0.84, 0.92, 1) * surround + SIMD3<Float>(1, 0.955, 0.89) * softbox
                pixels.append(SIMD4(light + fill, 1))
            }
        }
        let data = pixels.withUnsafeBytes { Data($0) }
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
            .union(.floatComponents).union(.byteOrder32Little)
        return CGImage(width: width, height: height, bitsPerComponent: 32, bitsPerPixel: 128,
                       bytesPerRow: 16 * width, space: space, bitmapInfo: info, provider: provider,
                       decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
