import CoreGraphics
import Foundation
import Metal
import RealityKit
import simd

/// What the skin's material reads at each vertex, carried as a texture coordinate into small lookup textures.
///
/// A vertex of the body has `u` = how open it is to its surroundings (1 on a convex surface, towards 0 deep in a
/// crease) and `v` = `skinRow`. A vertex of an eyeball has `u` = its angle from the line of sight (0 at the pupil,
/// 1 at a right angle) and `v` in `eyeRows`, rising with how open it is. A scalar varies linearly across a
/// triangle, so the lookup is exact between vertices; the two bands never meet inside one triangle because an
/// eyeball shares no vertex with the body.
enum StageSkinShading {
    static let skinRow: Float = 0.25
    static let eyeRows: ClosedRange<Float> = 0.55...0.95
    /// A vertex with nothing around it: plain skin.
    static let open = SIMD2<Float>(1, skinRow)

    static func eye(angle: Float, openness: Float) -> SIMD2<Float> {
        SIMD2(min(max(angle / (.pi / 2), 0), 1),
              eyeRows.lowerBound + (eyeRows.upperBound - eyeRows.lowerBound) * min(max(openness, 0), 1))
    }

    // MARK: Lookup textures

    struct Textures {
        var color: TextureResource
        var roughness: TextureResource
        var specular: TextureResource
        var metallic: TextureResource
        var occlusion: TextureResource
    }

    /// Reflectance, roughness, specular and ambient occlusion over (`u`, `v`); each value is in 0...1.
    struct Sample: Equatable {
        var color: SIMD3<Float>
        var roughness: Float
        var specular: Float
        var occlusion: Float
        var metallic: Float = 0
    }

    /// Angles on the eyeball, in degrees from the line of sight.
    static let pupilAngle: Float = 10, irisAngle: Float = 33

    // Two lookup rows per finish, below the clay and eye bands. No material
    // boundary crosses a triangle. The other coordinate carries edge shading.
    private static let finishes: [(color: SIMD3<Float>, roughness: Float, specular: Float, metallic: Float)] = [
        (SIMD3(0.78, 0.822, 0.87), 0.29, 0.43, 0.05), // satin shell
        (SIMD3(0.035, 0.049, 0.066), 0.72, 0.21, 0), // flex joints
        (SIMD3(0.35, 0.43, 0.52), 0.265, 0.54, 0.78), // bearings
        (SIMD3(0.007, 0.029, 0.052), 0.14, 0.62, 0.22), // visor
        (SIMD3(1, 0.182, 0.025), 0.33, 0.39, 0.12), // left
        (SIMD3(0.015, 0.52, 0.81), 0.33, 0.39, 0.12), // right
        (SIMD3(0.115, 0.15, 0.2), 0.38, 0.42, 0.48) // trim
    ]

    static func coatings(_ data: Data, count: Int) -> [SIMD2<Float>]? {
        guard (1...65_536).contains(count), data.count == 12 + 2 * count,
              data.prefix(8).elementsEqual("NBSCOAT1".utf8),
              data.withUnsafeBytes({ Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self))) }) == count
        else { return nil }
        var result = [SIMD2<Float>]()
        result.reserveCapacity(count)
        for offset in stride(from: data.startIndex + 12, to: data.endIndex, by: 2) {
            let id = Int(data[offset])
            guard finishes.indices.contains(id) else { return nil }
            result.append(SIMD2(Float(data[offset + 1]) / 255, (Float(id) + 0.5) / 32))
        }
        return result
    }

    static func sample(u: Float, v: Float) -> Sample {
        func smooth(_ a: Float, _ b: Float, _ x: Float) -> Float { StageGeometry.smoothstep(a, b, x) }
        if v >= 0 && v < Float(finishes.count) / 32 {
            let finish = finishes[Int(v * 32)]
            return Sample(color: finish.color * (0.3 + 0.7 * u), roughness: finish.roughness,
                          specular: finish.specular * u, occlusion: 0.4 + 0.6 * u, metallic: finish.metallic)
        }
        if v < 0.5 {
            // Clay. Creases go darker and a little warmer, and lose their highlight: a vertex normal in a fold can
            // face away from the viewer, where the reflection term would otherwise flare white.
            let shade = smooth(0.05, 0.95, u)
            let crease = SIMD3<Float>(0.40, 0.365, 0.34)
            return Sample(color: StagePalette.skin * simd_mix(crease, SIMD3(repeating: 1), SIMD3(repeating: shade)),
                          roughness: 0.78 - 0.2 * shade, specular: 0.34 * smooth(0.4, 0.85, u),
                          occlusion: 0.3 + 0.7 * shade)
        }
        // An eyeball, painted in greys: pupil, iris with a darker rim, and the white.
        let angle = u * 90
        let openness = min(max((v - eyeRows.lowerBound) / (eyeRows.upperBound - eyeRows.lowerBound), 0), 1)
        var value: Float = 0.05
        value = simd_mix(value, 0.34, smooth(pupilAngle - 1, pupilAngle + 1, angle))
        value = simd_mix(value, 0.2, smooth(irisAngle - 5, irisAngle - 1, angle))
        value = simd_mix(value, 0.86, smooth(irisAngle - 1, irisAngle + 1.5, angle))
        let lid = 0.5 + 0.5 * smooth(0.1, 0.8, openness)
        return Sample(color: SIMD3(repeating: value * lid) * SIMD3(1, 0.99, 0.97), roughness: 0.2,
                      specular: 0.5 * smooth(0.15, 0.6, openness), occlusion: 0.4 + 0.6 * openness)
    }

    @MainActor static let textures: Textures? = {
        let width = 256, height = 64
        var color = [UInt8](repeating: 255, count: width * height * 4)
        var roughness = color, specular = color, occlusion = color, metallic = color
        func byte(_ x: Float) -> UInt8 { UInt8(min(max(x, 0), 1) * 255 + 0.5) }
        for y in 0..<height {
            for x in 0..<width {
                let s = sample(u: (Float(x) + 0.5) / Float(width), v: (Float(y) + 0.5) / Float(height))
                let o = 4 * (y * width + x)
                // The colour image is sRGB.
                for c in 0..<3 { color[o + c] = byte(pow(s.color[c], 1 / 2.2)) }
                for c in 0..<3 {
                    roughness[o + c] = byte(s.roughness)
                    specular[o + c] = byte(s.specular)
                    occlusion[o + c] = byte(s.occlusion)
                    metallic[o + c] = byte(s.metallic)
                }
            }
        }
        @MainActor func texture(_ pixels: [UInt8], _ semantic: TextureResource.Semantic) -> TextureResource? {
            guard let image = StageGeometry.image(pixels, width: width, height: height, alpha: false) else { return nil }
            return try? TextureResource(image: image, options: .init(semantic: semantic, mipmapsMode: .none))
        }
        guard let c = texture(color, .color), let r = texture(roughness, .raw), let s = texture(specular, .raw),
              let o = texture(occlusion, .raw),
              let m = texture(metallic, .raw) else { return nil }
        return Textures(color: c, roughness: r, specular: s, metallic: m, occlusion: o)
    }()

    /// The skin's material: clay that reads its creases and its eyes from the lookup textures.
    @MainActor static func material() -> PhysicallyBasedMaterial {
        var m = PhysicallyBasedMaterial()
        m.metallic = 0.0
        if let t = textures {
            // Nearest rows, linear along a row: `v` only selects a band.
            let descriptor = MTLSamplerDescriptor()
            descriptor.minFilter = .linear
            descriptor.magFilter = .linear
            descriptor.mipFilter = .notMipmapped
            descriptor.sAddressMode = .clampToEdge
            descriptor.tAddressMode = .clampToEdge
            let sampler = MaterialParameters.Texture.Sampler(descriptor)
            m.baseColor = .init(tint: .white, texture: .init(t.color, sampler: sampler))
            m.roughness = .init(scale: 1, texture: .init(t.roughness, sampler: sampler))
            m.specular = .init(scale: 1, texture: .init(t.specular, sampler: sampler))
            m.metallic = .init(scale: 1, texture: .init(t.metallic, sampler: sampler))
            m.ambientOcclusion = .init(texture: .init(t.occlusion, sampler: sampler))
        } else {
            m.baseColor = .init(tint: StagePalette.nsColor(StagePalette.skin))
            m.roughness = 0.58
            m.specular = .init(floatLiteral: 0.33)
        }
        return m
    }
}

/// How open each vertex of a mesh is to its surroundings: rays over the hemisphere about the vertex normal, each
/// counted by how near it meets the mesh within `reach`. 1 is fully open.
enum StageOcclusion {
    static func openness(positions: [SIMD3<Float>], indices: [UInt32], reach: Float = 0.12, rays: Int = 40) -> [Float] {
        let count = positions.count, triangles = indices.count / 3
        guard count > 0, triangles > 0, reach > 0, rays > 0 else { return Array(repeating: 1, count: count) }
        var normals = [SIMD3<Float>](repeating: .zero, count: count)
        var lo = positions[0], hi = positions[0]
        for p in positions { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        for t in 0..<triangles {
            let a = Int(indices[3 * t]), b = Int(indices[3 * t + 1]), c = Int(indices[3 * t + 2])
            let face = simd_cross(positions[b] - positions[a], positions[c] - positions[a])
            normals[a] += face; normals[b] += face; normals[c] += face
        }

        // Triangles by grid cell.
        let cell = max(reach / 6, simd_reduce_max(hi - lo) / 256)
        lo -= SIMD3(repeating: cell); hi += SIMD3(repeating: cell)
        let dims = SIMD3<Int32>((hi - lo) / cell, rounding: .up)
        let nx = Int(dims.x), ny = Int(dims.y), nz = Int(dims.z)
        func cellRange(_ t: Int) -> (SIMD3<Int32>, SIMD3<Int32>) {
            let a = positions[Int(indices[3 * t])], b = positions[Int(indices[3 * t + 1])], c = positions[Int(indices[3 * t + 2])]
            let first = SIMD3<Int32>((simd_min(a, simd_min(b, c)) - lo) / cell, rounding: .down)
            let last = SIMD3<Int32>((simd_max(a, simd_max(b, c)) - lo) / cell, rounding: .down)
            return (simd_clamp(first, .zero, dims &- 1), simd_clamp(last, .zero, dims &- 1))
        }
        var starts = [Int32](repeating: 0, count: nx * ny * nz + 1)
        for t in 0..<triangles {
            let (a, b) = cellRange(t)
            for z in a.z...b.z { for y in a.y...b.y { for x in a.x...b.x { starts[(Int(z) * ny + Int(y)) * nx + Int(x) + 1] += 1 } } }
        }
        for i in 1..<starts.count { starts[i] += starts[i - 1] }
        var fill = starts
        var members = [Int32](repeating: 0, count: Int(starts[starts.count - 1]))
        for t in 0..<triangles {
            let (a, b) = cellRange(t)
            for z in a.z...b.z { for y in a.y...b.y { for x in a.x...b.x {
                let c = (Int(z) * ny + Int(y)) * nx + Int(x)
                members[Int(fill[c])] = Int32(t); fill[c] += 1
            } } }
        }

        // Cosine-weighted directions about +z.
        var directions: [SIMD3<Float>] = []
        for i in 0..<rays {
            let u = (Float(i) + 0.5) / Float(rays)
            var bits = UInt32(truncatingIfNeeded: i), radical: Float = 0, f: Float = 0.5
            while bits > 0 { if bits & 1 == 1 { radical += f }; bits >>= 1; f /= 2 }
            let r = u.squareRoot(), phi = 2 * Float.pi * radical
            directions.append(SIMD3(r * cos(phi), r * sin(phi), (1 - u).squareRoot()))
        }

        var result = [Float](repeating: 1, count: count)
        let chunk = 512, chunks = (count + chunk - 1) / chunk
        result.withUnsafeMutableBufferPointer { out in
            nonisolated(unsafe) let out = out
            positions.withUnsafeBufferPointer { P in
                indices.withUnsafeBufferPointer { I in
                    members.withUnsafeBufferPointer { M in
                        starts.withUnsafeBufferPointer { S in
                            nonisolated(unsafe) let P = P, I = I, M = M, S = S
                            DispatchQueue.concurrentPerform(iterations: chunks) { [normals, directions, lo] k in
                                for i in (k * chunk)..<min(count, (k + 1) * chunk) {
                                    let length = simd_length(normals[i])
                                    guard length > 0 else { continue }
                                    let n = normals[i] / length
                                    let helper: SIMD3<Float> = abs(n.x) < 0.8 ? SIMD3(1, 0, 0) : SIMD3(0, 1, 0)
                                    var tangent = simd_normalize(simd_cross(n, helper)), bitangent = simd_cross(n, tangent)
                                    // Turn the pattern by a different angle at each vertex.
                                    let turn = Float((UInt32(truncatingIfNeeded: i) &* 2_654_435_761) >> 8) / Float(1 << 24) * 2 * .pi
                                    let (c, s) = (cos(turn), sin(turn))
                                    (tangent, bitangent) = (tangent * c + bitangent * s, bitangent * c - tangent * s)
                                    let origin = P[i] + n * (reach * 0.004)
                                    var blocked: Float = 0
                                    for d in directions {
                                        let direction = tangent * d.x + bitangent * d.y + n * d.z
                                        // Walk the cells the ray crosses, nearest first.
                                        let local = (origin - lo) / cell
                                        var at = SIMD3<Int32>(local, rounding: .down)
                                        let step = SIMD3<Int32>(direction.x < 0 ? -1 : 1, direction.y < 0 ? -1 : 1, direction.z < 0 ? -1 : 1)
                                        var next = SIMD3<Float>(repeating: .infinity), delta = next
                                        for a in 0..<3 where abs(direction[a]) > 1e-9 {
                                            let edge = Float(at[a]) + (step[a] > 0 ? 1 : 0)
                                            next[a] = (edge - local[a]) * cell / direction[a]
                                            delta[a] = cell / abs(direction[a])
                                        }
                                        var best = reach, entered: Float = 0
                                        while entered < best, at.x >= 0, at.y >= 0, at.z >= 0, at.x < dims.x, at.y < dims.y, at.z < dims.z {
                                            let cellIndex = (Int(at.z) * ny + Int(at.y)) * nx + Int(at.x)
                                            for m in Int(S[cellIndex])..<Int(S[cellIndex + 1]) {
                                                let t = 3 * Int(M[m])
                                                let a = P[Int(I[t])], e1 = P[Int(I[t + 1])] - a, e2 = P[Int(I[t + 2])] - a
                                                let h = simd_cross(direction, e2), det = simd_dot(e1, h)
                                                if abs(det) < 1e-12 { continue }
                                                let inv = 1 / det, q = origin - a, u = simd_dot(q, h) * inv
                                                if u < 0 || u > 1 { continue }
                                                let w = simd_cross(q, e1), v = simd_dot(direction, w) * inv
                                                if v < 0 || u + v > 1 { continue }
                                                let distance = simd_dot(e2, w) * inv
                                                if distance > 1e-5, distance < best { best = distance }
                                            }
                                            let axis = next.x < next.y ? (next.x < next.z ? 0 : 2) : (next.y < next.z ? 1 : 2)
                                            entered = next[axis]
                                            next[axis] += delta[axis]
                                            at[axis] &+= step[axis]
                                        }
                                        blocked += 1 - best / reach
                                    }
                                    out[i] = 1 - blocked / Float(rays)
                                }
                            }
                        }
                    }
                }
            }
        }

        // One pass of averaging with the neighbours takes out the grain of a few dozen rays.
        var sum = result, weight = [Float](repeating: 1, count: count)
        for t in 0..<triangles {
            let a = Int(indices[3 * t]), b = Int(indices[3 * t + 1]), c = Int(indices[3 * t + 2])
            sum[a] += result[b] + result[c]; sum[b] += result[a] + result[c]; sum[c] += result[a] + result[b]
            weight[a] += 2; weight[b] += 2; weight[c] += 2
        }
        for i in 0..<count { result[i] = sum[i] / weight[i] }
        return result
    }
}

extension StageBodyAsset {
    /// An eyeball: a separate piece of the mesh, made a true sphere.
    struct Eye: Sendable, Equatable {
        var vertices: [Int]
        var center: SIMD3<Float>
        var radius: Float
    }

    /// Finds the eyeballs (the pieces of the mesh that are not joined to the body) and rounds each to the sphere that
    /// fits it: the eyeballs of the source meshes carry a modelled cornea and iris that read as noise at the stage's
    /// scale. Then takes how open every vertex is from `baked` (a `.nbsshade` file) or, without one, measures it,
    /// which takes seconds in an optimised build and minutes in a debug one.
    mutating func prepareShading(baked: Data? = nil) {
        let count = positions.count
        var parent = Array(0..<count)
        func find(_ i: Int) -> Int {
            var r = i
            while parent[r] != r { r = parent[r] }
            var j = i
            while parent[j] != r { (parent[j], j) = (r, parent[j]) }
            return r
        }
        for t in stride(from: 0, to: indices.count, by: 3) {
            let a = find(Int(indices[t])), b = find(Int(indices[t + 1])), c = find(Int(indices[t + 2]))
            parent[b] = a; parent[c] = a
        }
        var pieces: [Int: [Int]] = [:]
        for i in 0..<count { pieces[find(i), default: []].append(i) }
        let body = pieces.values.map(\.count).max() ?? 0
        eyes = []
        for piece in pieces.values.sorted(by: { $0[0] < $1[0] }) where piece.count >= 12 && piece.count < body / 10 {
            var center = piece.reduce(SIMD3<Float>.zero) { $0 + positions[$1] } / Float(piece.count)
            var radius: Float = 0
            for _ in 0..<24 {
                radius = piece.reduce(0) { $0 + simd_length(positions[$1] - center) } / Float(piece.count)
                var next = SIMD3<Float>.zero
                for i in piece {
                    let d = positions[i] - center, l = simd_length(d)
                    next += positions[i] - (l > 1e-9 ? d / l * radius : .zero)
                }
                center = next / Float(piece.count)
            }
            guard radius > 0.003, radius < 0.03 else { continue }
            for i in piece {
                let d = positions[i] - center, l = simd_length(d)
                if l > 1e-9 { positions[i] = center + d / l * radius }
            }
            eyes.append(Eye(vertices: piece, center: center, radius: radius))
        }
        smoothPelvis()
        openness = baked.flatMap { Self.openness(from: $0, count: count) } ?? StageOcclusion.openness(positions: positions, indices: indices)
    }

    /// Smooths the front of the pelvis into a plain mannequin form: the source meshes are anatomical, and the stage
    /// shows a figure for studying a gait, in screenshots and recordings too.
    private mutating func smoothPelvis() {
        let stature = positions.reduce(0) { max($0, $1.y) }
        let hips = (head(.thighL) + head(.thighR)) / 2
        let center = SIMD3(hips.x + 0.035 * stature, hips.y - 0.065 * stature, 0), radius = 0.08 * stature
        var hold = [Float](repeating: 0, count: positions.count)
        for (i, p) in positions.enumerated() {
            hold[i] = 1 - StageGeometry.smoothstep(0.55, 1, simd_length((p - center) * SIMD3(1, 1, 1.8)) / radius)
        }
        var neighbours: [Int: Set<Int>] = [:]
        for t in stride(from: 0, to: indices.count, by: 3) {
            let v = [Int(indices[t]), Int(indices[t + 1]), Int(indices[t + 2])]
            for k in 0..<3 where hold[v[k]] > 0 { neighbours[v[k], default: []].formUnion([v[(k + 1) % 3], v[(k + 2) % 3]]) }
        }
        for _ in 0..<400 {
            var next = positions
            for (i, around) in neighbours {
                let mean = around.reduce(SIMD3<Float>.zero) { $0 + positions[$1] } / Float(around.count)
                next[i] = simd_mix(positions[i], mean, SIMD3(repeating: 0.8 * hold[i]))
            }
            positions = next
        }
    }

    /// File layout: `NBSSHADE`, the vertex count (UInt32, little-endian), then one byte a vertex (255 is fully open).
    private static let shadeMagic = Array("NBSSHADE".utf8)

    static func openness(from data: Data, count: Int) -> [Float]? {
        guard data.count == 12 + count, Array(data.prefix(8)) == shadeMagic,
              data.subdata(in: 8..<12).withUnsafeBytes({ UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) }) == UInt32(count)
        else { return nil }
        return data.dropFirst(12).map { Float($0) / 255 }
    }

    var bakedShading: Data {
        var data = Data(Self.shadeMagic)
        withUnsafeBytes(of: UInt32(openness.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(contentsOf: openness.map { UInt8(min(max($0, 0), 1) * 255 + 0.5) })
        return data
    }
}
