import Metal
import NeuralBipedKit
import RealityKit
import simd

/// Rough ground as the stage draws it: the training environment's seeded height field
/// (`BipedEnvironmentConfiguration.Terrain.field()`), one vertex per sample at the height MuJoCo compiles for it
/// (`SimulationOptions.HeightField.surfaceHeights` at `samplePosition(row:column:)`), in stage axes. Skirts drop from
/// the field's edges to the floor, as the field's solid base does in the physics. Outside the field the physics and
/// the stage both have the level floor.
struct StageTerrainMesh: Equatable, Sendable {
    private var boxes: [SimulationOptions.TerrainBox] = []
    enum Finish: UInt32 { case surface, wall, edge }
    private(set) var finishes: [Finish] = []
    let rows: Int
    let columns: Int
    /// Half the field's extent along stage x and z, in metres.
    let halfExtent: SIMD2<Float>
    /// Surface heights in metres, in `surfaceHeights` order: row by row from the field's -y edge (stage +z).
    let heights: [Float]
    private(set) var positions: [SIMD3<Float>] = []
    private(set) var normals: [SIMD3<Float>] = []
    /// World-locked texture coordinates, repeated once per metre.
    private(set) var uvs: [SIMD2<Float>] = []
    private(set) var indices: [UInt32] = []

    /// How far the drawn surface sits above the physics surface, so that where the field is level it still covers
    /// the floor plane instead of fighting it for depth.
    static let lift: Float = 0.0005

    /// A stepped course uses the exact collision boxes and flat normals on risers and treads.
    init?(boxes: [SimulationOptions.TerrainBox]) {
        guard !boxes.isEmpty else { return nil }
        self.boxes = boxes
        rows = 0
        columns = 0
        heights = []
        halfExtent = .init(Float(boxes.map { abs($0.center.x) + $0.halfExtents.x }.max() ?? 1),
                           Float(boxes.map { abs($0.center.y) + $0.halfExtents.y }.max() ?? 1))
        // Each step is a full-width layer. Split its top face into coplanar strips so
        // the nosing stays sharp, even when the entire course spans many metres.
        let frontSign: Float = (boxes.last?.center.x ?? 0) >= 0 ? -1 : 1
        for box in boxes {
            let center = StageAxes.stage(SIMD3<Float>(box.center))
            let r = SIMD3<Float>(Float(box.halfExtents.x), Float(box.halfExtents.z), Float(box.halfExtents.y))
            let x = SIMD3<Float>(r.x,0,0), y = SIMD3<Float>(0,r.y,0), z = SIMD3<Float>(0,0,r.z)
            let front = center.x + frontSign * r.x
            let inset = min(0.010, r.x * 0.1), band = min(0.019, r.x * 0.2)
            for (start, end, material) in [(0, inset, Finish.surface), (inset, inset + band, .edge),
                                             (inset + band, 2 * r.x, .surface)] {
                let mid = SIMD3(front - frontSign * (start + end) * 0.5, center.y + r.y, center.z)
                quad(mid, z, [(end - start) * 0.5, 0, 0], [0,1,0], material)
            }
            for (side,u,v) in [(x,y,z), (-x,z,y), (z,x,y), (-z,y,x)] {
                quad(center + side, u, v, simd_normalize(side), .wall)
            }
        }
    }

    private mutating func quad(_ face: SIMD3<Float>, _ u: SIMD3<Float>, _ v: SIMD3<Float>,
                               _ normal: SIMD3<Float>, _ finish: Finish) {
        let begin = UInt32(positions.count)
        for point in [face-u-v, face+u-v, face+u+v, face-u+v] {
            positions.append(point)
            normals.append(normal)
            uvs.append(Self.gridUV(point))
        }
        indices += [begin, begin+1, begin+2, begin, begin+2, begin+3]
        finishes += [finish, finish]
    }

    /// Nil when the field has no usable heights.
    init?(field: SimulationOptions.HeightField) {
        guard let surface = field.surfaceHeights, surface.allSatisfy(\.isFinite),
              field.halfSize.x.isFinite, field.halfSize.y.isFinite, field.halfSize.x > 0, field.halfSize.y > 0
        else { return nil }
        rows = field.rows
        columns = field.columns
        halfExtent = SIMD2(Float(field.halfSize.x), Float(field.halfSize.y))
        heights = surface.map { Float($0) }
        buildSurface(field)
        let faceCount = indices.count / 3
        buildSkirts()
        finishes = Array(repeating: .surface, count: faceCount)
        finishes += Array(repeating: .wall, count: indices.count / 3 - faceCount)
    }

    /// Sample spacing along stage x and along the field's rows (stage -z).
    private var spacing: SIMD2<Float> {
        SIMD2(2 * halfExtent.x / Float(columns - 1), 2 * halfExtent.y / Float(rows - 1))
    }

    private func height(_ row: Int, _ column: Int) -> Float { heights[row * columns + column] }

    static func gridUV(_ p: SIMD3<Float>) -> SIMD2<Float> {
        SIMD2(p.x + 0.5, 0.5 - p.z)
    }

    private mutating func buildSurface(_ field: SimulationOptions.HeightField) {
        let count = rows * columns
        positions.reserveCapacity(count + 4 * (rows + columns))
        normals.reserveCapacity(count + 4 * (rows + columns))
        uvs.reserveCapacity(count + 4 * (rows + columns))
        let step = spacing
        for row in 0..<rows {
            for column in 0..<columns {
                let at = field.samplePosition(row: row, column: column)
                let p = StageAxes.stage(SIMD3(Float(at.x), Float(at.y), height(row, column)))
                positions.append(p)
                uvs.append(Self.gridUV(p))
                // Central differences in MuJoCo axes; the normal (-dh/dx, -dh/dy, 1) maps to stage (-dh/dx, 1, dh/dy).
                let c0 = max(column - 1, 0), c1 = min(column + 1, columns - 1)
                let r0 = max(row - 1, 0), r1 = min(row + 1, rows - 1)
                let dx = (height(row, c1) - height(row, c0)) / (Float(c1 - c0) * step.x)
                let dy = (height(r1, column) - height(r0, column)) / (Float(r1 - r0) * step.y)
                normals.append(simd_normalize(SIMD3(-dx, 1, dy)))
            }
        }
        // Two triangles a cell, split along the diagonal from (row, column) to (row + 1, column + 1), wound
        // counter-clockwise seen from above.
        indices.reserveCapacity(6 * (rows - 1) * (columns - 1) + 24 * (rows + columns))
        for row in 0..<(rows - 1) {
            for column in 0..<(columns - 1) {
                let a = UInt32(row * columns + column), b = a + 1, d = a + UInt32(columns), e = d + 1
                indices += [a, b, e, a, e, d]
            }
        }
    }

    /// One wall per edge, from the edge's heights down to the floor, facing out.
    private mutating func buildSkirts() {
        let last = rows - 1, end = columns - 1
        let edges: [(samples: [Int], outward: SIMD3<Float>)] = [
            ((0..<columns).map { $0 }, [0, 0, 1]),
            ((0..<columns).map { last * columns + $0 }, [0, 0, -1]),
            ((0..<rows).map { $0 * columns }, [-1, 0, 0]),
            ((0..<rows).map { $0 * columns + end }, [1, 0, 0]),
        ]
        for edge in edges {
            let first = UInt32(positions.count)
            for sample in edge.samples {
                let top = positions[sample]
                positions += [top, SIMD3(top.x, 0, top.z)]
                normals += [edge.outward, edge.outward]
                uvs += [uvs[sample], uvs[sample]]
            }
            for i in 0..<UInt32(edge.samples.count - 1) {
                let t0 = first + 2 * i, b0 = t0 + 1, t1 = t0 + 2, b1 = t0 + 3
                indices += [t0, b0, t1, t1, b0, b1]
            }
        }
    }

    /// The drawn surface's height (without `lift`) and unit normal under stage point (`x`, `z`), on the same
    /// triangles the mesh draws; nil outside the field, where the floor is.
    func surface(x: Float, z: Float) -> (height: Float, normal: SIMD3<Float>)? {
        if !boxes.isEmpty {
            for box in boxes.reversed() where abs(Double(x) - box.center.x) <= box.halfExtents.x &&
                abs(-Double(z) - box.center.y) <= box.halfExtents.y {
                return (Float(box.center.z + box.halfExtents.z), [0, 1, 0])
            }
            return nil
        }
        let step = spacing
        let u = (x + halfExtent.x) / step.x, w = (halfExtent.y - z) / step.y
        guard u.isFinite, w.isFinite, u >= 0, w >= 0, u <= Float(columns - 1), w <= Float(rows - 1) else { return nil }
        let column = min(Int(u), columns - 2), row = min(Int(w), rows - 2)
        let fu = u - Float(column), fw = w - Float(row)
        let ha = height(row, column), hb = height(row, column + 1)
        let hd = height(row + 1, column), he = height(row + 1, column + 1)
        let h: Float, dx: Float, dy: Float
        if fu >= fw {
            h = ha + fu * (hb - ha) + fw * (he - hb)
            dx = (hb - ha) / step.x
            dy = (he - hb) / step.y
        } else {
            h = ha + fu * (he - hd) + fw * (hd - ha)
            dx = (he - hd) / step.x
            dy = (hd - ha) / step.y
        }
        return (h, simd_normalize(SIMD3(-dx, 1, dy)))
    }
}

@MainActor
extension StageTerrainMesh {
    // A single one-metre texture for every layout. Slopes and stairs keep the same
    // plan-view scale as the floor. No new textures are generated when seeking.
    static let surfaceMaterial: PhysicallyBasedMaterial? = {
        let size = 256
        let pixels = StageGeometry.groundPixels(size: size, metres: 1, fadeStart: 4, fadeEnd: 5)
        guard let image = StageGeometry.image(pixels, width: size, height: size, alpha: false),
              let texture = try? TextureResource(image: image, options: .init(semantic: .color,
                                                                               mipmapsMode: .allocateAndGenerateAll))
        else { return nil }
        let sampling = MTLSamplerDescriptor()
        sampling.sAddressMode = .repeat
        sampling.tAddressMode = .repeat
        sampling.minFilter = .linear
        sampling.magFilter = .linear
        sampling.mipFilter = .linear
        sampling.maxAnisotropy = 8
        var material = PhysicallyBasedMaterial()
        material.baseColor = .init(tint: .white, texture: .init(texture, sampler: .init(sampling)))
        material.roughness = 0.93
        material.specular = .init(floatLiteral: 0.075)
        return material
    }()

    /// Opaque treads hide the layers below them. Vertical faces use a dedicated
    /// material to avoid stretching a single row of grid pixels across each riser.
    func makeEntity() -> ModelEntity? {
        var descriptor = MeshDescriptor(name: "terrain")
        descriptor.positions = MeshBuffer(positions)
        descriptor.normals = MeshBuffer(normals)
        descriptor.textureCoordinates = MeshBuffer(uvs)
        descriptor.primitives = .triangles(indices)
        descriptor.materials = .perFace(finishes.map(\.rawValue))
        guard let mesh = try? MeshResource.generate(from: [descriptor]) else { return nil }
        var surface = Self.surfaceMaterial ?? PhysicallyBasedMaterial()
        if Self.surfaceMaterial == nil { surface.baseColor = .init(tint: StagePalette.nsColor(StagePalette.ground)) }
        var wall = PhysicallyBasedMaterial()
        wall.baseColor = .init(tint: StagePalette.nsColor([0.16, 0.204, 0.255]))
        wall.roughness = 0.84
        wall.faceCulling = .none
        var materials = [surface, wall]
        if !boxes.isEmpty {
            var edge = PhysicallyBasedMaterial()
            edge.baseColor = .init(tint: StagePalette.nsColor([0.89, 0.685, 0.39]))
            edge.roughness = 0.61
            materials.append(edge)
        }
        let entity = ModelEntity(mesh: mesh, materials: materials)
        entity.name = "terrain"
        entity.position.y = Self.lift
        entity.components.set(GroundingShadowComponent(castsShadow: false, receivesShadow: true))
        return entity
    }
}
