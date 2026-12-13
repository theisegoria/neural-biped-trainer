import RealityKit
import simd

/// A short-range ambient shadow under each foot collider. All dimensions are in stage metres.
struct StageFootprint {
    var position: SIMD3<Float>
    var scale: SIMD3<Float>
    var yaw: Float
    var opacity: Float

    init(shape: StageShapePlan, pose: StagePose) {
        let b = shape.bodyIndex
        let center = pose.positions[b] + pose.orientations[b].act(shape.localPosition)
        let rotation = simd_float3x3(pose.orientations[b] * shape.localOrientation)
        // Use the foot's longest in-plane axis for capsules, boxes and toe segments.
        let axis: SIMD3<Float> = switch shape.mesh {
        case let .box(size): size.x >= size.z ? rotation.columns.0 : rotation.columns.2
        case .capsule: rotation.columns.1
        case .sphere: [1, 0, 0]
        }
        func extent(_ direction: SIMD3<Float>) -> Float {
            switch shape.mesh {
            case let .box(size): simd_dot(simd_abs(rotation.transpose * direction), size * 0.5)
            case let .capsule(radius, height): radius + 0.5 * height * abs(simd_dot(direction, axis))
            case let .sphere(radius): radius
            }
        }
        let projected = SIMD3(axis.x, 0, axis.z)
        let forward = simd_length_squared(projected) > 1e-6 ? simd_normalize(projected) : SIMD3<Float>(1, 0, 0)
        let side = SIMD3(-forward.z, 0, forward.x)
        let gap = max(0, center.y - extent([0, 1, 0]))
        let length = max(0.015, extent(forward))
        let width = max(0.012, extent(side))
        let range = max(0.04, 1.8 * width)
        let proximity = 1 - StageGeometry.smoothstep(0, range, gap)
        opacity = 0.54 * proximity * proximity
        let spread = min(gap, range) * 2.3
        scale = [length * 3.8 + spread, 1, width * 4.4 + spread]
        yaw = -atan2(forward.z, forward.x)
        position = [center.x, 0.001, center.z]
    }
}

@MainActor
final class StageFootShadows {
    let root = Entity()
    private var patches: [(StageShapePlan, ModelEntity)] = []
    private static let mesh = MeshResource.generatePlane(width: 1, depth: 1)
    private static let material: UnlitMaterial? = {
        let size = 80
        var pixels = [UInt8](repeating: 255, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let u = 2 * (Float(x) + 0.5) / Float(size) - 1
                let v = 2 * (Float(y) + 0.5) / Float(size) - 1
                let r = min(u * u + v * v, 1)
                let density = (0.7 * exp(-5 * r) + 0.3 * exp(-2 * r)) * (1 - StageGeometry.smoothstep(0.5, 1, r))
                let offset = 4 * (x + y * size)
                for channel in 0..<3 { pixels[offset + channel] = UInt8(255 * density) }
            }
        }
        guard let image = StageGeometry.image(pixels, width: size, height: size, alpha: false),
              let mask = try? TextureResource(image: image, options: .init(semantic: .raw)) else { return nil }
        var material = UnlitMaterial(color: .black)
        material.blending = .transparent(opacity: .init(scale: 1, texture: .init(mask)))
        return material
    }()

    func build(_ shapes: [StageShapePlan], group: ModelSortGroup) {
        for (_, entity) in patches { entity.removeFromParent() }
        patches.removeAll(keepingCapacity: true)
        guard let material = Self.material else { return }
        for shape in shapes where shape.part == .foot {
            let entity = ModelEntity(mesh: Self.mesh, materials: [material])
            entity.components.set(DynamicLightShadowComponent(castsShadow: false))
            entity.components.set(GroundingShadowComponent(castsShadow: false, receivesShadow: false))
            entity.components.set(ModelSortGroupComponent(group: group, order: 1))
            entity.isEnabled = false
            root.addChild(entity)
            patches.append((shape, entity))
        }
    }

    func apply(_ pose: StagePose) {
        for (shape, entity) in patches {
            guard shape.bodyIndex < pose.bodyCount else { entity.isEnabled = false; continue }
            let patch = StageFootprint(shape: shape, pose: pose)
            entity.isEnabled = patch.opacity > 0.002
            guard entity.isEnabled else { continue }
            entity.transform = Transform(scale: patch.scale, rotation: simd_quatf(angle: patch.yaw, axis: [0, 1, 0]),
                                         translation: patch.position)
            entity.components.set(OpacityComponent(opacity: patch.opacity))
        }
    }
}
