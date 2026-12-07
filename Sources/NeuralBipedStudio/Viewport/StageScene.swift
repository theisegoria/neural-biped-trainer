import NeuralBipedKit
import RealityKit
import simd

/// The RealityKit scene of the stage: camera, a light rig that turns with the view, the ground, one entity per
/// header shape under one pivot per body, and the overlays. It is built from a `StageScenePlan` and then only has
/// transforms written into it.
@MainActor
final class StageScene {
    let root = Entity()
    let camera = Entity()
    /// Parent of the key, fill and rim lights; turned with the camera's yaw so limbs stay lit from any orbit angle.
    private let lightRig = Entity()
    let ground: ModelEntity?
    private let figure = Entity()
    let overlays = StageOverlayEntities()
    private let meshes = StageMeshes()
    private let imageLight: Entity?

    private(set) var plan: StageScenePlan?
    /// Body pivots, indexed by body; nil for bodies without shapes.
    private var bodyEntities: [Entity?] = []
    /// One entity per header shape, in header order.
    private(set) var shapeEntities: [ModelEntity] = []
    private var materials: [MaterialKey: PhysicallyBasedMaterial] = [:]
    private var highlighted: Int?
    private var lastCamera: StageCamera?
    private var lastGroundCell = SIMD2<Int>(Int.min, Int.min)

    private struct MaterialKey: Hashable {
        var side: StageBodySide
        var part: StageBodyPart
        var selected: Bool
    }

    /// Side of the ground square, in metres. It is recentred under the camera target in whole metres, so the grid
    /// stays fixed to the world while the figure walks away.
    static let groundSize: Float = 36

    init() {
        root.addChild(figure)
        root.addChild(overlays.root)
        camera.components.set(PerspectiveCameraComponent(near: StageCamera.near, far: StageCamera.far,
                                                         fieldOfViewInDegrees: StageCamera.default.fieldOfView))
        root.addChild(camera)

        // Key: warm, high, front-left of the view, casting the shadow. Fill: cool and low from the other side.
        // Rim: from behind, to separate the figure from the dark backdrop.
        let key = DirectionalLight()
        key.light.intensity = 2_600
        key.light.color = StagePalette.nsColor([1.0, 0.96, 0.90])
        key.shadow = DirectionalLightComponent.Shadow(maximumDistance: 6, depthBias: 2)
        key.look(at: .zero, from: [-1.4, 2.6, 1.8], relativeTo: nil)
        let fill = DirectionalLight()
        fill.light.intensity = 650
        fill.light.color = StagePalette.nsColor([0.78, 0.85, 1.0])
        fill.look(at: .zero, from: [2.0, 0.8, 1.2], relativeTo: nil)
        let rim = DirectionalLight()
        rim.light.intensity = 1_500
        rim.light.color = StagePalette.nsColor([0.82, 0.88, 1.0])
        rim.look(at: .zero, from: [0.6, 1.6, -2.4], relativeTo: nil)
        for l in [key, fill, rim] { lightRig.addChild(l) }
        root.addChild(lightRig)

        if let image = StageGeometry.image(StageGeometry.studioPixels(width: 256, height: 128), width: 256, height: 128, alpha: false),
           let environment = try? EnvironmentResource(equirectangular: image) {
            let ibl = Entity()
            ibl.components.set(ImageBasedLightComponent(source: .single(environment), intensityExponent: 0.2))
            root.addChild(ibl)
            imageLight = ibl
        } else {
            imageLight = nil
        }

        ground = Self.makeGround()
        if let ground { root.addChild(ground) }
    }

    private static func makeGround() -> ModelEntity? {
        let size = 1024
        let pixels = StageGeometry.groundPixels(size: size, metres: groundSize, fadeStart: 4, fadeEnd: groundSize / 2 - 1)
        var alphaPixels = pixels
        for i in stride(from: 0, to: alphaPixels.count, by: 4) {
            let a = pixels[i + 3]
            alphaPixels[i] = a; alphaPixels[i + 1] = a; alphaPixels[i + 2] = a; alphaPixels[i + 3] = 255
        }
        guard let colorImage = StageGeometry.image(pixels, width: size, height: size, alpha: false),
              let alphaImage = StageGeometry.image(alphaPixels, width: size, height: size, alpha: false),
              let color = try? TextureResource(image: colorImage, options: .init(semantic: .color, mipmapsMode: .allocateAndGenerateAll)),
              let alpha = try? TextureResource(image: alphaImage, options: .init(semantic: .raw, mipmapsMode: .allocateAndGenerateAll))
        else { return nil }
        var m = PhysicallyBasedMaterial()
        m.baseColor = .init(tint: .white, texture: .init(color))
        // No specular: at grazing angles the default Fresnel reflection of the environment turns the far floor
        // light grey and hides the fade into the backdrop.
        m.roughness = 1.0
        m.metallic = 0.0
        m.specular = .init(floatLiteral: 0)
        m.blending = .transparent(opacity: .init(scale: 1, texture: .init(alpha)))
        let plane = ModelEntity(mesh: .generatePlane(width: groundSize, depth: groundSize), materials: [m])
        plane.components.set(GroundingShadowComponent(castsShadow: false, receivesShadow: true))
        return plane
    }

    // MARK: Building

    /// Builds the figure for a plan, replacing any previous one. Bodies stay hidden until `apply(_:)`.
    func build(_ plan: StageScenePlan) {
        for child in Array(figure.children) { child.removeFromParent() }
        self.plan = plan
        highlighted = nil
        bodyEntities = Array(repeating: nil, count: plan.bodyCount)
        shapeEntities = []
        shapeEntities.reserveCapacity(plan.shapes.count)
        for s in plan.shapes {
            let body: Entity
            if let existing = bodyEntities[s.bodyIndex] {
                body = existing
            } else {
                body = Entity()
                body.name = plan.bodyNames[s.bodyIndex]
                body.isEnabled = false
                figure.addChild(body)
                bodyEntities[s.bodyIndex] = body
            }
            let e = ModelEntity(mesh: meshes.resource(for: s.mesh), materials: [material(side: s.side, part: s.part, selected: false)])
            e.transform = Transform(scale: .one, rotation: s.localOrientation, translation: s.localPosition)
            e.components.set(GroundingShadowComponent(castsShadow: true))
            if let imageLight { e.components.set(ImageBasedLightReceiverComponent(imageBasedLight: imageLight)) }
            body.addChild(e)
            shapeEntities.append(e)
        }
        overlays.hideAll()
    }

    /// Removes the figure (no character).
    func clear() {
        for child in Array(figure.children) { child.removeFromParent() }
        plan = nil
        bodyEntities = []
        shapeEntities = []
        highlighted = nil
        overlays.hideAll()
    }

    private func material(side: StageBodySide, part: StageBodyPart, selected: Bool) -> PhysicallyBasedMaterial {
        let key = MaterialKey(side: side, part: part, selected: selected)
        if let m = materials[key] { return m }
        var m = PhysicallyBasedMaterial()
        m.baseColor = .init(tint: StagePalette.nsColor(StagePalette.body(side: side, part: part)))
        m.roughness = part == .foot || part == .hand ? 0.7 : 0.5
        m.metallic = 0.0
        m.clearcoat = .init(floatLiteral: 0.15)
        m.clearcoatRoughness = .init(floatLiteral: 0.4)
        if selected {
            m.emissiveColor = .init(color: StagePalette.nsColor(StagePalette.selection))
            m.emissiveIntensity = 0.35
        }
        materials[key] = m
        return m
    }

    // MARK: Per frame

    /// Writes body transforms. Bodies past the pose's count stay as they were.
    func apply(_ pose: StagePose) {
        let n = min(pose.bodyCount, bodyEntities.count)
        for b in 0..<n {
            guard let e = bodyEntities[b] else { continue }
            if !e.isEnabled { e.isEnabled = true }
            e.transform = Transform(scale: .one, rotation: pose.orientations[b], translation: pose.positions[b])
        }
    }

    /// Hides every body until the next pose.
    func hideBodies() {
        for case let e? in bodyEntities where e.isEnabled { e.isEnabled = false }
    }

    /// Glows the selected body's shapes.
    func highlight(body: Int?) {
        guard body != highlighted, let plan else { return }
        for (i, s) in plan.shapes.enumerated() where s.bodyIndex == highlighted || s.bodyIndex == body {
            shapeEntities[i].model?.materials = [material(side: s.side, part: s.part, selected: s.bodyIndex == body)]
        }
        highlighted = body
    }

    /// Moves the camera, the light rig and the ground for a camera pose. A no-op when the camera did not change.
    func apply(_ c: StageCamera) {
        guard c != lastCamera else { return }
        lastCamera = c
        camera.transform = Transform(matrix: c.transform)
        if camera.components[PerspectiveCameraComponent.self]?.fieldOfViewInDegrees != c.fieldOfView {
            camera.components.set(PerspectiveCameraComponent(near: StageCamera.near, far: StageCamera.far, fieldOfViewInDegrees: c.fieldOfView))
        }
        lightRig.orientation = simd_quatf(angle: c.yaw - StageCameraPreset.threeQuarter.angles.yaw, axis: SIMD3(0, 1, 0))
        let t = c.target
        let cell = SIMD2(Int(t.x.rounded()), Int(t.z.rounded()))
        if cell != lastGroundCell, t.x.isFinite, t.z.isFinite {
            lastGroundCell = cell
            ground?.position = SIMD3(Float(cell.x), 0, Float(cell.y))
        }
    }

    /// The bounding sphere of the posed figure (centre, radius), or nil before the first pose.
    func bounds(_ pose: StagePose) -> (center: SIMD3<Float>, radius: Float)? {
        guard let plan, !plan.shapes.isEmpty else { return nil }
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for s in plan.shapes where s.bodyIndex < pose.bodyCount {
            let c = pose.positions[s.bodyIndex] + pose.orientations[s.bodyIndex].act(s.localPosition)
            let r = s.mesh.boundingRadius
            lo = simd_min(lo, c - r); hi = simd_max(hi, c + r)
        }
        guard lo.x.isFinite, hi.x.isFinite else { return nil }
        return ((lo + hi) / 2, simd_length(hi - lo) / 2)
    }
}
