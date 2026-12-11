import NeuralBipedKit
import RealityKit
import simd

/// The RealityKit scene of the stage: camera, fixed studio lights, the ground, the figure and the
/// overlays. The figure is a skin (`StageSkin`): one continuous body mesh, built from the first pose and re-posed
/// every frame. Until it is ready, and for a character it cannot be built for, the figure is its collision shapes:
/// one entity per header shape under one pivot per body.
@MainActor
final class StageScene {
    let root = Entity()
    let camera = Entity()
    /// Fixed studio lights keep shadows anchored to the floor as the camera moves.
    private let lightRig = Entity()
    private let contactShadows = StageFootShadows()
    private let floorOrder = ModelSortGroup()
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

    /// The body mesh, once built.
    private(set) var skin: StageSkin?
    private var metalSkinner: StageMetalSkinner?
    private var appliedPose = StagePose(bodyCount: 0)
    private var needsBodyPose = true
    private var needsSkinPose = true
    private var skinMesh: LowLevelMesh?
    private var skinScratch: [simd_float3x3] = []
    private var skinEntity: ModelEntity?
    /// Counts figures built, so a skin that finishes after its figure was replaced is dropped.
    private var figureGeneration = 0
    private var skinRequested = false
    /// Build the skin inside `apply(_:)` instead of in the background: for offscreen captures and tests, where the
    /// first frame must already show it.
    var buildsSkinSynchronously = false
    /// Which body a human-shaped character is drawn with. Changing it rebuilds the skin at the next pose.
    var bodyStyle: StageBodyStyle = .male {
        didSet {
            guard bodyStyle != oldValue else { return }
            dropSkin()
            updateFigureVisibility()
        }
    }
    /// Draw the collision shapes instead of the skin.
    var showsCollisionShapes = false {
        didSet { if showsCollisionShapes != oldValue { updateFigureVisibility() } }
    }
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
        root.addChild(contactShadows.root)
        root.addChild(overlays.root)
        camera.components.set(PerspectiveCameraComponent(near: StageCamera.near, far: StageCamera.far,
                                                         fieldOfViewInDegrees: StageCamera.default.fieldOfView))
        root.addChild(camera)

        // Key: warm, high, front-left of the view, casting the shadow. Fill: cool and low from the other side.
        // Rim: from behind, to separate the figure from the dark backdrop.
        let key = DirectionalLight()
        key.light.intensity = 2_600
        key.light.color = StagePalette.nsColor([1.0, 0.99, 0.97])
        var shadow = DirectionalLightComponent.Shadow(shadowProjection: .automatic(maximumDistance: 16), depthBias: 0.6)
        shadow.cascades = .automatic
        key.shadow = shadow
        key.look(at: .zero, from: [2.4, 3.8, 0.25], relativeTo: nil)
        let fill = DirectionalLight()
        fill.light.intensity = 650
        fill.light.color = StagePalette.nsColor([0.96, 0.98, 1])
        fill.look(at: .zero, from: [-1.2, 1.0, -2.8], relativeTo: nil)
        let rim = DirectionalLight()
        rim.light.intensity = 820
        rim.light.color = StagePalette.nsColor([0.97, 0.99, 1])
        rim.look(at: .zero, from: [-1.8, 2.4, 1.5], relativeTo: nil)
        for l in [key, fill, rim] { lightRig.addChild(l) }
        root.addChild(lightRig)

        if let environment = Self.environment {
            let ibl = Entity()
            ibl.components.set(ImageBasedLightComponent(source: .single(environment), intensityExponent: -0.6))
            root.addChild(ibl)
            imageLight = ibl
        } else {
            imageLight = nil
        }

        ground = Self.floorPrototype?.clone(recursive: false)
        if let ground {
            root.addChild(ground)
            ground.components.set(ModelSortGroupComponent(group: floorOrder, order: 0))
            if let imageLight { ground.components.set(ImageBasedLightReceiverComponent(imageBasedLight: imageLight)) }
        }
    }

    private static let environment: EnvironmentResource? = {
        guard let image = StageGeometry.studioEnvironment() else { return nil }
        return try? EnvironmentResource(equirectangular: image, options: .init(skyboxMode: .discard))
    }()
    private static let floorPrototype = makeGround()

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
        dropSkin()
        self.plan = plan
        contactShadows.build(plan.shapes, group: floorOrder)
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
        dropSkin()
        plan = nil
        contactShadows.build([], group: floorOrder)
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
    func apply(_ pose: StagePose, sampled: Bool = true) {
        if needsBodyPose || (sampled && appliedPose != pose) {
            let n = min(pose.bodyCount, bodyEntities.count)
            for b in 0..<n {
                guard let e = bodyEntities[b] else { continue }
                if !e.isEnabled { e.isEnabled = true }
                e.transform = Transform(scale: .one, rotation: pose.orientations[b], translation: pose.positions[b])
            }
            contactShadows.root.isEnabled = true
            contactShadows.apply(pose)
            // Keep independent, reusable storage so the interpolator can fill its output without copy-on-write.
            appliedPose.resize(pose.bodyCount)
            for i in 0..<pose.bodyCount {
                appliedPose.positions[i] = pose.positions[i]
                appliedPose.orientations[i] = pose.orientations[i]
            }
            needsBodyPose = false
            needsSkinPose = true
        }
        if skin == nil, !skinRequested, let plan, pose.bodyCount >= plan.bodyCount { requestSkin(plan: plan, pose: pose) }
        poseSkin(pose)
    }

    // MARK: Skin

    private func dropSkin() {
        needsBodyPose = true
        figureGeneration += 1
        skinRequested = false
        skin = nil
        skinMesh = nil
        metalSkinner = nil
        needsSkinPose = true
        skinEntity?.removeFromParent()
        skinEntity = nil
    }

    private func requestSkin(plan: StageScenePlan, pose: StagePose) {
        skinRequested = true
        if buildsSkinSynchronously {
            if let built = StageSkin.build(plan: plan, pose: pose, style: bodyStyle) { install(built) }
            return
        }
        let generation = figureGeneration
        let style = bodyStyle
        Task.detached(priority: .userInitiated) { [weak self] in
            let built = StageSkin.build(plan: plan, pose: pose, style: style)
            await MainActor.run {
                guard let self, let built, self.figureGeneration == generation else { return }
                self.install(built)
            }
        }
    }

    private func install(_ built: StageSkin) {
        var descriptor = LowLevelMesh.Descriptor()
        descriptor.vertexCapacity = built.vertexCount
        descriptor.indexCapacity = built.indices.count
        descriptor.indexType = .uint32
        descriptor.vertexAttributes = [
            .init(semantic: .position, format: .float3, offset: 0),
            .init(semantic: .normal, format: .float3, offset: 12),
        ]
        descriptor.vertexLayouts = [.init(bufferIndex: 0, bufferStride: StageSkin.vertexStride)]
        guard let mesh = try? LowLevelMesh(descriptor: descriptor) else { return }
        mesh.withUnsafeMutableIndices { raw in
            built.indices.withUnsafeBytes { raw.copyMemory(from: $0) }
        }
        // The vertices are written relative to the root body, which the entity follows, so one box about the root
        // holds the figure in every pose.
        let reach = SIMD3<Float>(repeating: built.reach * 1.05)
        mesh.parts.replaceAll([LowLevelMesh.Part(indexCount: built.indices.count, topology: .triangle,
                                                 bounds: BoundingBox(min: -reach, max: reach))])
        guard let resource = try? MeshResource(from: mesh) else { return }
        var material = PhysicallyBasedMaterial()
        material.baseColor = .init(tint: StagePalette.nsColor(StagePalette.skin))
        material.roughness = 0.56
        material.specular = .init(floatLiteral: 0.33)
        material.metallic = 0.0
        let entity = ModelEntity(mesh: resource, materials: [material])
        entity.name = "skin"
        entity.components.set(GroundingShadowComponent(castsShadow: true))
        if let imageLight { entity.components.set(ImageBasedLightReceiverComponent(imageBasedLight: imageLight)) }
        entity.isEnabled = false
        figure.addChild(entity)
        skin = built
        skinMesh = mesh
        metalSkinner = StageMetalSkinner(built)
        skinEntity = entity
        updateFigureVisibility()
    }

    private func poseSkin(_ pose: StagePose) {
        guard let skin, let skinMesh, let skinEntity, skin.root < pose.bodyCount, !showsCollisionShapes else { return }
        let origin = pose.positions[skin.root]
        if needsSkinPose {
            if metalSkinner?.deform(pose, origin: origin, into: skinMesh) == nil {
                skinMesh.withUnsafeMutableBytes(bufferIndex: 0) {
                    skin.write(pose: pose, origin: origin, into: $0, scratch: &skinScratch)
                }
            }
            skinEntity.position = origin
            needsSkinPose = false
        }
        if !skinEntity.isEnabled { skinEntity.isEnabled = true }
    }

    /// With the skin shown, the collision shapes are hidden, except those of the selected body, which glow through
    /// it slightly enlarged.
    private func updateFigureVisibility() {
        guard let plan else { return }
        let skinned = skin != nil && !showsCollisionShapes
        if !skinned { skinEntity?.isEnabled = false }
        for (i, s) in plan.shapes.enumerated() {
            let selected = s.bodyIndex == highlighted
            shapeEntities[i].isEnabled = !skinned || selected
            shapeEntities[i].scale = SIMD3(repeating: skinned && selected ? 1.12 : 1)
            shapeEntities[i].model?.materials = [skinned && selected ? selectionShell : material(side: s.side, part: s.part, selected: selected)]
        }
    }

    private lazy var selectionShell: PhysicallyBasedMaterial = {
        var m = PhysicallyBasedMaterial()
        m.baseColor = .init(tint: StagePalette.nsColor(StagePalette.selection))
        m.emissiveColor = .init(color: StagePalette.nsColor(StagePalette.selection))
        m.emissiveIntensity = 0.6
        m.roughness = 1.0
        m.blending = .transparent(opacity: 0.35)
        return m
    }()

    /// Hides every body until the next pose.
    func hideBodies() {
        needsBodyPose = true
        contactShadows.root.isEnabled = false
        for case let e? in bodyEntities where e.isEnabled { e.isEnabled = false }
        skinEntity?.isEnabled = false
    }

    /// Glows the selected body's shapes.
    func highlight(body: Int?) {
        guard body != highlighted, plan != nil else { return }
        highlighted = body
        updateFigureVisibility()
    }

    /// Moves the camera and the ground for a camera pose. A no-op when the camera did not change.
    func apply(_ c: StageCamera) {
        guard c != lastCamera else { return }
        lastCamera = c
        camera.transform = Transform(matrix: c.transform)
        if camera.components[PerspectiveCameraComponent.self]?.fieldOfViewInDegrees != c.fieldOfView {
            camera.components.set(PerspectiveCameraComponent(near: StageCamera.near, far: StageCamera.far, fieldOfViewInDegrees: c.fieldOfView))
        }
        guard let x = Int(exactly: c.target.x.rounded()), let z = Int(exactly: c.target.z.rounded()) else { return }
        let cell = SIMD2(x, z)
        if cell != lastGroundCell {
            lastGroundCell = cell
            ground?.position = SIMD3(Float(x), 0, Float(z))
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
