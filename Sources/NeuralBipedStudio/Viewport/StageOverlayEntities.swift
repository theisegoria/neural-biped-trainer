import RealityKit
import simd

/// The overlay entities, built once and reused: a pool of contact markers with force arrows, the centre of mass,
/// the two velocity arrows, the push arrow and a pool of trail dots. Updating them only writes transforms and
/// enabled flags.
@MainActor
final class StageOverlayEntities {
    static let contactCapacity = 32
    static let trailCapacity = 120

    let root = Entity()
    private var contactDots: [ModelEntity] = []
    private var contactArrows: [StageArrowEntity] = []
    private let comBall: ModelEntity
    private let comRing: ModelEntity
    private let comLine: ModelEntity
    private let commandArrow: StageArrowEntity
    private let actualArrow: StageArrowEntity
    private let pushArrow: StageArrowEntity
    private var trailDots: [ModelEntity] = []
    private var trailRevision = -1

    /// Metres of arrow per newton of contact force, and the longest a force arrow gets.
    static let forceScale: Float = 0.0006
    static let maximumForceArrow: Float = 0.7
    /// Metres of arrow per m/s, and the longest a velocity arrow gets.
    static let velocityScale: Float = 0.6
    static let maximumVelocityArrow: Float = 1.8

    init() {
        func unlit(_ c: SIMD3<Float>) -> UnlitMaterial {
            UnlitMaterial(color: StagePalette.nsColor(c), applyPostProcessToneMap: false)
        }
        let contact = unlit(StagePalette.contact)
        let dot = MeshResource.generateSphere(radius: 0.022)
        for _ in 0..<Self.contactCapacity {
            let d = ModelEntity(mesh: dot, materials: [contact])
            d.isEnabled = false
            root.addChild(d)
            contactDots.append(d)
            let a = StageArrowEntity(material: contact, shaftRadius: 0.009, headRadius: 0.024)
            root.addChild(a.root)
            contactArrows.append(a)
        }
        let com = unlit(StagePalette.centerOfMass)
        comBall = ModelEntity(mesh: .generateSphere(radius: 0.045), materials: [com])
        var ringMaterial = com
        ringMaterial.blending = .transparent(opacity: .init(floatLiteral: 0.55))
        comRing = ModelEntity(mesh: .generateCylinder(height: 0.003, radius: 0.07), materials: [ringMaterial])
        comLine = ModelEntity(mesh: .generateCylinder(height: 1, radius: 0.004), materials: [ringMaterial])
        for e in [comBall, comRing, comLine] { e.isEnabled = false; root.addChild(e) }
        commandArrow = StageArrowEntity(material: unlit(StagePalette.commanded), shaftRadius: 0.014, headRadius: 0.04)
        actualArrow = StageArrowEntity(material: unlit(StagePalette.actual), shaftRadius: 0.011, headRadius: 0.034)
        pushArrow = StageArrowEntity(material: unlit(StagePalette.push), shaftRadius: 0.012, headRadius: 0.036)
        for a in [commandArrow, actualArrow, pushArrow] { root.addChild(a.root) }

        var trailMaterial = unlit(StagePalette.trail)
        trailMaterial.blending = .transparent(opacity: .init(floatLiteral: 1))
        let trailMesh = MeshResource.generateCylinder(height: 0.002, radius: 0.014)
        // Dot k always shows the k-th newest point, so its fade is fixed here once; updates only move dots.
        // (Writing an OpacityComponent allocates; writing a position does not.)
        for k in 0..<Self.trailCapacity {
            let d = ModelEntity(mesh: trailMesh, materials: [trailMaterial])
            d.isEnabled = false
            let age = Float(k) / Float(Self.trailCapacity)
            d.components.set(OpacityComponent(opacity: 0.75 * (1 - age) * (1 - age)))
            root.addChild(d)
            trailDots.append(d)
        }
    }

    /// Contact dots and upward force arrows. `contacts` is the frame's flat (x, y, z, force) array in MuJoCo
    /// coordinates; `shift` moves them with the interpolated body (stage coordinates).
    func updateContacts(_ contacts: [Float], shift: SIMD3<Float>, visible: Bool) {
        let n = visible ? min(contacts.count / 4, Self.contactCapacity) : 0
        for i in 0..<Self.contactCapacity {
            guard i < n else {
                if contactDots[i].isEnabled { contactDots[i].isEnabled = false }
                contactArrows[i].apply(.hidden)
                continue
            }
            let p = StageAxes.stage(SIMD3(contacts[4 * i], contacts[4 * i + 1], contacts[4 * i + 2])) + shift
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else {
                contactDots[i].isEnabled = false
                contactArrows[i].apply(.hidden)
                continue
            }
            contactDots[i].isEnabled = true
            contactDots[i].position = p
            let length = StageArrows.length(magnitude: contacts[4 * i + 3], scale: Self.forceScale, threshold: 1,
                                            maximum: Self.maximumForceArrow)
            contactArrows[i].apply(StageArrows.layout(origin: p, direction: SIMD3(0, 1, 0), length: length))
        }
    }

    /// The centre of mass (stage coordinates) with its ground projection, or nothing.
    func updateCenterOfMass(_ com: SIMD3<Float>?, terrain: StageTerrainMesh? = nil) {
        // Three separate assignments rather than a loop over an array literal: this runs every display frame and
        // must not allocate.
        guard let c = com, c.x.isFinite, c.y.isFinite, c.z.isFinite else {
            if comBall.isEnabled { comBall.isEnabled = false; comRing.isEnabled = false; comLine.isEnabled = false }
            return
        }
        if !comBall.isEnabled { comBall.isEnabled = true; comRing.isEnabled = true; comLine.isEnabled = true }
        comBall.position = c
        let support = terrain?.surface(x: c.x, z: c.z)
        let level = support?.height ?? 0
        comRing.position = SIMD3(c.x, level + 0.003, c.z)
        comRing.orientation = simd_quatf(from: [0, 1, 0], to: support?.normal ?? [0, 1, 0])
        let h = max(c.y - level, 0.001)
        comLine.position = SIMD3(c.x, level + h / 2, c.z)
        comLine.scale = SIMD3(1, h, 1)
    }

    /// The commanded and actual velocity arrows from a point on the ground under the root.
    func updateVelocity(origin: SIMD3<Float>?, commanded: SIMD3<Float>?, actual: SIMD3<Float>?,
                        terrain: StageTerrainMesh? = nil) {
        guard let o = origin else {
            commandArrow.apply(.hidden); actualArrow.apply(.hidden)
            return
        }
        // The commanded arrow sits slightly lower and is thicker, so both read when they coincide.
        commandArrow.apply(Self.velocityLayout(commanded, origin: o, lift: 0.02, terrain: terrain))
        actualArrow.apply(Self.velocityLayout(actual, origin: o, lift: 0.05, terrain: terrain))
    }

    static func velocityLayout(_ v: SIMD3<Float>?, origin: SIMD3<Float>, lift: Float,
                               terrain: StageTerrainMesh? = nil) -> StageArrowLayout {
        guard let v else { return .hidden }
        let length = StageArrows.length(magnitude: simd_length(v), scale: velocityScale, threshold: 0.03,
                                        maximum: maximumVelocityArrow)
        // Keep the vector horizontal and above the highest tread it crosses.
        var level = origin.y
        if let terrain, length > 0 {
            let delta = simd_normalize(v) * (length / 16)
            for i in 1...16 {
                let p = origin + Float(i) * delta
                level = max(level, terrain.surface(x: p.x, z: p.z)?.height ?? 0)
            }
        }
        return StageArrows.layout(origin: [origin.x, level + lift, origin.z], direction: v, length: length)
    }

    /// The push being dragged, from the grabbed point toward the pointer.
    func updatePush(from start: SIMD3<Float>?, to end: SIMD3<Float>?) {
        guard let s = start, let e = end else { pushArrow.apply(.hidden); return }
        pushArrow.apply(StageArrows.layout(origin: s, direction: e - s, length: simd_distance(s, e)))
    }

    /// Trail dots, oldest faintest. Redraws only when the trail changed.
    func updateTrail(_ trail: StageTrail, visible: Bool) {
        let revision = visible ? trail.revision : -2
        guard revision != trailRevision else { return }
        trailRevision = revision
        let n = visible ? min(trail.count, Self.trailCapacity) : 0
        for k in 0..<Self.trailCapacity {
            let dot = trailDots[k]
            guard k < n else {
                if dot.isEnabled { dot.isEnabled = false }
                continue
            }
            let p = trail[trail.count - 1 - k]   // k-th newest
            if !dot.isEnabled { dot.isEnabled = true }
            dot.position = SIMD3(p.x, p.y + 0.003, p.z)
        }
    }

    /// Hides everything (no character, or a new one).
    func hideAll() {
        updateContacts([], shift: .zero, visible: false)
        updateCenterOfMass(nil)
        updateVelocity(origin: nil, commanded: nil, actual: nil)
        updatePush(from: nil, to: nil)
        trailRevision = -1
        for d in trailDots where d.isEnabled { d.isEnabled = false }
    }
}

/// An arrow made of a unit shaft cylinder and a head cone, laid out by `StageArrowLayout`.
@MainActor
final class StageArrowEntity {
    let root = Entity()
    private let shaft: ModelEntity
    private let head: ModelEntity

    init(material: UnlitMaterial, shaftRadius: Float, headRadius: Float) {
        shaft = ModelEntity(mesh: .generateCylinder(height: 1, radius: shaftRadius), materials: [material])
        head = ModelEntity(mesh: .generateCone(height: StageArrows.headLength, radius: headRadius), materials: [material])
        root.addChild(shaft)
        root.addChild(head)
        root.isEnabled = false
    }

    func apply(_ layout: StageArrowLayout) {
        guard layout.visible else {
            if root.isEnabled { root.isEnabled = false }
            return
        }
        root.isEnabled = true
        root.transform = Transform(scale: .one, rotation: layout.orientation, translation: layout.origin)
        shaft.isEnabled = layout.shaftLength > 1e-4
        shaft.transform = Transform(scale: SIMD3(1, max(layout.shaftLength, 1e-4), 1), rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                                    translation: SIMD3(0, layout.shaftCenter, 0))
        head.transform = Transform(scale: SIMD3(repeating: layout.headScale), rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                                   translation: SIMD3(0, layout.headCenter, 0))
    }
}
