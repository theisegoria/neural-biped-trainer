import NeuralBipedKit
import simd

/// Which side of the character a body is on, from its name.
enum StageBodySide: Equatable, Sendable { case left, right, center }

/// What a body is, from its name: it picks a shade within the figure's palette.
enum StageBodyPart: Equatable, Sendable { case torso, head, limb, hand, foot }

/// Reads side and part from body names such as `l_thigh`, `left_foot`, `RightHand`, `foot_r` or `spine_mid`.
enum StageBodyNames {
    /// Lower-case words of a name, split at separators and at lower-to-upper case changes.
    static func words(_ name: String) -> [Substring] {
        var spaced = ""
        spaced.reserveCapacity(name.count + 4)
        var previousLower = false
        for c in name {
            if c.isUppercase, previousLower { spaced.append(" ") }
            previousLower = c.isLowercase || c.isNumber
            spaced.append(c.isLetter || c.isNumber ? Character(c.lowercased()) : " ")
        }
        return spaced.split(separator: " ")
    }

    static func side(_ name: String) -> StageBodySide {
        let w = words(name)
        let left = w.contains { $0 == "l" || $0 == "left" || $0 == "lt" }
        let right = w.contains { $0 == "r" || $0 == "right" || $0 == "rt" }
        if left == right { return .center }
        return left ? .left : .right
    }

    static func part(_ name: String) -> StageBodyPart {
        let w = Set(words(name).map(String.init))
        if !w.isDisjoint(with: ["foot", "feet", "toe", "toes", "heel", "sole"]) { return .foot }
        if !w.isDisjoint(with: ["hand", "palm", "finger", "fingers", "thumb", "index", "middle", "ring", "little",
                                "pinky", "knuckle"]) { return .hand }
        if !w.isDisjoint(with: ["head", "neck", "jaw", "skull"]) { return .head }
        if !w.isDisjoint(with: ["pelvis", "hips", "hip", "spine", "torso", "chest", "abdomen", "waist", "trunk",
                                "root", "base", "clavicle", "scapula", "back"]) { return .torso }
        return .limb
    }

    /// The body the follow camera and the velocity overlays track: the pelvis or an equivalent by name, else the
    /// first body that has shapes; nil when no body has shapes.
    static func rootBody(names: [String], bodiesWithShapes: Set<Int>) -> Int? {
        for preferred in ["pelvis", "hips", "hip", "root", "torso", "base", "trunk", "waist"] {
            if let i = names.indices.first(where: { bodiesWithShapes.contains($0) && words(names[$0]).contains(Substring(preferred)) }) {
                return i
            }
        }
        return bodiesWithShapes.min()
    }
}

/// The geometry of one drawn shape in its own frame (stage axes: a capsule runs along local y).
enum StageMesh: Hashable, Sendable {
    /// `cylinderHeight` excludes the two hemispherical caps.
    case capsule(radius: Float, cylinderHeight: Float)
    /// Full edge lengths along local x, y, z.
    case box(size: SIMD3<Float>)
    case sphere(radius: Float)

    /// Smallest dimension a shape is drawn with, so a degenerate size still shows something.
    static let minimumSize: Float = 0.002

    /// The same mesh with dimensions rounded to 0.1 mm, so shapes that differ by float noise share one resource.
    var cacheKey: StageMesh {
        func q(_ v: Float) -> Float { (v * 10_000).rounded() / 10_000 }
        switch self {
        case .capsule(let r, let h): return .capsule(radius: q(r), cylinderHeight: q(h))
        case .box(let s): return .box(size: SIMD3(q(s.x), q(s.y), q(s.z)))
        case .sphere(let r): return .sphere(radius: q(r))
        }
    }

    /// Radius of a sphere about the shape's origin that contains it.
    var boundingRadius: Float {
        switch self {
        case .capsule(let r, let h): return h / 2 + r
        case .box(let s): return simd_length(s) / 2
        case .sphere(let r): return r
        }
    }
}

/// One shape of the header, ready to build: its body, mesh, pose in the body's frame and look.
struct StageShapePlan: Equatable, Sendable {
    var bodyIndex: Int
    var mesh: StageMesh
    var localPosition: SIMD3<Float>
    var localOrientation: simd_quatf
    var side: StageBodySide
    var part: StageBodyPart
}

/// Everything the scene builds from a `FrameHeader`, computed without RealityKit so it can be tested.
struct StageScenePlan: Equatable, Sendable {
    var shapes: [StageShapePlan]
    var bodyCount: Int
    var rootBody: Int?
    var bodyNames: [String]

    init(header: FrameHeader) {
        bodyNames = header.bodyNames
        bodyCount = header.bodyNames.count
        var shapes: [StageShapePlan] = []
        shapes.reserveCapacity(header.shapes.count)
        var withShapes = Set<Int>()
        for s in header.shapes where header.bodyNames.indices.contains(s.bodyIndex) {
            let name = header.bodyNames[s.bodyIndex]
            let position = s.position.x.isFinite && s.position.y.isFinite && s.position.z.isFinite ? s.position : .zero
            shapes.append(StageShapePlan(bodyIndex: s.bodyIndex, mesh: Self.mesh(for: s),
                                         localPosition: StageAxes.stage(position),
                                         localOrientation: StageAxes.stage(wxyz: s.orientation),
                                         side: StageBodyNames.side(name), part: StageBodyNames.part(name)))
            withShapes.insert(s.bodyIndex)
        }
        self.shapes = shapes
        rootBody = StageBodyNames.rootBody(names: header.bodyNames, bodiesWithShapes: withShapes)
    }

    /// A header shape's mesh in stage axes. MuJoCo's capsule runs along its local z, which the axis mapping turns
    /// into local y, RealityKit's capsule axis; a box's half extents (x, y, z) become full sizes (x, z, y).
    static func mesh(for s: FrameHeader.Shape) -> StageMesh {
        func clean(_ v: Float) -> Float { v.isFinite ? max(v, StageMesh.minimumSize) : StageMesh.minimumSize }
        switch s.kind {
        case .capsule:
            let r = clean(s.size.x)
            let half = s.size.y.isFinite ? max(s.size.y, 0) : 0
            return .capsule(radius: r, cylinderHeight: 2 * half)
        case .box:
            return .box(size: SIMD3(2 * clean(s.size.x), 2 * clean(s.size.z), 2 * clean(s.size.y)))
        case .sphere:
            return .sphere(radius: clean(s.size.x))
        }
    }
}
