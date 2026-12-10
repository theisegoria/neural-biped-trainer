import simd

/// The overlays the stage can draw. Each has a colour from `StagePalette` and a shape, so none is told by colour
/// alone, and a description for VoiceOver.
enum StageOverlay: String, CaseIterable, Identifiable, Sendable {
    case contacts, centerOfMass, velocity, trail

    var id: Self { self }
    var title: String {
        switch self {
        case .contacts: "Contacts"
        case .centerOfMass: "Centre of Mass"
        case .velocity: "Velocity"
        case .trail: "Trail"
        }
    }
    var symbol: String {
        switch self {
        case .contacts: "arrow.up.to.line"
        case .centerOfMass: "scope"
        case .velocity: "arrow.right"
        case .trail: "point.topleft.down.to.point.bottomright.curvepath"
        }
    }
    /// What the overlay draws, in words.
    var accessibilityDescription: String {
        switch self {
        case .contacts: "Orange dots at ground contacts, with upward arrows whose length shows the contact force."
        case .centerOfMass: "A purple ball at the centre of mass, with a ring and line marking its ground projection."
        case .velocity: "At the character's feet, a blue arrow for the commanded velocity and a yellow arrow for the actual velocity."
        case .trail: "White dots on the ground along the character's recent path, fading with age."
        }
    }
}

/// How an arrow of unit-length parts is laid out: a shaft cylinder (height 1 along +y) scaled to `shaftLength`
/// and a head cone of fixed size placed at the tip.
struct StageArrowLayout: Equatable, Sendable {
    var visible: Bool
    var origin: SIMD3<Float>
    /// Rotation taking +y to the arrow's direction.
    var orientation: simd_quatf
    var length: Float
    var shaftLength: Float
    /// Centre of the shaft along the arrow, from the origin.
    var shaftCenter: Float
    /// Centre of the head along the arrow, from the origin.
    var headCenter: Float
    /// Uniform scale of the head (1 at full size; smaller for very short arrows).
    var headScale: Float

    static let hidden = StageArrowLayout(visible: false, origin: .zero, orientation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                                         length: 0, shaftLength: 0, shaftCenter: 0, headCenter: 0, headScale: 0)
}

enum StageArrows {
    /// Height of the head cone at full size, in metres.
    static let headLength: Float = 0.06

    /// The length an arrow shows for `magnitude`: `magnitude × scale`, clamped to `maximum`, and zero below
    /// `threshold` (so noise draws nothing). Non-finite input draws nothing.
    static func length(magnitude: Float, scale: Float, threshold: Float, maximum: Float) -> Float {
        guard magnitude.isFinite, scale.isFinite, magnitude >= threshold, magnitude > 0 else { return 0 }
        return min(magnitude * scale, maximum)
    }

    /// The rotation that takes +y to `direction` (unit or not), along the shortest arc.
    static func orientation(toward direction: SIMD3<Float>) -> simd_quatf {
        let up = SIMD3<Float>(0, 1, 0)
        let len = simd_length(direction)
        guard len > 1e-9, len.isFinite else { return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) }
        let d = direction / len
        let c = simd_dot(up, d)
        if c < -0.99999 { return simd_quatf(angle: .pi, axis: SIMD3(1, 0, 0)) }
        return simd_quatf(from: up, to: d)
    }

    /// Lays out an arrow from `origin` along `direction` with the given length (0 hides it).
    static func layout(origin: SIMD3<Float>, direction: SIMD3<Float>, length: Float) -> StageArrowLayout {
        guard length > 1e-4, origin.x.isFinite, origin.y.isFinite, origin.z.isFinite,
              simd_length_squared(direction) > 1e-12 else { return .hidden }
        let headScale = min(1, length / (2 * headLength))
        let head = headLength * headScale
        let shaft = max(length - head, 0)
        return StageArrowLayout(visible: true, origin: origin, orientation: orientation(toward: direction), length: length,
                                shaftLength: shaft, shaftCenter: shaft / 2, headCenter: shaft + head / 2, headScale: headScale)
    }
}

/// A fixed-capacity ring of recent root positions, sampled by distance travelled so a standing character does not
/// pile points up. Appending never allocates.
struct StageTrail: Sendable {
    let capacity: Int
    /// Minimum spacing between stored points, in metres.
    var spacing: Float
    private var points: [SIMD3<Float>]
    private var head = 0
    private(set) var count = 0
    /// Increases whenever the stored points change, so the scene redraws only then.
    private(set) var revision = 0

    init(capacity: Int = 120, spacing: Float = 0.04) {
        self.capacity = max(capacity, 1)
        self.spacing = spacing
        points = Array(repeating: .zero, count: max(capacity, 1))
    }

    /// The newest point, or nil when empty.
    var newest: SIMD3<Float>? { count > 0 ? self[count - 1] : nil }

    /// Point `i`, oldest first.
    subscript(i: Int) -> SIMD3<Float> { points[(head + i) % capacity] }

    /// Adds `p` if it is at least `spacing` from the newest point. Returns whether it was added.
    @discardableResult
    mutating func append(_ p: SIMD3<Float>) -> Bool {
        guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return false }
        if let last = newest, simd_distance(last, p) < spacing { return false }
        if count == capacity {
            points[head] = p
            head = (head + 1) % capacity
        } else {
            points[(head + count) % capacity] = p
            count += 1
        }
        revision &+= 1
        return true
    }

    mutating func removeAll() {
        head = 0
        count = 0
        revision &+= 1
    }
}

/// Planar velocities at the character's root.
enum StageVelocity {
    /// The commanded velocity in stage coordinates. `command` is (forward, lateral left, yaw rate) in the root's
    /// heading frame; `forward` is the root's forward direction in stage coordinates (MuJoCo +x of the root body).
    /// Returns nil when the command has fewer than two values or the heading is vertical.
    static func commanded(command: [Float], forward: SIMD3<Float>) -> SIMD3<Float>? {
        guard command.count >= 2, command[0].isFinite, command[1].isFinite else { return nil }
        let flat = SIMD3(forward.x, 0, forward.z)
        let len = simd_length(flat)
        guard len > 1e-4 else { return nil }
        let f = flat / len
        // Left of forward around stage up (y): MuJoCo's +y in the heading frame.
        let left = simd_cross(SIMD3<Float>(0, 1, 0), f)
        return f * command[0] + left * command[1]
    }

    /// The horizontal velocity between two root positions `dt` seconds apart, or nil for a non-positive `dt`.
    static func planar(from a: SIMD3<Float>, to b: SIMD3<Float>, dt: Double) -> SIMD3<Float>? {
        guard dt > 1e-6, dt.isFinite else { return nil }
        let v = (b - a) / Float(dt)
        return SIMD3(v.x, 0, v.z)
    }
}

/// Root velocity in the same heading frame and units as the policy's three commands.
struct StageMotionReading: Equatable {
    let target: SIMD3<Float>
    let observed: SIMD3<Float>

    init?(command: [Float], velocity: SIMD3<Float>, heading: Float, previousHeading: Float, dt: Double) {
        guard command.count >= 3, command.prefix(3).allSatisfy(\.isFinite), dt.isFinite, dt > 1e-6,
              velocity.x.isFinite, velocity.z.isFinite, heading.isFinite, previousHeading.isFinite else { return nil }
        target = SIMD3(command[0], command[1], command[2])
        let cosine = cos(heading), sine = sin(heading)
        let delta = heading - previousHeading
        let yawRate = atan2(sin(delta), cos(delta)) / Float(dt)
        observed = SIMD3(velocity.x * cosine - velocity.z * sine, -velocity.x * sine - velocity.z * cosine, yawRate)
    }
}
