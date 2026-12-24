import Foundation
import simd

/// How the camera chooses what it looks at.
enum StageCameraMode: String, CaseIterable, Identifiable, Sendable {
    /// The orbit point stays where the user put it.
    case free
    /// The orbit point glides after the character's root in the horizontal plane; the user's orbit angles,
    /// distance and pan offset are kept.
    case follow

    var id: Self { self }
    var title: String { self == .free ? "Free" : "Follow" }
    var symbol: String { self == .free ? "move.3d" : "figure.walk.motion" }
}

/// Fixed viewing directions. The character walks along MuJoCo +x (stage +x) and its left is MuJoCo +y (stage -z).
enum StageCameraPreset: String, CaseIterable, Identifiable, Sendable {
    case threeQuarter, front, side, top

    var id: Self { self }
    var title: String {
        switch self {
        case .threeQuarter: "Three-Quarter"
        case .front: "Front"
        case .side: "Side"
        case .top: "Top"
        }
    }
    var symbol: String {
        switch self {
        case .threeQuarter: "rotate.3d"
        case .front: "person.fill"
        case .side: "person.fill.turn.right"
        case .top: "arrow.down.to.line"
        }
    }
    /// Yaw and pitch of the eye around the orbit point.
    var angles: (yaw: Float, pitch: Float) {
        switch self {
        case .threeQuarter: (0.75 * .pi, 0.14)
        case .front: (0.5 * .pi, 0.08)
        case .side: (.pi, 0.08)
        case .top: (0.5 * .pi, StageCamera.pitchRange.upperBound)
        }
    }
}

/// An orbit camera in stage coordinates (y up), with limits, inertia, smooth preset changes and follow.
/// Pure value math: the scene reads `transform`, the gestures call the mutating methods.
struct StageCamera: Equatable, Sendable {
    /// The point orbited when the pan offset is zero. In follow mode it tracks the character's root horizontally.
    var anchor: SIMD3<Float> = [0, 0.9, 0]
    /// The user's pan, added to the anchor.
    var panOffset: SIMD3<Float> = .zero
    var yaw: Float = StageCameraPreset.threeQuarter.angles.yaw
    var pitch: Float = StageCameraPreset.threeQuarter.angles.pitch
    /// Far enough that a 1.8 m figure fills a little over half the view's height, with room for the floating controls.
    var distance: Float = 5.2
    /// Vertical field of view in degrees.
    var fieldOfView: Float = 38
    /// Orbit velocity left over from a drag, in radians per second (yaw, pitch).
    var orbitVelocity: SIMD2<Float> = .zero
    /// Angles a preset is easing toward, or nil.
    var presetTarget: SIMD2<Float>?

    static let pitchRange: ClosedRange<Float> = -0.15...(Float.pi / 2 - 0.02)
    static let distanceRange: ClosedRange<Float> = 0.6...40
    static let panLimit: Float = 30
    static let near: Float = 0.02
    static let far: Float = 250
    /// Radians per point of drag.
    static let orbitSensitivity: Float = 0.008
    /// Time constant of the follow glide and of inertia decay, in seconds.
    static let followTimeConstant: Float = 0.3
    static let inertiaTimeConstant: Float = 0.25
    static let presetTimeConstant: Float = 0.12

    static let `default` = StageCamera()

    var target: SIMD3<Float> { anchor + panOffset }

    /// Unit vector from the target to the eye.
    var offsetDirection: SIMD3<Float> {
        let p = min(max(pitch, Self.pitchRange.lowerBound), Self.pitchRange.upperBound)
        return SIMD3(cos(p) * sin(yaw), sin(p), cos(p) * cos(yaw))
    }

    var eye: SIMD3<Float> { target + distance * offsetDirection }

    /// Right, up and forward (toward the target) unit vectors.
    var basis: (right: SIMD3<Float>, up: SIMD3<Float>, forward: SIMD3<Float>) {
        let f = -offsetDirection
        let r = simd_normalize(simd_cross(f, SIMD3(0, 1, 0)))
        return (r, simd_cross(r, f), f)
    }

    /// Camera-to-world transform, looking down its -z axis (RealityKit's convention).
    var transform: simd_float4x4 {
        let (r, u, f) = basis, e = eye
        return simd_float4x4(SIMD4(r, 0), SIMD4(u, 0), SIMD4(-f, 0), SIMD4(e, 1))
    }

    var tanHalfFieldOfView: Float { tan(fieldOfView * .pi / 360) }

    /// The pose without transient motion: what a capture or a comparison should look at.
    var resting: StageCamera {
        var c = self
        c.orbitVelocity = .zero
        if let t = c.presetTarget { c.yaw = t.x; c.pitch = t.y; c.presetTarget = nil }
        return c
    }

    // MARK: Gestures

    /// Turns the camera by a drag of `delta` points.
    mutating func orbit(by delta: SIMD2<Float>) {
        presetTarget = nil
        yaw = remainder(yaw - delta.x * Self.orbitSensitivity, 2 * .pi)
        pitch = min(max(pitch + delta.y * Self.orbitSensitivity, Self.pitchRange.lowerBound), Self.pitchRange.upperBound)
    }

    /// Slides the view so the scene follows a drag of `delta` points in a view `viewHeight` points tall.
    mutating func pan(by delta: SIMD2<Float>, viewHeight: Float) {
        let (r, u, _) = basis
        let metresPerPoint = 2 * distance * tanHalfFieldOfView / max(viewHeight, 1)
        panOffset += (-r * delta.x + u * delta.y) * metresPerPoint
        let length = simd_length(panOffset)
        if length > Self.panLimit { panOffset *= Self.panLimit / length }
        // Keep the orbit point above the ground so the view never flips under the floor.
        if target.y < 0.05 { panOffset.y = 0.05 - anchor.y }
    }

    /// Moves toward (factor < 1) or away from (factor > 1) the target, within `distanceRange`.
    mutating func zoom(by factor: Float) {
        guard factor.isFinite, factor > 0 else { return }
        distance = min(max(distance * factor, Self.distanceRange.lowerBound), Self.distanceRange.upperBound)
    }

    /// Starts inertia from the speed of the drag that just ended (points per second). Reduce Motion skips it.
    mutating func release(dragVelocity: SIMD2<Float>, reduceMotion: Bool) {
        guard !reduceMotion else { orbitVelocity = .zero; return }
        var v = SIMD2(-dragVelocity.x, dragVelocity.y) * Self.orbitSensitivity
        let speed = simd_length(v)
        if speed > 6 { v *= 6 / speed }
        orbitVelocity = speed < 0.15 ? .zero : v
    }

    /// Eases to a preset's angles; with Reduce Motion it jumps there.
    mutating func apply(_ preset: StageCameraPreset, reduceMotion: Bool) {
        orbitVelocity = .zero
        let a = preset.angles
        // Take the short way round in yaw.
        let targetYaw = yaw + remainder(a.yaw - yaw, 2 * .pi)
        if reduceMotion {
            yaw = remainder(targetYaw, 2 * .pi); pitch = a.pitch; presetTarget = nil
        } else {
            presetTarget = SIMD2(targetYaw, a.pitch)
        }
    }

    /// Back to the default view around `anchor`.
    mutating func reset(anchor: SIMD3<Float>) {
        self = StageCamera()
        self.anchor = anchor
    }

    // MARK: Per frame

    /// Advances inertia, preset easing and, when `followTarget` is given, the follow glide by `dt` seconds.
    /// `snap` jumps straight to the follow target (after a teleport). Returns whether anything moved.
    @discardableResult
    mutating func step(dt: Float, followTarget: SIMD3<Float>?, snap: Bool = false, ground: Float? = nil) -> Bool {
        guard dt > 0 else { return false }
        let before = self
        if orbitVelocity != .zero {
            yaw = remainder(yaw + orbitVelocity.x * dt, 2 * .pi)
            pitch = min(max(pitch + orbitVelocity.y * dt, Self.pitchRange.lowerBound), Self.pitchRange.upperBound)
            orbitVelocity *= exp(-dt / Self.inertiaTimeConstant)
            if simd_length(orbitVelocity) < 0.01 { orbitVelocity = .zero }
        }
        if let t = presetTarget {
            let k = 1 - exp(-dt / Self.presetTimeConstant)
            yaw += (t.x - yaw) * k
            pitch += (t.y - pitch) * k
            if abs(t.x - yaw) < 1e-3, abs(t.y - pitch) < 1e-3 {
                yaw = remainder(t.x, 2 * .pi); pitch = t.y; presetTarget = nil
            }
        }
        if let f = followTarget, f.x.isFinite, f.z.isFinite {
            let k: Float = snap ? 1 : 1 - exp(-dt / Self.followTimeConstant)
            anchor.x += (f.x - anchor.x) * k
            anchor.z += (f.z - anchor.z) * k
            // Move only with the supporting terrain. A crouch, jump or fall
            // remains visible relative to that surface. Preserve the user's pan.
            if let ground, ground.isFinite {
                let vertical: Float = snap ? 1 : 1 - exp(-dt / 0.23)
                anchor.y += (Self.default.anchor.y + ground - anchor.y) * vertical
            }
        }
        return self != before
    }
}
