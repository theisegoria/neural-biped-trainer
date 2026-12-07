import Foundation
import Testing
import simd
@testable import NeuralBipedStudio

@Suite struct StageCameraTests {
    @Test func orbitClampsPitchAndWrapsYaw() {
        var c = StageCamera()
        c.orbit(by: [0, 10_000])
        #expect(c.pitch == StageCamera.pitchRange.upperBound)
        c.orbit(by: [0, -10_000])
        #expect(c.pitch == StageCamera.pitchRange.lowerBound)
        c.orbit(by: [100_000, 0])
        #expect(abs(c.yaw) <= .pi)
    }

    @Test func zoomStaysWithinLimitsAndIgnoresBadFactors() {
        var c = StageCamera()
        c.zoom(by: 1e-6)
        #expect(c.distance == StageCamera.distanceRange.lowerBound)
        c.zoom(by: 1e6)
        #expect(c.distance == StageCamera.distanceRange.upperBound)
        c.zoom(by: .nan); c.zoom(by: 0); c.zoom(by: -2)
        #expect(c.distance == StageCamera.distanceRange.upperBound)
    }

    @Test func panMovesTheTargetWithinItsLimit() {
        var c = StageCamera()
        let start = c.target
        c.pan(by: [100, 0], viewHeight: 500)
        // Dragging right moves the scene right, so the target moves left along the camera's right vector.
        #expect(simd_dot(c.target - start, c.basis.right) < 0)
        for _ in 0..<1000 { c.pan(by: [10_000, 0], viewHeight: 100) }
        #expect(simd_length(c.panOffset) <= StageCamera.panLimit + 1e-3)
        c = StageCamera()
        for _ in 0..<100 { c.pan(by: [0, -10_000], viewHeight: 100) }
        #expect(c.target.y >= 0.05 - 1e-4)
    }

    @Test func followConvergesSmoothlyAndSnaps() {
        var c = StageCamera()
        let root = SIMD3<Float>(5, 0.9, -3)
        var previous = simd_distance(SIMD2(c.anchor.x, c.anchor.z), SIMD2(root.x, root.z))
        for _ in 0..<60 {
            c.step(dt: 1.0 / 60, followTarget: root)
            let d = simd_distance(SIMD2(c.anchor.x, c.anchor.z), SIMD2(root.x, root.z))
            #expect(d < previous)   // monotone, no overshoot
            previous = d
        }
        for _ in 0..<240 { c.step(dt: 1.0 / 60, followTarget: root) }
        #expect(previous > 0.1)
        #expect(simd_distance(SIMD2(c.anchor.x, c.anchor.z), SIMD2(root.x, root.z)) < 1e-3)
        #expect(c.anchor.y == StageCamera().anchor.y)   // horizontal only
        var d = StageCamera()
        d.step(dt: 1.0 / 60, followTarget: root, snap: true)
        #expect(d.anchor.x == root.x && d.anchor.z == root.z)
    }

    @Test func followKeepsTheUsersOrbitOffset() {
        var c = StageCamera()
        c.orbit(by: [40, 20]); c.zoom(by: 0.7); c.pan(by: [0, 30], viewHeight: 400)
        let (yaw, pitch, distance, pan) = (c.yaw, c.pitch, c.distance, c.panOffset)
        for _ in 0..<120 { c.step(dt: 1.0 / 60, followTarget: [3, 0, 1]) }
        #expect(c.yaw == yaw && c.pitch == pitch && c.distance == distance && c.panOffset == pan)
    }

    @Test func presetsEaseOrJumpWithReduceMotion() {
        var c = StageCamera()
        c.apply(.side, reduceMotion: true)
        #expect(StageTest.close(c.offsetDirection, simd_normalize(SIMD3(0, sin(0.08), -cos(0.08))), 1e-4))
        var e = StageCamera()
        e.apply(.front, reduceMotion: false)
        #expect(e.presetTarget != nil)
        for _ in 0..<120 { e.step(dt: 1.0 / 60, followTarget: nil) }
        #expect(e.presetTarget == nil)
        // Front looks back along the walking direction (+x), at the character's face.
        #expect(e.offsetDirection.x > 0.99)
        var top = StageCamera()
        top.apply(.top, reduceMotion: true)
        #expect(top.offsetDirection.y > 0.99)
    }

    @Test func inertiaDecaysAndRespectsReduceMotion() {
        var c = StageCamera()
        c.release(dragVelocity: [800, 0], reduceMotion: false)
        #expect(c.orbitVelocity != .zero)
        let yaw = c.yaw
        for _ in 0..<180 { c.step(dt: 1.0 / 60, followTarget: nil) }
        #expect(c.orbitVelocity == .zero)
        #expect(c.yaw != yaw)
        var r = StageCamera()
        r.release(dragVelocity: [800, 0], reduceMotion: true)
        #expect(r.orbitVelocity == .zero)
    }

    @Test func transformIsOrthonormalAndRayHitsTheTargetAtTheCentre() {
        var c = StageCamera()
        c.orbit(by: [123, -45])
        let m = c.transform
        let r = SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z)
        let u = SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z)
        let b = SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        #expect(StageTest.close(simd_length(r), 1) && StageTest.close(simd_length(u), 1) && StageTest.close(simd_dot(r, u), 0))
        #expect(StageTest.close(simd_cross(r, u), b, 1e-4))   // right-handed
        let ray = c.ray(at: [400, 300], viewSize: [800, 600])
        #expect(StageTest.close(ray.direction, c.basis.forward, 1e-5))
        let toTarget = simd_normalize(c.target - ray.origin)
        #expect(StageTest.close(toTarget, ray.direction, 1e-4))
    }
}
