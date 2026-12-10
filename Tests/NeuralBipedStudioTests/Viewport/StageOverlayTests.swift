import Foundation
import NeuralBipedKit
import Testing
import simd
@testable import NeuralBipedStudio

@Suite struct StageOverlayTests {
    @Test func velocitiesAreMeasuredInTheHeadingFrameAcrossTheYawWrap() throws {
        let check = try #require(StageMotionReading(command: [1, 0, 0.2], velocity: [-1, 0, 0],
            heading: -.pi + 0.01, previousHeading: .pi - 0.01, dt: 0.1))
        #expect(abs(check.observed.x - 1) < 0.001)
        #expect(abs(check.observed.y) < 0.011)
        #expect(abs(check.observed.z - 0.2) < 0.001)
        #expect(check.target == SIMD3<Float>(1, 0, 0.2))
        #expect(StageMotionReading(command: [], velocity: .zero, heading: 0, previousHeading: 0, dt: 0) == nil)
    }

    @Test func arrowLengthScalesClampsAndThresholds() {
        #expect(StageArrows.length(magnitude: 500, scale: 0.001, threshold: 1, maximum: 0.7) == 0.5)
        #expect(StageArrows.length(magnitude: 5000, scale: 0.001, threshold: 1, maximum: 0.7) == 0.7)
        #expect(StageArrows.length(magnitude: 0.5, scale: 0.001, threshold: 1, maximum: 0.7) == 0)
        #expect(StageArrows.length(magnitude: .nan, scale: 0.001, threshold: 1, maximum: 0.7) == 0)
        #expect(StageArrows.length(magnitude: -3, scale: 0.001, threshold: 0, maximum: 0.7) == 0)
    }

    @Test func arrowLayoutPlacesShaftAndHead() {
        let a = StageArrows.layout(origin: [1, 0, 0], direction: [0, 0, 2], length: 0.5)
        #expect(a.visible)
        #expect(StageTest.close(a.orientation.act([0, 1, 0]), [0, 0, 1]))
        #expect(StageTest.close(a.shaftLength + StageArrows.headLength, 0.5))
        #expect(StageTest.close(a.headCenter, a.shaftLength + StageArrows.headLength / 2))
        #expect(a.headScale == 1)
        // A very short arrow shrinks its head rather than poking out behind the origin.
        let s = StageArrows.layout(origin: .zero, direction: [1, 0, 0], length: 0.03)
        #expect(s.headScale < 1 && s.shaftLength >= 0)
        #expect(StageTest.close(s.headCenter + StageArrows.headLength * s.headScale / 2, 0.03))
        #expect(!StageArrows.layout(origin: .zero, direction: .zero, length: 1).visible)
        #expect(!StageArrows.layout(origin: .zero, direction: [1, 0, 0], length: 0).visible)
        // Pointing straight down is handled.
        #expect(StageTest.close(StageArrows.orientation(toward: [0, -1, 0]).act([0, 1, 0]), [0, -1, 0]))
    }

    @Test func trailIsARingSampledByDistance() {
        var t = StageTrail(capacity: 4, spacing: 0.1)
        let first = t.append([0, 0, 0])
        let tooClose = t.append([0.05, 0, 0])
        let second = t.append([0.2, 0, 0])
        #expect(first && !tooClose && second)
        for x in [0.4, 0.6, 0.8] as [Float] { t.append([x, 0, 0]) }
        #expect(t.count == 4)
        #expect(t[0] == [0.2, 0, 0] && t[3] == [0.8, 0, 0])   // oldest dropped, order kept
        #expect(t.newest == [0.8, 0, 0])
        let r = t.revision
        t.removeAll()
        #expect(t.count == 0 && t.revision != r)
        let invalid = t.append([.nan, 0, 0])
        #expect(!invalid)
    }

    @Test func commandedVelocityUsesTheHeading() {
        // Facing stage +x (MuJoCo +x): forward 1, lateral 0.5 (left = MuJoCo +y = stage -z).
        let v = StageVelocity.commanded(command: [1, 0.5, 0], forward: [1, 0, 0])
        #expect(v.map { StageTest.close($0, [1, 0, -0.5]) } == true)
        // Turned 90° left: forward is stage -z; its left is stage -x.
        let w = StageVelocity.commanded(command: [1, 0.5, 0], forward: [0, 0.3, -2])
        #expect(w.map { StageTest.close($0, [-0.5, 0, -1]) } == true)
        #expect(StageVelocity.commanded(command: [1], forward: [1, 0, 0]) == nil)
        #expect(StageVelocity.commanded(command: [1, 0], forward: [0, 1, 0]) == nil)
    }

    @Test func planarVelocityIgnoresHeight() {
        let v = StageVelocity.planar(from: [0, 1, 0], to: [0.1, 1.5, -0.2], dt: 0.1)
        #expect(v.map { StageTest.close($0, [1, 0, -2]) } == true)
        #expect(StageVelocity.planar(from: .zero, to: .zero, dt: 0) == nil)
    }

    @Test func historyKeepsOneContinuousStretch() {
        var h = StageFrameHistory(capacity: 8)
        for i in 0..<5 { h.record(StageTest.frame(time: Double(i) * 0.5, step: UInt64(i), position: .zero)) }
        for i in 0..<4 { h.record(StageTest.frame(time: Double(i) * 0.5, step: UInt64(i), position: .zero)) }   // reset
        #expect(h.count == 8)
        let recent = h.recent(seconds: 10)
        #expect(recent.count == 4 && recent.first?.time == 0)
        #expect(h.recent(seconds: 0.6).count == 2)
        #expect(StageCapture.frameRate(of: recent) == 15)   // 2 Hz clamps up to 15
    }
}

@Suite struct StagePickingTests {
    @Test func primitiveHits() {
        let ray = StageRay(origin: [0, 0, 5], direction: [0, 0, -1])
        #expect(StagePicking.sphere(ray, center: .zero, radius: 1) == 4)
        #expect(StagePicking.sphere(ray, center: [3, 0, 0], radius: 1) == nil)
        #expect(StagePicking.box(ray, halfExtents: [0.5, 0.5, 0.5]) == 4.5)
        #expect(StagePicking.box(StageRay(origin: [2, 0, 5], direction: [0, 0, -1]), halfExtents: [0.5, 0.5, 0.5]) == nil)
        // Capsule along y: the side at radius, and a cap above the cylinder.
        #expect(StagePicking.capsule(ray, radius: 0.2, cylinderHeight: 1).map { StageTest.close($0, 4.8) } == true)
        let down = StageRay(origin: [0, 5, 0], direction: [0, -1, 0])
        #expect(StagePicking.capsule(down, radius: 0.2, cylinderHeight: 1).map { StageTest.close($0, 4.3) } == true)
    }

    @Test func pickFindsTheNearestBody() {
        let header = FrameHeader(bodyNames: ["near", "far"], rewardTermNames: [], commandCount: 0,
                                 shapes: [.init(bodyIndex: 0, kind: .sphere, size: [0.1, 0, 0]),
                                          .init(bodyIndex: 1, kind: .box, size: [0.2, 0.2, 0.2])])
        let plan = StageScenePlan(header: header)
        var pose = StagePose(bodyCount: 2)
        pose.positions = [[0, 1, 1], [0, 1, -1]]
        let hit = StagePicking.pick(StageRay(origin: [0, 1, 5], direction: [0, 0, -1]), plan: plan, pose: pose)
        #expect(hit?.body == 0)
        #expect(hit.map { StageTest.close($0.point, [0, 1, 1.1]) } == true)
        let miss = StagePicking.pick(StageRay(origin: [3, 1, 5], direction: [0, 0, -1]), plan: plan, pose: pose)
        #expect(miss == nil)
    }

    @Test func pushForceIsInMuJoCoCoordinatesAndClamped() {
        // Dragging 0.5 m up on the stage (y) is +z in MuJoCo.
        let f = StagePicking.pushForce(from: .zero, to: [0, 0.5, 0], gain: 400, maximum: 600)
        #expect(f == SIMD3(0, 0, 200))
        let g = StagePicking.pushForce(from: .zero, to: [0, 0, -10], gain: 400, maximum: 600)   // stage -z is MuJoCo +y
        #expect(abs(g.y - 600) < 1e-3 && abs(g.x) < 1e-9 && abs(g.z) < 1e-9)
        #expect(StagePicking.pushForce(from: .zero, to: .zero) == .zero)
    }

    @Test func dragPlaneFacesTheCamera() {
        let c = StageCamera()
        let p = SIMD3<Float>(0, 1, 0)
        let ray = c.ray(at: [400, 300], viewSize: [800, 600])
        let hit = c.dragPlaneHit(ray, through: p)
        #expect(hit.map { abs(simd_dot($0 - p, c.basis.forward)) < 1e-4 } == true)
    }
}
