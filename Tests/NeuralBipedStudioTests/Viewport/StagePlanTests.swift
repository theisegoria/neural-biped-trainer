import Foundation
import NeuralBipedKit
import Testing
import simd
@testable import NeuralBipedStudio

@Suite struct StagePlanTests {
    @Test(arguments: [("l_thigh", StageBodySide.left), ("left_foot", .left), ("LeftHand", .left), ("foot_l", .left),
                      ("r_upper_arm", .right), ("RightShin", .right), ("hand_R", .right), ("thigh.right", .right),
                      ("pelvis", .center), ("spine_mid", .center), ("head", .center), ("lr_joint", .center),
                      ("lower_arm", .center), ("ring", .center)])
    func sideFromName(name: String, side: StageBodySide) {
        #expect(StageBodyNames.side(name) == side)
    }

    @Test(arguments: [("l_foot", StageBodyPart.foot), ("r_toes", .foot), ("LeftHand", .hand), ("l_index_distal", .hand),
                      ("r_thumb_proximal", .hand), ("head", .head), ("neck", .head), ("pelvis", .torso),
                      ("spine_upper", .torso), ("l_thigh", .limb), ("r_lower_arm_twist", .limb)])
    func partFromName(name: String, part: StageBodyPart) {
        #expect(StageBodyNames.part(name) == part)
    }

    @Test func rootPrefersThePelvisAmongBodiesWithShapes() {
        #expect(StageBodyNames.rootBody(names: ["world", "torso", "pelvis"], bodiesWithShapes: [1, 2]) == 2)
        #expect(StageBodyNames.rootBody(names: ["world", "pelvis", "a"], bodiesWithShapes: [2]) == 2)
        #expect(StageBodyNames.rootBody(names: ["a", "b"], bodiesWithShapes: []) == nil)
    }

    @Test func shapeMeshParametersFollowTheAxisMapping() {
        let capsule = FrameHeader.Shape(bodyIndex: 0, kind: .capsule, size: [0.05, 0.2, 0])
        #expect(StageScenePlan.mesh(for: capsule) == .capsule(radius: 0.05, cylinderHeight: 0.4))
        // Box half extents (x, y, z) in MuJoCo become full sizes (x, z, y) on the stage.
        let box = FrameHeader.Shape(bodyIndex: 0, kind: .box, size: [0.1, 0.2, 0.3])
        #expect(StageScenePlan.mesh(for: box) == .box(size: [0.2, 0.6, 0.4]))
        let sphere = FrameHeader.Shape(bodyIndex: 0, kind: .sphere, size: [0.07, 0, 0])
        #expect(StageScenePlan.mesh(for: sphere) == .sphere(radius: 0.07))
        let broken = FrameHeader.Shape(bodyIndex: 0, kind: .sphere, size: [.nan, 0, 0])
        #expect(StageScenePlan.mesh(for: broken) == .sphere(radius: StageMesh.minimumSize))
        #expect(StageMesh.capsule(radius: 0.05, cylinderHeight: 0.4).boundingRadius == 0.25)
    }

    @Test func planFromTheSyntheticHumanoid() {
        let header = StageSyntheticSource().header
        let plan = StageScenePlan(header: header)
        #expect(plan.shapes.count == header.shapes.count)
        #expect(plan.bodyCount == 15)
        #expect(plan.rootBody == 0)
        #expect(plan.shapes[11].part == .foot && plan.shapes[11].side == .left)
        #expect(plan.shapes[8].part == .hand && plan.shapes[8].side == .right)
        // Shape offsets are converted too: the torso capsule sits above the pelvis on stage y.
        #expect(plan.shapes[1].localPosition == [0, 0.17, 0])
    }

    @Test func shapesOnUnknownBodiesAreSkipped() {
        let header = FrameHeader(bodyNames: ["a"], rewardTermNames: [], commandCount: 0,
                                 shapes: [.init(bodyIndex: 0, kind: .sphere, size: [0.1, 0, 0]),
                                          .init(bodyIndex: 3, kind: .sphere, size: [0.1, 0, 0])])
        #expect(StageScenePlan(header: header).shapes.count == 1)
    }

    @Test func capsuleGeometryIsClosedAndSized() {
        let g = StageGeometry.capsule(radius: 0.1, cylinderHeight: 0.4, segments: 12, capRings: 4)
        #expect(g.positions.count == g.normals.count)
        #expect(g.indices.count % 3 == 0)
        #expect(g.indices.allSatisfy { Int($0) < g.positions.count })
        let ys = g.positions.map(\.y)
        #expect(StageTest.close(ys.max() ?? 0, 0.3) && StageTest.close(ys.min() ?? 0, -0.3))
        #expect(g.normals.allSatisfy { StageTest.close(simd_length($0), 1, 1e-4) })
        // Outward winding: each triangle's face normal agrees with its vertex normals.
        for i in stride(from: 0, to: g.indices.count, by: 3) {
            let a = g.positions[Int(g.indices[i])], b = g.positions[Int(g.indices[i + 1])], c = g.positions[Int(g.indices[i + 2])]
            let n = simd_cross(b - a, c - a)
            guard simd_length(n) > 1e-9 else { continue }
            #expect(simd_dot(n, g.normals[Int(g.indices[i])] + g.normals[Int(g.indices[i + 1])] + g.normals[Int(g.indices[i + 2])]) > 0)
        }
    }

    @Test func groundFadesToTransparentAtTheEdge() {
        let px = StageGeometry.groundPixels(size: 64, metres: 16, fadeStart: 2, fadeEnd: 7)
        #expect(px[4 * (32 * 64 + 32) + 3] == 255)   // centre opaque
        #expect(px[3] == 0)                          // corner transparent
    }
}
