import Foundation
import NeuralBipedKit
import Testing
import simd
@testable import NeuralBipedStudio

/// The body mesh: reading the skeleton from shapes and a pose, building the surface, and posing it. No rendering.
@Suite struct StageSkinTests {
    private static func pose(_ frame: FramePacket, bodies: Int) -> StagePose {
        var pose = StagePose(bodyCount: bodies)
        for b in 0..<bodies {
            (pose.positions[b], pose.orientations[b]) = StageAxes.bodyPose(positions: frame.bodyPositions,
                                                                          orientations: frame.bodyOrientations, index: b)
        }
        return pose
    }

    private static func walker(time: Double = 0.4) -> (StageScenePlan, StagePose) {
        let source = StageSyntheticSource()
        let plan = StageScenePlan(header: source.header)
        return (plan, pose(source.frame(time: time, step: 0), bodies: plan.bodyCount))
    }

    @Test func skeletonIsReadFromShapesAndOnePose() throws {
        let (plan, pose) = Self.walker()
        let skeleton = try #require(StageSkeleton(plan: plan, pose: pose))
        func parent(_ name: String) -> String? {
            skeleton.parent[plan.bodyNames.firstIndex(of: name)!].map { plan.bodyNames[$0] }
        }
        #expect(parent("pelvis") == nil)
        #expect(parent("torso") == "pelvis")
        #expect(parent("head") == "torso")
        #expect(parent("l_upper_arm") == "torso" && parent("l_lower_arm") == "l_upper_arm" && parent("l_hand") == "l_lower_arm")
        #expect(parent("r_thigh") == "pelvis" && parent("r_shin") == "r_thigh" && parent("r_foot") == "r_shin")
    }

    /// The built-in humanoid on the scripted gait: a real articulated model, so the unrotated skeleton must come out
    /// the same from any of its poses.
    @Test func humanoidSkeletonDoesNotDependOnThePose() throws {
        let (header, packets) = try DemoRecording.packets(seed: 1, duration: 2)
        let plan = StageScenePlan(header: header)
        let first = try #require(StageSkeleton(plan: plan, pose: Self.pose(packets[0], bodies: plan.bodyCount)))
        let later = try #require(StageSkeleton(plan: plan, pose: Self.pose(packets[packets.count - 1], bodies: plan.bodyCount)))
        func parent(_ name: String) -> String? {
            first.parent[plan.bodyNames.firstIndex(of: name)!].map { plan.bodyNames[$0] }
        }
        #expect(parent("abdomen") == "pelvis" && parent("thorax") == "abdomen" && parent("head") == "thorax")
        #expect(parent("left_upper_arm") == "thorax" && parent("left_forearm") == "left_upper_arm" && parent("left_hand") == "left_forearm")
        #expect(parent("right_thigh") == "pelvis" && parent("right_shank") == "right_thigh")
        #expect(parent("right_foot") == "right_shank" && parent("right_toes") == "right_foot")
        #expect(later.parent == first.parent)
        for b in 0..<plan.bodyCount { #expect(StageTest.close(later.zeroPosition[b], first.zeroPosition[b], 2e-3)) }
        // The arms are spread in the bind pose and the hands end up well clear of the hips.
        let hand = plan.bodyNames.firstIndex(of: "left_hand")!, pelvis = plan.bodyNames.firstIndex(of: "pelvis")!
        #expect(abs(first.bindPosition[hand].z - first.bindPosition[pelvis].z) > abs(first.zeroPosition[hand].z - first.zeroPosition[pelvis].z) + 0.15)
    }

    @Test func rolesComeFromNames() {
        #expect(StageSkinRole(name: "left_upper_arm") == .upperArm)
        #expect(StageSkinRole(name: "l_lower_arm") == .forearm)
        #expect(StageSkinRole(name: "right_forearm") == .forearm)
        #expect(StageSkinRole(name: "LeftShank") == .shank)
        #expect(StageSkinRole(name: "left_toes") == .toes)
        #expect(StageSkinRole(name: "thorax") == .chest)
        #expect(StageSkinRole(name: "tail_2") == .other)
        #expect(StageSkinRole(name: "left_index_finger") == .other)
    }

    @Test func scatteredBodiesHaveNoSkin() {
        var header = StageSyntheticSource().header
        header.bodyNames = ["a", "b"]
        header.shapes = [.init(bodyIndex: 0, kind: .sphere, size: [0.1, 0, 0]), .init(bodyIndex: 1, kind: .sphere, size: [0.1, 0, 0])]
        let plan = StageScenePlan(header: header)
        var pose = StagePose(bodyCount: 2)
        pose.positions[1] = [3, 0, 0]
        #expect(StageSkin.build(plan: plan, pose: pose) == nil)
    }

    @Test func surfaceIsClosedOutwardAndFullyBound() throws {
        let (plan, pose) = Self.walker()
        let skin = try #require(StageSkin.build(plan: plan, pose: pose, cell: 0.014))
        #expect(skin.vertexCount > 2_000)
        let inRange = skin.indices.allSatisfy { Int($0) < skin.vertexCount }
        #expect(skin.indices.count % 3 == 0 && inRange)
        for i in 0..<skin.vertexCount {
            let w = (0..<StageSkin.influences).reduce(Float(0)) { $0 + skin.weights[i * StageSkin.influences + $1] }
            #expect(abs(w - 1) < 1e-4)
        }
        // Posed, every triangle faces the way its vertices' normals point.
        var bytes = [UInt8](repeating: 0, count: skin.vertexCount * StageSkin.vertexStride)
        bytes.withUnsafeMutableBytes { skin.write(pose: pose, origin: .zero, into: $0) }
        let floats = bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        func position(_ i: UInt32) -> SIMD3<Float> { SIMD3(floats[Int(i) * 6], floats[Int(i) * 6 + 1], floats[Int(i) * 6 + 2]) }
        func normal(_ i: UInt32) -> SIMD3<Float> { SIMD3(floats[Int(i) * 6 + 3], floats[Int(i) * 6 + 4], floats[Int(i) * 6 + 5]) }
        let finite = floats.allSatisfy(\.isFinite)
        #expect(finite)
        var agree = 0, triangles = 0
        // Each edge is used once in each direction when the surface is closed.
        var edges: [UInt64: Int] = [:]
        for t in stride(from: 0, to: skin.indices.count, by: 3) {
            let a = skin.indices[t], b = skin.indices[t + 1], c = skin.indices[t + 2]
            let face = simd_cross(position(b) - position(a), position(c) - position(a))
            if simd_length_squared(face) > 1e-14 {
                triangles += 1
                if simd_dot(face, normal(a) + normal(b) + normal(c)) > 0 { agree += 1 }
            }
            for (u, v) in [(a, b), (b, c), (c, a)] { edges[UInt64(u) << 32 | UInt64(v), default: 0] += 1 }
        }
        #expect(Double(agree) > 0.98 * Double(triangles))
        let unmatched = edges.keys.filter { edges[UInt64($0 & 0xffff_ffff) << 32 | $0 >> 32] != edges[$0] }.count
        #expect(unmatched == 0)

        // The figure is as tall as the character: feet near the ground, head about 1.6 m up.
        let ys = stride(from: 1, to: floats.count, by: 6).map { floats[$0] }
        #expect((ys.max() ?? 0) - (ys.min() ?? 0) > 1.3 && (ys.max() ?? 0) - (ys.min() ?? 0) < 2.2)
    }

    @Test func skinFollowsTheBodies() throws {
        let (plan, pose) = Self.walker()
        let skin = try #require(StageSkin.build(plan: plan, pose: pose, cell: 0.016))
        func vertices(_ pose: StagePose, origin: SIMD3<Float>) -> [Float] {
            var bytes = [UInt8](repeating: 0, count: skin.vertexCount * StageSkin.vertexStride)
            bytes.withUnsafeMutableBytes { skin.write(pose: pose, origin: origin, into: $0) }
            return bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        // Moving every body by the same step moves every vertex by it, and writing relative to the moved origin
        // gives the same numbers back.
        var moved = pose
        let step = SIMD3<Float>(2, 0.5, -1)
        for b in 0..<moved.bodyCount { moved.positions[b] += step }
        let a = vertices(pose, origin: .zero), b = vertices(moved, origin: step)
        let same = zip(a, b).allSatisfy { abs($0 - $1) < 1e-4 }
        #expect(same)
        // Every vertex stays within the reach the mesh's bounds are sized by.
        let root = pose.positions[skin.root]
        let c = vertices(pose, origin: root)
        for i in 0..<skin.vertexCount { #expect(simd_length(SIMD3(c[i * 6], c[i * 6 + 1], c[i * 6 + 2])) <= skin.reach * 1.05) }
    }
}

/// The skin inside the scene.
@Suite @MainActor struct StageSkinSceneTests {
    @Test func theSkinReplacesTheShapesAndTheSelectedBodyShowsThrough() {
        let stage = StageModel()
        let driver = StageDriver()
        driver.scene.buildsSkinSynchronously = true
        let source = StageSyntheticSource()
        stage.header = source.header
        stage.frame = source.frame(time: 0, step: 0)
        driver.tick(stage, dt: 1.0 / 60)
        #expect(driver.scene.skin != nil)
        let hidden = driver.scene.shapeEntities.allSatisfy { !$0.isEnabled }
        #expect(hidden)
        stage.selectedBodyName = "r_thigh"
        driver.tick(stage, dt: 1.0 / 60)
        let shown = driver.scene.shapeEntities.filter(\.isEnabled).count
        #expect(shown == 1)
        driver.scene.showsCollisionShapes = true
        let all = driver.scene.shapeEntities.allSatisfy(\.isEnabled)
        #expect(all)
        // A new character drops the old skin.
        var other = source.header
        other.shapes.removeLast()
        stage.header = other
        driver.tick(stage, dt: 1.0 / 60)
        #expect(driver.scene.plan?.shapes.count == other.shapes.count)
    }
}
