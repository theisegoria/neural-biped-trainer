import Metal
import RealityKit
import Testing
import simd
@testable import NeuralBipedStudio

@Suite struct StageStudioTests {
    @Test func contactShadowFollowsTheSoleAndFadesWithClearance() {
        let shape = StageShapePlan(bodyIndex: 0, mesh: .box(size: [0.24, 0.06, 0.1]), localPosition: [0.06, 0, 0],
                                   localOrientation: simd_quatf(angle: 0, axis: [0, 1, 0]), side: .right, part: .foot)
        var pose = StagePose(bodyCount: 1)
        pose.positions[0] = [1, 0.03, -2]
        pose.orientations[0] = simd_quatf(angle: .pi / 2, axis: [0, 1, 0])
        let planted = StageFootprint(shape: shape, pose: pose)
        #expect(abs(planted.position.z + 2.06) < 0.001 && abs(planted.yaw - .pi / 2) < 0.001)
        pose.positions[0].y += 0.045
        let lifting = StageFootprint(shape: shape, pose: pose)
        #expect(planted.opacity > lifting.opacity && lifting.opacity > 0)
        #expect(lifting.scale.x > planted.scale.x)
        pose.positions[0].y += 0.2
        #expect(StageFootprint(shape: shape, pose: pose).opacity == 0)
    }

    @Test func softboxRadianceRetainsValuesAboveDisplayWhite() throws {
        let image = try #require(StageGeometry.studioEnvironment(width: 48, height: 24))
        #expect(image.bitsPerComponent == 32)
        let data = try #require(image.dataProvider?.data)
        let pointer = try #require(CFDataGetBytePtr(data))
        let pixels = UnsafeRawBufferPointer(start: pointer, count: CFDataGetLength(data)).bindMemory(to: Float.self)
        #expect((pixels.max() ?? 0) > 2)
        #expect(pixels.allSatisfy { $0.isFinite && $0 >= 0 })
    }

    @MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1"))
    func metalAgreesWithCPUSkinningAfterRotationAndTranslation() throws {
        let shape = StageSkin(vertexCount: 2, indices: [0, 1, 0], bodies: [0, 1, 0, 1, 0, 0],
                              weights: [0.35, 0.65, 0, 1, 0, 0],
                              localPositions: [[1, 0, 0], [0, 2, 0], .zero, [0, 0, 1], .zero, .zero],
                              localNormals: [[1, 0, 0], [0, 1, 0], .zero, [0, 0, 1], .zero, .zero], root: 0, reach: 3)
        let skinner = try #require(StageMetalSkinner(shape))
        var descriptor = LowLevelMesh.Descriptor()
        descriptor.vertexCapacity = 2
        descriptor.indexCapacity = 3
        descriptor.vertexAttributes = [.init(semantic: .position, format: .float3, offset: 0),
                                       .init(semantic: .normal, format: .float3, offset: 12)]
        descriptor.vertexLayouts = [.init(bufferIndex: 0, bufferStride: StageSkin.vertexStride)]
        let mesh = try LowLevelMesh(descriptor: descriptor)
        for bodyCount in [2, 160] {
            var pose = StagePose(bodyCount: bodyCount)
            pose.positions[0] = [-3, 1, 2]
            pose.positions[1] = [0.75, 2, -0.4]
            pose.orientations[0] = simd_quatf(angle: 0.7, axis: [1, 0, 0])
            pose.orientations[1] = simd_quatf(angle: -1.2, axis: [0, 1, 0])
            var expected = [Float](repeating: 0, count: shape.vertexCount * 6)
            expected.withUnsafeMutableBytes { shape.write(pose: pose, origin: pose.positions[0], into: $0) }
            let command = try #require(skinner.deform(pose, origin: pose.positions[0], into: mesh))
            command.waitUntilCompleted()
            #expect(command.status == .completed)
            mesh.withUnsafeBytes(bufferIndex: 0) { bytes in
                let values = bytes.bindMemory(to: Float.self)
                #expect(expected.indices.allSatisfy { abs(values[$0] - expected[$0]) < 0.0001 })
            }
        }
    }
}
