import Foundation
import Metal
import RealityKit
import simd

/// Streams the simulated joints to Metal. RealityKit waits for the command buffer before drawing the new vertices.
@MainActor
final class StageMetalSkinner {
    private struct Pipeline {
        let device: any MTLDevice
        let queue: any MTLCommandQueue
        let state: any MTLComputePipelineState

        init?() {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return nil }
            #if SWIFT_PACKAGE
            guard let shader = Bundle.module.url(forResource: "StageSkin", withExtension: "metal"),
                  let source = try? String(contentsOf: shader, encoding: .utf8),
                  let library = try? device.makeLibrary(source: source, options: nil) else { return nil }
            #else
            guard let library = device.makeDefaultLibrary() else { return nil }
            #endif
            guard let function = library.makeFunction(name: "deformStageSkin"),
                  let state = try? device.makeComputePipelineState(function: function) else { return nil }
            self.device = device
            self.queue = queue
            self.state = state
        }
    }

    private static let shared = Pipeline()
    private let pipeline: Pipeline
    private let influences: any MTLBuffer
    private let vertexCount: Int
    private var joints: [SIMD4<Float>] = []

    init?(_ skin: StageSkin) {
        guard let pipeline = Self.shared, skin.vertexCount > 0 else { return nil }
        var input: [SIMD4<Float>] = []
        input.reserveCapacity(skin.weights.count * 2)
        for slot in skin.weights.indices {
            input.append(SIMD4(skin.localPositions[slot], skin.weights[slot]))
            input.append(SIMD4(skin.localNormals[slot], Float(skin.bodies[slot])))
        }
        guard let buffer = input.withUnsafeBytes({ bytes in
            bytes.baseAddress.flatMap { pipeline.device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared) }
        }) else { return nil }
        self.pipeline = pipeline
        influences = buffer
        vertexCount = skin.vertexCount
    }

    @discardableResult
    func deform(_ pose: StagePose, origin: SIMD3<Float>, into mesh: LowLevelMesh) -> (any MTLCommandBuffer)? {
        guard pose.bodyCount > 0, let command = pipeline.queue.makeCommandBuffer() else { return nil }
        joints.removeAll(keepingCapacity: true)
        joints.reserveCapacity(pose.bodyCount * 2)
        for b in 0..<pose.bodyCount {
            joints.append(pose.orientations[b].vector)
            joints.append(SIMD4(pose.positions[b] - origin, 0))
        }
        return joints.withUnsafeBytes { bytes in
            guard let address = bytes.baseAddress else { return nil }
            // setBytes copies small palettes immediately. Larger skeletons own an immutable per-command buffer.
            var largePalette: (any MTLBuffer)?
            if bytes.count > 4096 {
                largePalette = pipeline.device.makeBuffer(bytes: address, length: bytes.count, options: .storageModeShared)
                guard largePalette != nil else { return nil }
            }
            guard let encoder = command.makeComputeCommandEncoder() else { return nil }
            command.label = "Deform stage mannequin"
            encoder.setComputePipelineState(pipeline.state)
            encoder.setBuffer(influences, offset: 0, index: 0)
            if let largePalette { encoder.setBuffer(largePalette, offset: 0, index: 1) }
            else { encoder.setBytes(address, length: bytes.count, index: 1) }
            encoder.setBuffer(mesh.replace(bufferIndex: 0, using: command), offset: 0, index: 2)
            var counts = SIMD2(UInt32(pose.bodyCount), UInt32(StageSkin.influences))
            encoder.setBytes(&counts, length: MemoryLayout.size(ofValue: counts), index: 3)
            let width = min(pipeline.state.threadExecutionWidth * 4, pipeline.state.maxTotalThreadsPerThreadgroup)
            encoder.dispatchThreads(MTLSize(width: vertexCount, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            return command
        }
    }
}
