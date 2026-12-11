import CryptoKit
import Darwin
import Foundation
import Metal
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

/// Run against the same saved recording in two optimized checkouts. Markers bracket RealityKit's GPU timeline;
/// the CPU column measures the main thread during simulation-pose application and submission.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1" &&
                             ProcessInfo.processInfo.environment["NBS_PROFILE_FOLDER"] != nil))
@MainActor struct StagePlaybackProfileTests {
    struct Frame: Codable {
        let wallMS: Double
        let mainThreadMS: Double
        let metalIntervalMS: Double
    }
    struct Result: Codable {
        let sourceSHA256: String
        var frames: [String: [Frame]] = [:]
        var clipSeconds: Double = 0
        var clipFrames = 0
        var imageReadbackMS: [Double] = []
        var posePacketIndices: [String: Int] = [:]
        var meshVertexCount: Int = 0
    }

    @Test func profileMatchedPlayback() async throws {
        let env = ProcessInfo.processInfo.environment
        let folder = URL(fileURLWithPath: try #require(env["NBS_PROFILE_FOLDER"]))
        let recordingURL = URL(fileURLWithPath: try #require(env["NBS_PROFILE_RECORDING"]))
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let data = try Data(contentsOf: recordingURL)
        let recording = try Recording.decode(data)
        let source = try #require(recording.segments.first)
        let packets = source.frames
        let index = try FormatsJSON.read(RecordingIndex.self, from: recordingURL.appendingPathExtension("index.json"))
        let walk = try #require(index.segments.first { $0.scenario == "walk-forward-slow" })
        let end = walk.firstPacket + walk.packetCount
        try #require(walk.firstPacket >= 0 && walk.packetCount > 0 && end <= packets.count)
        let clip = Array(packets[walk.firstPacket..<end])
        let stage = StageModel()
        stage.header = source.header
        stage.smoothing = false
        stage.camera.apply(.threeQuarter, reduceMotion: true)
        let capture = try StageCapture(width: 1920, height: 1080)
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let beginEvent = try #require(device.makeSharedEvent()), endEvent = try #require(device.makeSharedEvent())
        let marker = try #require(device.makeBuffer(length: 4))
        var serial: UInt64 = 0
        func measure() async throws -> Frame {
            serial += 1
            let start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)
            let cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
            capture.driver.tick(stage, dt: 1.0 / 60)
            let begin = try #require(queue.makeCommandBuffer()), end = try #require(queue.makeCommandBuffer())
            let first = try #require(begin.makeBlitCommandEncoder())
            first.fill(buffer: marker, range: 0..<4, value: 0)
            first.endEncoding()
            begin.encodeSignalEvent(beginEvent, value: serial)
            end.encodeWaitForEvent(endEvent, value: serial)
            let last = try #require(end.makeBlitCommandEncoder())
            last.fill(buffer: marker, range: 0..<4, value: 1)
            last.endEncoding()
            // Submit the RealityKit work first so that the first marker records just before it becomes runnable.
            try capture.submitFrame(before: [.wait(for: beginEvent, value: serial)],
                                    after: [.signal(endEvent, value: serial)], completion: { _ in })
            var cpuMS = 0.0
            await withCheckedContinuation { done in
                end.addCompletedHandler { _ in done.resume() }
                begin.commit()
                end.commit()
                cpuMS = Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu) / 1e6
            }
            guard end.status == .completed, begin.gpuEndTime > 0, end.gpuEndTime >= begin.gpuEndTime else {
                throw BipedError("Metal did not return valid timing markers.")
            }
            return Frame(wallMS: Double(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start) / 1e6,
                         mainThreadMS: cpuMS, metalIntervalMS: 1000 * (end.gpuEndTime - begin.gpuEndTime))
        }
        var result = Result(sourceSHA256: SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined())
        for overlays in [false, true] {
            stage.showsCenterOfMass = overlays
            stage.showsVelocity = overlays
            stage.showsContacts = overlays
            stage.showsTrail = overlays
            for mode in ["playback", "paused", "orbit"] {
                let key = "\(mode)-\(overlays ? "overlays" : "clean")"
                stage.isPaused = false
                stage.frame = clip[0]
                _ = try await capture.render(stage, dt: 0)
                stage.isPaused = mode != "playback"
                for i in 0..<144 {
                    if mode == "playback" { stage.frame = clip[i % clip.count] }
                    if mode == "orbit" { stage.camera.yaw += 0.009 }
                    let frame = try await measure()
                    if i >= 24 { result.frames[key, default: []].append(frame) }
                }
            }
        }
        // Benchmark the real movie path separately, including encoder setup, transfer and finalization.
        stage.isPaused = false
        let movieFrames = Array(clip.prefix(120))
        result.clipFrames = movieFrames.count
        let start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)
        try await StageCapture.writeClip(frames: movieFrames, stage: stage, to: folder.appendingPathComponent("matched.mov"),
                                         width: 1920, height: 1080, hevc: true, progress: nil)
        result.clipSeconds = Double(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start) / 1e9
        for _ in 0..<60 {
            let started = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)
            try autoreleasepool {
                let image = try capture.readImage()
                withExtendedLifetime(image) {}
            }
            result.imageReadbackMS.append(Double(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - started) / 1e6)
        }
        result.meshVertexCount = try #require(capture.driver.scene.skin).vertexCount
        let indices = try #require(env["NBS_PROFILE_POSES"]).split(separator: ",").compactMap { Int($0) }
        let labels = ["planted", "lifted", "crossed", "fall"]
        try #require(indices.count == labels.count && indices.allSatisfy { packets.indices.contains($0) })
        let pelvis = try #require(source.header.bodyNames.firstIndex(of: "pelvis"))
        stage.showsContacts = false
        stage.showsTrail = false
        stage.showsVelocity = false
        stage.showsCenterOfMass = false
        func still(_ frame: FramePacket, named name: String) async throws {
            stage.frame = frame
            for preset in [StageCameraPreset.front, .threeQuarter] {
                stage.camera.apply(preset, reduceMotion: true)
                let (root, rotation) = StageAxes.bodyPose(positions: frame.bodyPositions, orientations: frame.bodyOrientations, index: pelvis)
                let facing = rotation.act(SIMD3<Float>(1, 0, 0))
                stage.camera.yaw += atan2(-facing.z, facing.x)
                stage.camera.anchor = root
                stage.camera.distance = 3.3
                _ = try await capture.render(stage, dt: 0.25)
                let image = try await capture.render(stage, dt: 0.25)
                try StageCapture.writePNG(image, to: folder.appendingPathComponent("\(name)-\(preset.rawValue).png"))
            }
        }
        for (label, packetIndex) in zip(labels, indices) {
            result.posePacketIndices[label] = packetIndex
            try await still(packets[packetIndex], named: label)
        }
        try FormatsJSON.write(result, to: folder.appendingPathComponent("profile.json"))
    }
}
