import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

/// Offscreen renders of the synthetic walker to PNGs (and a short clip), for a person to look at. Uses the GPU, so
/// it runs only with `NBS_GPU_TESTS=1`. The folder is printed and kept.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1"))
@MainActor struct StageRenderTests {
    @Test func rendersAWalkingHumanoid() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("StageRenders-\(UUID().uuidString.prefix(8))")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        print("Stage renders: \(folder.path)")

        let stage = StageModel()
        let source = StageSyntheticSource()
        stage.header = source.header
        stage.showsCenterOfMass = true
        stage.selectedBodyName = "r_thigh"
        let capture = try StageCapture(width: 960, height: 540)
        let mirror = StageCapture.mirror(of: stage)
        // A second of walking, every tenth frame saved; presets on the last frames.
        for step in 0..<40 {
            let frame = source.frame(time: Double(step) / 30, step: UInt64(step))
            stage.frame = frame
            stage.history.record(frame)   // the live view's driver would record it
            mirror.frame = frame
            let image = try await capture.render(mirror, dt: 1.0 / 30)
            if step % 10 == 9 {
                try StageCapture.writePNG(image, to: folder.appendingPathComponent(String(format: "walk_%02d.png", step)))
            }
        }
        for preset in [StageCameraPreset.side, .front, .top] {
            mirror.camera.apply(preset, reduceMotion: true)
            let image = try await capture.render(mirror, dt: 1.0 / 30)
            try StageCapture.writePNG(image, to: folder.appendingPathComponent("preset_\(preset.rawValue).png"))
            #expect(image.width == 960 && image.height == 540)
        }

        // The public entry points: a still and a two-second clip from the history.
        try await stage.saveImage(to: folder.appendingPathComponent("still.png"), width: 640, height: 360)
        try await stage.saveClip(to: folder.appendingPathComponent("clip.mov"), seconds: 1, width: 640, height: 360)
        let clip = try FileManager.default.attributesOfItem(atPath: folder.appendingPathComponent("clip.mov").path)
        #expect((clip[.size] as? Int ?? 0) > 1000)
    }
}
