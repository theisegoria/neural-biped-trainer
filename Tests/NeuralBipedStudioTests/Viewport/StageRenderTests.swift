import CoreGraphics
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

    /// NBU-17: a run's rough ground, drawn from its seeded height field, from the default view and three presets.
    @Test func rendersRoughGround() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("StageTerrain-\(UUID().uuidString.prefix(8))")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        print("Stage terrain renders: \(folder.path)")

        let stage = StageModel()
        let source = StageSyntheticSource()
        stage.header = source.header
        stage.terrain = try BipedEnvironmentConfiguration.Terrain(amplitude: 0.12, seed: 3).field()
        let capture = try StageCapture(width: 960, height: 540)
        let mirror = StageCapture.mirror(of: stage)
        #expect(mirror.terrain == stage.terrain)
        for step in 0..<20 {
            mirror.frame = source.frame(time: Double(step) / 30, step: UInt64(step))
            let image = try await capture.render(mirror, dt: 1.0 / 30)
            if step == 19 { try StageCapture.writePNG(image, to: folder.appendingPathComponent("rough_default.png")) }
        }
        for preset in [StageCameraPreset.side, .front, .top] {
            mirror.camera.apply(preset, reduceMotion: true)
            let image = try await capture.render(mirror, dt: 1.0 / 30)
            try StageCapture.writePNG(image, to: folder.appendingPathComponent("rough_\(preset.rawValue).png"))
        }
        // Back to flat ground: the terrain goes.
        mirror.terrain = nil
        mirror.camera.apply(.side, reduceMotion: true)
        let flat = try await capture.render(mirror, dt: 1.0 / 30)
        try StageCapture.writePNG(flat, to: folder.appendingPathComponent("flat_side.png"))
    }

    /// Measures how open each vertex of the bundled bodies is and writes it beside them (`<style>.nbsshade`), which
    /// the stage then reads instead of measuring at launch. Run after changing a body or `StageOcclusion`:
    /// `NBS_BAKE_BODY_SHADING=1 swift test -c release --filter bakesTheBodyShading`.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_BAKE_BODY_SHADING"] == "1"))
    func bakesTheBodyShading() throws {
        let folder = try #require(StageBodyAsset.bundledDirectory)
        for style in [StageBodyStyle.male, .female] {
            let data = try Data(contentsOf: folder.appendingPathComponent("\(style.rawValue).nbsbody"))
            var asset = try #require(StageBodyAsset(data: data))
            asset.prepareShading()
            #expect(asset.eyes.count == 2)
            try asset.bakedShading.write(to: folder.appendingPathComponent("\(style.rawValue).nbsshade"))
        }
    }

    /// The built-in humanoid on the scripted gait, with its body mesh, from three sides and at four moments.
    @Test func rendersTheHumanoidBody() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["NBS_RENDER_FOLDER"]
            ?? FileManager.default.temporaryDirectory.appendingPathComponent("BodyRenders-\(UUID().uuidString.prefix(8))").path)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        print("Body renders: \(folder.path)")
        let (header, packets) = try DemoRecording.packets(seed: 1, duration: 4)
        let stage = StageModel()
        stage.header = header
        let capture = try StageCapture(width: 900, height: 1100)
        let mirror = StageCapture.mirror(of: stage)
        mirror.showsContacts = false
        mirror.showsVelocity = false
        mirror.showsTrail = false
        func show(_ index: Int) async throws -> CGImage {
            mirror.frame = packets[min(index, packets.count - 1)]
            _ = try await capture.render(mirror, dt: 1.0 / 30)
            return try await capture.render(mirror, dt: 1.0)
        }
        _ = try await show(0)
        for preset in [StageCameraPreset.threeQuarter, .front, .side] {
            mirror.camera.apply(preset, reduceMotion: true)
            mirror.camera.distance = 3.1
            try StageCapture.writePNG(try await show(0), to: folder.appendingPathComponent("stand_\(preset.rawValue).png"))
        }
        mirror.camera.apply(.threeQuarter, reduceMotion: true)
        mirror.camera.distance = 3.1
        mirror.camera.yaw += .pi
        try StageCapture.writePNG(try await show(0), to: folder.appendingPathComponent("stand_back.png"))
        mirror.camera.yaw -= .pi
        // Close views, where the surface, the eyes and the contact with the floor are judged.
        for (name, height, distance) in [("head", Float(0.74), Float(0.75)), ("torso", 0.35, 1.3), ("feet", -0.78, 0.9)] {
            mirror.camera.panOffset = [0, height, 0]
            mirror.camera.distance = distance
            try StageCapture.writePNG(try await show(0), to: folder.appendingPathComponent("detail_\(name).png"))
        }
        mirror.camera.panOffset = .zero
        mirror.camera.distance = 3.1
        for index in [40, 55, 70] {
            try StageCapture.writePNG(try await show(index), to: folder.appendingPathComponent("walk_\(index).png"))
        }
        for style in [StageBodyStyle.female, .generated] {
            mirror.bodyStyle = style
            for preset in [StageCameraPreset.front, .side] {
                mirror.camera.apply(preset, reduceMotion: true)
                mirror.camera.distance = 3.1
                try StageCapture.writePNG(try await show(0), to: folder.appendingPathComponent("\(style.rawValue)_\(preset.rawValue).png"))
            }
        }
    }
}
