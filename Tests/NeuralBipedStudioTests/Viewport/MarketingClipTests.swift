import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

/// Marketing clips of the demo walker (the scripted gait), written to `NBS_MARKETING_CLIPS`. GPU only.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1"
    && ProcessInfo.processInfo.environment["NBS_MARKETING_CLIPS"] != nil))
@MainActor struct MarketingClipTests {
    @Test func writesWalkingClips() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["NBS_MARKETING_CLIPS"]!)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let (header, packets) = try DemoRecording.packets(seed: 1, duration: 10, resetTime: 0)

        struct Shot { let name: String; let preset: StageCameraPreset; let distance: Float; let style: StageBodyStyle; let overlays: Bool }
        let shots = [
            Shot(name: "walk-three-quarter", preset: .threeQuarter, distance: 3.4, style: .mannequin, overlays: false),
            Shot(name: "walk-side", preset: .side, distance: 4.2, style: .male, overlays: false),
            Shot(name: "walk-female", preset: .threeQuarter, distance: 3.4, style: .female, overlays: false),
            Shot(name: "walk-analysis-overlays", preset: .threeQuarter, distance: 3.8, style: .male, overlays: true),
        ]
        for shot in shots {
            let stage = StageModel()
            stage.header = header
            stage.bodyStyle = shot.style
            stage.cameraMode = .follow
            stage.showsContacts = shot.overlays
            stage.showsCenterOfMass = shot.overlays
            stage.showsVelocity = shot.overlays
            stage.showsTrail = shot.overlays
            stage.camera.apply(shot.preset, reduceMotion: true)
            stage.camera.distance = shot.distance
            let url = folder.appendingPathComponent("neural-biped-studio-\(shot.name).mov")
            try await StageCapture.writeClip(frames: packets, stage: stage, to: url, width: 1920, height: 1080, hevc: false, progress: nil)
            print("Clip: \(url.path)")
        }
    }
}
