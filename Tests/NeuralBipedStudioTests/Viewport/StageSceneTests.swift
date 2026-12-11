import Foundation
import NeuralBipedKit
import Testing
import simd
@testable import NeuralBipedStudio

/// RealityKit entities without rendering: building, rebuilding and per-frame updates.
@Suite @MainActor struct StageSceneTests {
    @Test func boundsProceduralGridBeforeConversionOrAllocation() {
        #expect(StageSkin.gridDimensions(extent: [1, 2, 3], cell: 0.25)?.2 == 13)
        for invalid: Float in [.infinity, .nan, .greatestFiniteMagnitude, -1, 0] {
            #expect(StageSkin.gridDimensions(extent: [1, invalid, 1], cell: 0.1) == nil)
        }
        #expect(StageSkin.gridDimensions(extent: [1000, 1000, 1000], cell: 1) == nil)
        #expect(StageSkin.gridDimensions(extent: [1, 1, 1], cell: 0) == nil)
    }

    @Test func oneEntityPerShape() {
        let scene = StageScene()
        let plan = StageScenePlan(header: StageSyntheticSource().header)
        scene.build(plan)
        #expect(scene.shapeEntities.count == plan.shapes.count)
        // Rebuilding replaces, never accumulates.
        scene.build(plan)
        #expect(scene.shapeEntities.count == plan.shapes.count)
    }

    @Test func headerChangeRebuildsAndAnEqualHeaderDoesNot() {
        let stage = StageModel()
        let driver = StageDriver()
        let source = StageSyntheticSource()
        stage.header = source.header
        driver.tick(stage, dt: 1.0 / 60)
        let first = driver.scene.shapeEntities.first
        #expect(first != nil)
        let revision = stage.headerRevision
        stage.header = source.header   // equal value
        #expect(stage.headerRevision == revision)
        driver.tick(stage, dt: 1.0 / 60)
        #expect(driver.scene.shapeEntities.first === first)

        var other = source.header
        other.shapes.removeLast()
        stage.header = other
        driver.tick(stage, dt: 1.0 / 60)
        #expect(driver.scene.shapeEntities.count == other.shapes.count)
        #expect(driver.scene.shapeEntities.first !== first)

        stage.header = nil
        driver.tick(stage, dt: 1.0 / 60)
        #expect(driver.scene.plan == nil && driver.scene.shapeEntities.isEmpty)
    }

    @Test func framesMoveBodiesAndFollowTracksTheRoot() {
        let stage = StageModel()
        let driver = StageDriver()
        let source = StageSyntheticSource()
        stage.header = source.header
        for step in 0..<90 {
            stage.frame = source.frame(time: Double(step) / 30, step: UInt64(step))
            driver.tick(stage, dt: 1.0 / 30)
        }
        let root = stage.rootPosition
        #expect((root?.x ?? 0) > 2)                     // walked about 3 m along +x
        #expect(stage.rootSpeed > 0.8 && stage.rootSpeed < 1.2)
        #expect(abs(stage.camera.anchor.x - (root?.x ?? 0)) < 0.5)
        #expect(stage.history.count == 90)
        #expect(driver.trail.count > 10)
        #expect(stage.accessibilitySummary.contains("15 bodies"))
    }

    @Test func pausedStageFreezes() {
        let stage = StageModel()
        let driver = StageDriver()
        let source = StageSyntheticSource()
        stage.header = source.header
        for step in 0..<10 {
            stage.frame = source.frame(time: Double(step) / 30, step: UInt64(step))
            driver.tick(stage, dt: 1.0 / 30)
        }
        stage.isPaused = true
        let frozen = driver.pose
        for _ in 0..<10 { driver.tick(stage, dt: 1.0 / 30) }
        #expect(driver.pose == frozen)
    }

    @Test func selectionHighlightsAndTeleportClearsTrail() {
        let stage = StageModel()
        let driver = StageDriver()
        var source = StageSyntheticSource()
        source.episodeLength = 2
        stage.header = source.header
        stage.selectedBodyName = "l_foot"
        var cleared = false
        var previousCount = 0
        for step in 0..<75 {
            stage.frame = source.frame(time: Double(step) / 30, step: UInt64(step))
            driver.tick(stage, dt: 1.0 / 30)
            if driver.trail.count < previousCount { cleared = true }
            previousCount = driver.trail.count
        }
        #expect(cleared)   // the episode wrapped at 2 s and the walker teleported back
        #expect(stage.accessibilitySummary.contains("l_foot selected"))
    }

    @Test func steadyStateTickDoesNotAllocate() {
        let stage = StageModel()
        let driver = StageDriver()
        let source = StageSyntheticSource()
        stage.header = source.header
        stage.history = StageFrameHistory(capacity: 32)   // so its first lap is over before measuring
        stage.showsCenterOfMass = true
        let frames = (0..<200).map { source.frame(time: Double($0) / 30, step: UInt64($0)) }
        // Fill every ring (interpolator, history slots touched, trail) before measuring.
        for f in frames.prefix(150) {
            stage.frame = f
            driver.tick(stage, dt: 1.0 / 30)
        }
        var measured: [FramePacket] = Array(frames.suffix(50))
        let allocations = AllocationCounter.count {
            for i in measured.indices {
                stage.frame = measured[i]
                driver.tick(stage, dt: 1.0 / 60)
                driver.tick(stage, dt: 1.0 / 60)
            }
        }
        measured.removeAll()
        // 100 ticks span more than a second, so the once-a-second VoiceOver summary is rebuilt once (a few small
        // strings). Unoptimised builds also allocate in generic SIMD arithmetic, so the bound holds only for
        // optimised builds (`swift test -c release -Xswiftc -enable-testing`).
        if let allocations {
            print("StageDriver.tick allocations over 100 ticks: \(allocations)")
            #if !DEBUG
            let plan = StageScenePlan(header: source.header)
            let summary = AllocationCounter.count {
                _ = StageSummary.text(plan: plan, isPaused: false, speed: 1, cameraMode: .follow, selected: nil)
            } ?? 0
            // At most two summaries fall in 1.7 s; beyond them, nothing.
            #expect(allocations <= 2 * (summary + 2), "\(allocations) allocations in 100 ticks; a summary costs \(summary)")
            #endif
        }
    }
}
