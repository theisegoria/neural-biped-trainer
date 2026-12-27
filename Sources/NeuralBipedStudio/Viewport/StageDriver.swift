import Foundation
import NeuralBipedKit
import simd

/// Runs the stage once per displayed frame: rebuilds the scene when the header changes, feeds new frames to the
/// interpolator, writes the interpolated pose, steps the camera and updates the overlays.
///
/// The per-frame path (`tick`) only copies values into storage sized when the character was built and writes entity
/// transforms; it creates no entities, arrays, strings or closures. The exceptions are the first frames after a
/// character change (rings filling up) and the VoiceOver summary, rebuilt once a second.
@MainActor
final class StageDriver {
    let scene = StageScene()
    private(set) var interpolator = StageInterpolator()
    private(set) var pose = StagePose(bodyCount: 0)
    private(set) var trail = StageTrail(capacity: StageOverlayEntities.trailCapacity)
    // Revision numbers are local to each model. A capture renderer can outlive
    // its previous model, even when a new object is allocated at the same address.
    private weak var boundStage: StageModel?
    private var headerRevision = -1
    private var terrainRevision = -1
    private var replayRevision = -1
    private var frameRevision = -1
    private var sampledFrameRevision = -1
    private var sampledTime: Double?
    private var clock: Double = 0
    private var latestRoot: SIMD3<Float>?
    private var previousRoot: (position: SIMD3<Float>, heading: Float, time: Double)?
    private var readoutClock = -1.0
    private var velocity: SIMD3<Float>?
    private var snapFollow = true
    private var selectedName: String?
    private var summaryClock: Double = -10
    /// The push being dragged, in stage coordinates, drawn as an arrow.
    var pushDrag: (start: SIMD3<Float>, end: SIMD3<Float>)?

    /// Advances the stage by `dt` seconds of wall-clock time.
    func tick(_ stage: StageModel, dt: Double) {
        let dt = dt.isFinite ? min(max(dt, 0), 0.25) : 0
        clock += dt
        let changedStage = boundStage !== stage
        if changedStage {
            boundStage = stage
            pushDrag = nil
        }
        if changedStage || stage.headerRevision != headerRevision { rebuild(stage) }
        let changedGround = changedStage || stage.terrainRevision != terrainRevision
        if changedGround || stage.replayRevision != replayRevision {
            replayRevision = stage.replayRevision
            interpolator.reset()
            frameRevision = -1
            sampledTime = nil
            latestRoot = nil
            previousRoot = nil
            velocity = nil
            readoutClock = -1
            stage.motionReading = nil
            stage.rootSpeed = 0
            trail.removeAll()
            snapFollow = true
            if changedGround {
                terrainRevision = stage.terrainRevision
                scene.setTerrain(stage.terrain, boxes: stage.stairBoxes)
            }
        }
        scene.bodyStyle = stage.bodyStyle
        guard let plan = scene.plan else { return }

        if stage.frameRevision != frameRevision, let frame = stage.frame {
            frameRevision = stage.frameRevision
            receive(frame, plan: plan, stage: stage)
        }

        // A cut has no next sample to absorb the interpolation delay.
        interpolator.smoothing = stage.smoothing && !stage.isReplayEndpoint
        interpolator.advance(dt: dt, paused: stage.isPaused)
        let time = interpolator.smoothing ? interpolator.playhead : interpolator.newestTime
        let sampled = sampledTime == nil || (!stage.isPaused && (time != sampledTime || sampledFrameRevision != frameRevision))
        if sampled && !interpolator.sample(into: &pose) {
            scene.apply(stage.camera)
            return
        }
        if sampled {
            sampledTime = time
            sampledFrameRevision = frameRevision
        }
        scene.apply(pose, sampled: sampled)

        var root: SIMD3<Float>?
        if let r = plan.rootBody, r < pose.bodyCount { root = pose.positions[r] }
        stage.rootPosition = root

        let ground = root.map { p in SIMD3(p.x, scene.terrain?.surface(x: p.x, z: p.z)?.height ?? 0, p.z) }
        stage.camera.step(dt: Float(dt), followTarget: stage.cameraMode == .follow ? root : nil,
                          snap: snapFollow, ground: ground?.y)
        if dt > 0 { snapFollow = false }
        scene.apply(stage.camera)

        updateOverlays(stage, plan: plan, root: root, ground: ground)
        if stage.selectedBodyName != selectedName {
            selectedName = stage.selectedBodyName
            scene.highlight(body: selectedName.flatMap { name in plan.bodyNames.firstIndex(of: name) })
        }
        if clock - summaryClock >= 1 {
            summaryClock = clock
            let summary = StageSummary.text(plan: plan, isPaused: stage.isPaused, speed: stage.rootSpeed,
                                            cameraMode: stage.cameraMode, selected: stage.selectedBodyName)
            if summary != stage.accessibilitySummary { stage.accessibilitySummary = summary }
        }
    }

    private func rebuild(_ stage: StageModel) {
        headerRevision = stage.headerRevision
        frameRevision = -1
        sampledTime = nil
        interpolator.reset()
        trail.removeAll()
        latestRoot = nil
        previousRoot = nil
        velocity = nil
        snapFollow = true
        selectedName = nil
        stage.rootPosition = nil
        stage.rootSpeed = 0
        stage.motionReading = nil
        readoutClock = -1
        if let header = stage.header {
            let plan = StageScenePlan(header: header)
            scene.build(plan)
            pose = StagePose(bodyCount: plan.bodyCount)
            stage.accessibilitySummary = StageSummary.text(plan: plan, isPaused: stage.isPaused, speed: 0,
                                                           cameraMode: stage.cameraMode, selected: nil)
        } else {
            scene.clear()
            stage.accessibilitySummary = "No character loaded."
        }
        summaryClock = clock
    }

    private func receive(_ frame: FramePacket, plan: StageScenePlan, stage: StageModel) {
        let result = interpolator.push(frame, arrival: clock)
        guard result == .appended || result == .discontinuity else { return }
        if !stage.isPaused { stage.history.record(frame) }
        if result == .discontinuity {
            trail.removeAll()
            velocity = nil
            previousRoot = nil
            stage.motionReading = nil
            stage.rootSpeed = 0
            snapFollow = true
        }
        guard let r = plan.rootBody, r < frame.bodyCount else { latestRoot = nil; return }
        let p = StageAxes.stage(SIMD3(frame.bodyPositions[3 * r], frame.bodyPositions[3 * r + 1], frame.bodyPositions[3 * r + 2]))
        latestRoot = p
        let pose = StageAxes.bodyPose(positions: frame.bodyPositions, orientations: frame.bodyOrientations, index: r)
        let forward = pose.1.act(SIMD3<Float>(1, 0, 0))
        let heading = atan2(-forward.z, forward.x)
        if let prev = previousRoot, let v = StageVelocity.planar(from: prev.position, to: p, dt: frame.time - prev.time) {
            velocity = velocity.map { $0 + (v - $0) * 0.25 } ?? v
            stage.rootSpeed = simd_length(velocity ?? v)
            if clock - readoutClock >= 0.25 {
                readoutClock = clock
                stage.motionReading = StageMotionReading(command: frame.command, velocity: v, heading: heading,
                                                         previousHeading: prev.heading, dt: frame.time - prev.time)
            }
        }
        previousRoot = (p, heading, frame.time)
    }

    private func updateOverlays(_ stage: StageModel, plan: StageScenePlan, root: SIMD3<Float>?, ground: SIMD3<Float>?) {
        let overlays = scene.overlays
        // Overlays come from the newest frame; shift them horizontally by how far the displayed (interpolated)
        // root lags it, so they stay attached to the figure.
        var shift = SIMD3<Float>.zero
        if let root, let latest = latestRoot { shift = SIMD3(root.x - latest.x, 0, root.z - latest.z) }
        let frame = stage.frame
        overlays.updateContacts(frame?.contacts ?? [], shift: shift, visible: stage.showsContacts && frame != nil)
        if stage.showsCenterOfMass, let f = frame {
            overlays.updateCenterOfMass(StageAxes.stage(f.centerOfMass) + shift, terrain: scene.terrain)
        } else {
            overlays.updateCenterOfMass(nil)
        }
        if stage.showsVelocity, let ground, let r = plan.rootBody, r < pose.bodyCount {
            let forward = pose.orientations[r].act(SIMD3(1, 0, 0))
            let commanded = frame.flatMap { StageVelocity.commanded(command: $0.command, forward: forward) }
            overlays.updateVelocity(origin: ground, commanded: commanded, actual: velocity, terrain: scene.terrain)
        } else {
            overlays.updateVelocity(origin: nil, commanded: nil, actual: nil)
        }
        if let ground, !stage.isPaused { trail.append(ground) }
        overlays.updateTrail(trail, visible: stage.showsTrail)
        overlays.updatePush(from: pushDrag?.start, to: pushDrag?.end)
    }
}

/// The stage's VoiceOver value.
enum StageSummary {
    static func text(plan: StageScenePlan, isPaused: Bool, speed: Float, cameraMode: StageCameraMode, selected: String?) -> String {
        var parts = ["Character with \(plan.bodyCount) bodies"]
        parts.append(isPaused ? "paused" : "playing")
        parts.append(String(format: "moving at %.1f metres per second", Double(speed.isFinite ? speed : 0)))
        parts.append(cameraMode == .follow ? "camera following" : "free camera")
        if let selected { parts.append("\(selected) selected") }
        return parts.joined(separator: ", ") + "."
    }
}
