import NeuralBipedKit
import Observation
import SwiftUI

// The seam between the app and its 3D viewport. The app owns a `StageModel`, feeds it what a run's viewer socket or
// a recording delivers, and embeds `StageView`. The viewport code owns everything under `Viewport/` and may add to
// these two types, but the members below are what the rest of the app calls.

/// What the stage is showing. The app writes to it from the main actor; the viewport draws it.
///
/// Besides the seam (`header`, `frame`, `isPaused`), it carries the viewport's options (overlays, camera mode,
/// smoothing), the selection, the push callback, and commands the app can bind to menus (see
/// `StageModel+Commands.swift`) and captures (`StageCapture.swift`).
@MainActor @Observable final class StageModel {
    /// The character's bodies and shapes. Setting it rebuilds the scene (only when it actually changes).
    var header: FrameHeader? {
        didSet {
            guard header != oldValue else { return }
            headerRevision &+= 1
            selectedBodyName = nil
            history.removeAll()
        }
    }
    /// The seeded height field the frames were simulated on (the run's rough terrain), drawn over the floor; nil
    /// for flat ground. Set it with the header: a recording's flat scenarios have none.
    var terrain: SimulationOptions.HeightField? {
        didSet { if terrain != oldValue { terrainRevision &+= 1 } }
    }
    var stairBoxes: [SimulationOptions.TerrainBox] = [] {
        didSet { if stairBoxes != oldValue { terrainRevision &+= 1 } }
    }

    private(set) var liveCourseSlot: Int?
    @ObservationIgnored private var liveLayoutSeed: UInt64?

    /// Commit the world and pose together, even if commands change while
    /// frames are waiting in the mailbox. A movie never spans two workers.
    func showLive(_ packet: FramePacket, layoutSeed: UInt64?) {
        if let slot = packet.liveCourseSlot, let seed = layoutSeed,
           slot != liveCourseSlot || seed != liveLayoutSeed {
            typealias Terrain = BipedEnvironmentConfiguration.Terrain
            guard Terrain.trainingOrder.indices.contains(slot) else { return }
            let route = Terrain.trainingOrder[slot].map { Terrain.course($0, seed: seed) }
            guard let surface = try? TerrainSurface(route) else { return }
            showSurface(surface)
            history.removeAll()
            liveCourseSlot = slot
            liveLayoutSeed = seed
        }
        frame = packet
    }

    func showSurface(_ surface: TerrainSurface?) {
        liveCourseSlot = nil
        liveLayoutSeed = nil
        terrain = surface?.field
        stairBoxes = surface?.boxes ?? []
    }

    /// The latest frame. The viewport interpolates between frames to display rate.
    var frame: FramePacket? {
        didSet {
            frameRevision &+= 1
            if (frame != nil) != hasFrame { hasFrame = frame != nil }
        }
    }
    /// Whether a frame has arrived; observed separately from `frame` so views do not redraw on every frame.
    private(set) var hasFrame = false
    var motionReading: StageMotionReading?
    /// Whether playback is paused (a paused stage still orbits and zooms).
    var isPaused = false

    // MARK: Options

    /// Contact points with upward force arrows.
    var showsContacts = true
    /// Centre of mass with its ground projection.
    var showsCenterOfMass = false
    /// Commanded and actual velocity arrows at the root.
    var showsVelocity = true
    /// Dots along the root's recent path.
    var showsTrail = true
    /// The body a human-shaped character is drawn with.
    var bodyStyle: StageBodyStyle = .mannequin
    /// A small key naming the overlays that are on.
    var showsLegend = true
    /// Interpolate between frames to display rate; off shows each frame as it arrives.
    var smoothing = true
    /// Free orbit, or follow the character's root.
    var cameraMode: StageCameraMode = .follow {
        didSet {
            // Entering follow recentres on the character, keeping the user's height offset.
            if cameraMode == .follow, oldValue != .follow { camera.panOffset.x = 0; camera.panOffset.z = 0 }
        }
    }

    // MARK: Selection and interaction

    /// The body picked by clicking it, by name; nil when nothing is selected. Highlighted on the stage.
    var selectedBodyName: String?
    /// Called with a world-space force in newtons (MuJoCo coordinates: z up) when the user Option-drags a body.
    /// The app turns it into `RunControlCommand.push(x:y:z:)`.
    @ObservationIgnored var onPush: ((SIMD3<Double>) -> Void)?
    /// Called when the selection changes by clicking.
    @ObservationIgnored var onSelectBody: ((String?) -> Void)?

    // MARK: Viewport state (written by the viewport every frame, so not observed)

    /// The orbit camera. Mutate it through the commands, or directly for custom bindings.
    @ObservationIgnored var camera = StageCamera()
    /// Mirrors the system's Reduce Motion setting; the view keeps it current.
    @ObservationIgnored var reduceMotion = false
    /// The character root's displayed position in stage coordinates, once a frame has been shown.
    @ObservationIgnored var rootPosition: SIMD3<Float>?
    /// The root's smoothed planar speed in m/s.
    @ObservationIgnored var rootSpeed: Float = 0
    /// Recent frames, for clips.
    @ObservationIgnored var history = StageFrameHistory()
    /// Increments when `header` changes.
    @ObservationIgnored private(set) var headerRevision = 0
    /// Increments when `terrain` changes.
    @ObservationIgnored private(set) var terrainRevision = 0
    /// Increments on every `frame` assignment.
    @ObservationIgnored private(set) var frameRevision = 0
    /// A new take can reuse the character, ground and even frame times.
    @ObservationIgnored private(set) var replayRevision = 0
    @ObservationIgnored private var replayEndpointRevision: Int?
    var isReplayEndpoint: Bool { replayEndpointRevision == frameRevision }

    func markReplayEndpoint() {
        replayEndpointRevision = frameRevision
    }

    func beginReplaySegment() {
        history.removeAll()
        replayRevision &+= 1
    }

    /// What the stage shows, in words, for VoiceOver: refreshed about once a second while frames arrive.
    var accessibilitySummary = "No character loaded."

    init() {}
}

/// The 3D stage: the character, the ground, and overlays, on an always-dark backdrop.
struct StageView: View {
    var stage: StageModel

    var body: some View {
        ZStack {
            StagePalette.backdrop
            if stage.header == nil {
                StagePlaceholder(title: "No Character", detail: "Start a run or open a recording to see it here.",
                                 symbol: "figure.stand")
            } else {
                StageRealityView(stage: stage)
                if !stage.hasFrame {
                    StagePlaceholder(title: "Waiting for Frames", detail: nil, symbol: nil)
                        .allowsHitTesting(false)
                }
            }
        }
        .overlay(alignment: .bottomLeading) {
            if stage.showsLegend, stage.header != nil { StageLegend(stage: stage).padding(.leading, 14).padding(.bottom, 74) }
        }
        .environment(\.colorScheme, .dark)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Stage")
        .accessibilityValue(stage.accessibilitySummary)
    }
}
