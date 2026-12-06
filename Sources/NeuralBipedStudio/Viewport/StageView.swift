import NeuralBipedKit
import Observation
import SwiftUI

// The seam between the app and its 3D viewport. The app owns a `StageModel`, feeds it what a run's viewer socket or
// a recording delivers, and embeds `StageView`. The viewport code owns everything under `Viewport/` and may add to
// these two types, but the members below are what the rest of the app calls.

/// What the stage is showing. The app writes to it from the main actor; the viewport draws it.
@MainActor @Observable final class StageModel {
    /// The character's bodies and shapes. Setting it rebuilds the scene.
    var header: FrameHeader?
    /// The latest frame. The viewport interpolates between frames to display rate.
    var frame: FramePacket?
    /// Whether playback is paused (a paused stage still orbits and zooms).
    var isPaused = false

    init() {}
}

/// The 3D stage: the character, the ground, and overlays, on an always-dark backdrop.
struct StageView: View {
    var stage: StageModel

    var body: some View {
        Color.black
    }
}
