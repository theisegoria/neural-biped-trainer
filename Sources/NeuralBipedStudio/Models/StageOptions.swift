import Foundation
import Observation

/// What the stage's floating controls and the View menu set: the camera and the overlays. `apply(to:)` writes them
/// into the stage, so there is one place where the app's choices become the viewport's.
@MainActor @Observable final class StageOptions {
    enum Camera: String, CaseIterable, Identifiable, Sendable {
        /// Orbit, pan and zoom freely around a fixed point.
        case orbit
        /// Keep the character framed as it walks.
        case follow
        case side, front, top
        var id: Self { self }
        var title: String {
            switch self {
            case .orbit: String(localized: "Orbit")
            case .follow: String(localized: "Follow")
            case .side: String(localized: "Side")
            case .front: String(localized: "Front")
            case .top: String(localized: "Top")
            }
        }
        var symbol: String {
            switch self {
            case .orbit: "rotate.3d"
            case .follow: "figure.walk.motion"
            case .side: "arrow.left.and.right.square"
            case .front: "person.crop.square"
            case .top: "arrow.down.square"
            }
        }
    }

    /// The overlays the stage can draw.
    enum Overlay: String, CaseIterable, Identifiable, Sendable {
        case contacts, centerOfMass, velocity, trail
        var id: Self { self }
        var title: String {
            switch self {
            case .contacts: String(localized: "Contact Forces")
            case .centerOfMass: String(localized: "Centre of Mass")
            case .velocity: String(localized: "Velocity")
            case .trail: String(localized: "Path")
            }
        }
        var symbol: String {
            switch self {
            case .contacts: "shoeprints.fill"
            case .centerOfMass: "scope"
            case .velocity: "arrow.right"
            case .trail: "point.bottomleft.forward.to.point.topright.scurvepath"
            }
        }
        /// What the overlay shows, for the control's tooltip.
        var help: String {
            switch self {
            case .contacts: String(localized: "Contact Forces: where the feet touch the ground, and how hard")
            case .centerOfMass: String(localized: "Centre of Mass: the balance point and where it falls on the ground")
            case .velocity: String(localized: "Velocity: the commanded speed (blue) against the actual speed (yellow)")
            case .trail: String(localized: "Path: where the character has walked")
            }
        }
    }

    var camera: Camera = .follow
    var showContacts = true
    var showCenterOfMass = false
    var showVelocity = true
    var showTrail = true
    /// Incremented to ask the viewport to put the camera back to its starting framing.
    var cameraResetRequest = 0

    init() {}

    func isOn(_ overlay: Overlay) -> Bool {
        switch overlay {
        case .contacts: showContacts
        case .centerOfMass: showCenterOfMass
        case .velocity: showVelocity
        case .trail: showTrail
        }
    }

    func set(_ overlay: Overlay, _ on: Bool) {
        switch overlay {
        case .contacts: showContacts = on
        case .centerOfMass: showCenterOfMass = on
        case .velocity: showVelocity = on
        case .trail: showTrail = on
        }
    }

    func resetCamera() { cameraResetRequest += 1 }

    /// Writes the overlay choices into the stage.
    func applyOverlays(to stage: StageModel) {
        stage.showsContacts = showContacts
        stage.showsCenterOfMass = showCenterOfMass
        stage.showsVelocity = showVelocity
        stage.showsTrail = showTrail
    }

    /// Moves the stage's camera to the chosen mode or fixed view. A fixed view keeps following the character.
    func applyCamera(to stage: StageModel) {
        switch camera {
        case .orbit: stage.setCameraMode(.free)
        case .follow: stage.setCameraMode(.follow)
        case .side: stage.setCameraMode(.follow); stage.apply(.side)
        case .front: stage.setCameraMode(.follow); stage.apply(.front)
        case .top: stage.setCameraMode(.follow); stage.apply(.top)
        }
    }
}
