import Foundation
import Observation

/// What the stage's floating controls set: the camera and the overlays. Plain properties the viewport reads; the app
/// never interprets them itself.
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
            case .side: "square.split.1x2"
            case .front: "person.crop.rectangle"
            case .top: "square.dashed"
            }
        }
    }

    enum Overlay: String, CaseIterable, Identifiable, Sendable {
        case contacts, centerOfMass, targetVelocity, forces, terrain
        var id: Self { self }
        var title: String {
            switch self {
            case .contacts: String(localized: "Contacts")
            case .centerOfMass: String(localized: "Centre of Mass")
            case .targetVelocity: String(localized: "Target Velocity")
            case .forces: String(localized: "Forces")
            case .terrain: String(localized: "Terrain")
            }
        }
        var symbol: String {
            switch self {
            case .contacts: "shoeprints.fill"
            case .centerOfMass: "scope"
            case .targetVelocity: "arrow.right.circle"
            case .forces: "arrow.up.and.down.and.arrow.left.and.right"
            case .terrain: "mountain.2"
            }
        }
    }

    var camera: Camera = .follow
    var showContacts = true
    var showCenterOfMass = false
    var showTargetVelocity = true
    var showForces = false
    var showTerrain = true
    /// Incremented to ask the viewport to put the camera back to its starting framing.
    var cameraResetRequest = 0

    init() {}

    func isOn(_ overlay: Overlay) -> Bool {
        switch overlay {
        case .contacts: showContacts
        case .centerOfMass: showCenterOfMass
        case .targetVelocity: showTargetVelocity
        case .forces: showForces
        case .terrain: showTerrain
        }
    }

    func set(_ overlay: Overlay, _ on: Bool) {
        switch overlay {
        case .contacts: showContacts = on
        case .centerOfMass: showCenterOfMass = on
        case .targetVelocity: showTargetVelocity = on
        case .forces: showForces = on
        case .terrain: showTerrain = on
        }
    }

    func resetCamera() { cameraResetRequest += 1 }
}
