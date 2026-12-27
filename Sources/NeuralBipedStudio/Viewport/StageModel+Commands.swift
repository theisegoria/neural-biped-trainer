import simd

/// Commands the app can bind to menu items and keyboard shortcuts. Each acts on the model's camera or options; the
/// stage picks the change up on its next frame.
extension StageModel {
    enum OrbitDirection: Sendable { case left, right, up, down }

    /// Degrees turned by one orbit command.
    static let orbitStepDegrees: Float = 15

    /// Back to the default three-quarter view around the character.
    func resetCamera() {
        let mode = cameraMode
        let anchor = rootPosition.map { SIMD3($0.x, StageCamera.default.anchor.y, $0.z) } ?? StageCamera.default.anchor
        camera.reset(anchor: anchor)
        cameraMode = mode
    }

    /// The setup workspace and its review captures use the same composition.
    /// Keep the approach visible in front of the feet on non-flat courses.
    func frameSetup(course: Bool) {
        let height = frame.map { StageAxes.stage($0.centerOfMass).y } ?? StageCamera.default.anchor.y
        camera.reset(anchor: [0, height, 0])
        camera.pitch = course ? 0.31 : 0.135
        camera.yaw = course ? 1.125 * .pi : 0.75 * .pi
        camera.distance = course ? 4.8 : 3.45
        camera.panOffset.x = course ? 0.84 : 0
    }

    func setCameraMode(_ mode: StageCameraMode) { cameraMode = mode }

    func toggleFollow() { cameraMode = cameraMode == .follow ? .free : .follow }

    /// Eases to a fixed view (jumps with Reduce Motion).
    func apply(_ preset: StageCameraPreset) { camera.apply(preset, reduceMotion: reduceMotion) }

    /// Turns the camera one step.
    func orbit(_ direction: OrbitDirection) {
        let points = Self.orbitStepDegrees * .pi / 180 / StageCamera.orbitSensitivity
        switch direction {
        case .left: camera.orbit(by: SIMD2(-points, 0))
        case .right: camera.orbit(by: SIMD2(points, 0))
        case .up: camera.orbit(by: SIMD2(0, points))
        case .down: camera.orbit(by: SIMD2(0, -points))
        }
    }

    func zoomIn() { camera.zoom(by: 1 / 1.2) }
    func zoomOut() { camera.zoom(by: 1.2) }

    /// Puts the orbit point on the character and clears the pan, keeping angles and distance.
    func frameCharacter() {
        camera.panOffset = .zero
        if let r = rootPosition { camera.anchor = SIMD3(r.x, StageCamera.default.anchor.y, r.z) }
    }

    func isShowing(_ overlay: StageOverlay) -> Bool {
        switch overlay {
        case .contacts: showsContacts
        case .centerOfMass: showsCenterOfMass
        case .velocity: showsVelocity
        case .trail: showsTrail
        }
    }

    func setShowing(_ overlay: StageOverlay, _ on: Bool) {
        switch overlay {
        case .contacts: showsContacts = on
        case .centerOfMass: showsCenterOfMass = on
        case .velocity: showsVelocity = on
        case .trail: showsTrail = on
        }
    }

    func toggle(_ overlay: StageOverlay) { setShowing(overlay, !isShowing(overlay)) }

    /// Clears the body selection.
    func clearSelection() {
        guard selectedBodyName != nil else { return }
        selectedBodyName = nil
        onSelectBody?(nil)
    }
}
