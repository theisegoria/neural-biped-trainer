import AppKit
import RealityKit
import SwiftUI

/// The RealityKit view of the stage, with its mouse, trackpad and keyboard handling.
///
/// Mouse: drag orbits (with inertia), Shift-drag pans, scroll or pinch zooms, double-click resets the camera, click
/// selects a body, Option-drag on a body pushes it. Trackpad: two-finger scroll orbits, Option-scroll pans.
/// Keyboard (when focused): arrows orbit, + and − zoom, F toggles follow, 0 resets.
struct StageRealityView: View {
    var stage: StageModel
    @State private var driver = StageDriver()
    @State private var updates: EventSubscription?
    @State private var input = StageScrollMonitor()
    @State private var drag: DragState?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private struct DragState {
        enum Mode { case orbit, pan, push(body: Int, start: SIMD3<Float>) }
        var mode: Mode
        var last: CGSize = .zero
    }

    var body: some View {
        GeometryReader { geo in
            RealityView { content in
                content.add(driver.scene.root)
                let driver = driver, stage = stage
                updates = content.subscribe(to: SceneEvents.Update.self) { event in
                    MainActor.assumeIsolated { driver.tick(stage, dt: event.deltaTime) }
                }
            }
            .gesture(dragGesture(size: geo.size))
            .simultaneousGesture(magnifyGesture)
            .simultaneousGesture(SpatialTapGesture(count: 2).onEnded { _ in stage.resetCamera() })
            .onContinuousHover { phase in
                if case .active = phase { input.hovering = true } else { input.hovering = false }
            }
            .onAppear {
                stage.reduceMotion = reduceMotion
                input.install { event in scroll(event, height: Float(geo.size.height)) }
            }
            .onDisappear {
                input.remove()
                updates?.cancel()
                updates = nil
            }
            .onChange(of: reduceMotion) { stage.reduceMotion = reduceMotion }
            .focusable()
            .focusEffectDisabled()
            .onKeyPress(phases: .down, action: key)
        }
    }

    // MARK: Gestures

    private func dragGesture(size: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .onChanged { value in
                if drag == nil { drag = DragState(mode: beginMode(at: value.startLocation, size: size)) }
                guard var d = drag else { return }
                let delta = SIMD2(Float(value.translation.width - d.last.width), Float(value.translation.height - d.last.height))
                d.last = value.translation
                drag = d
                switch d.mode {
                case .orbit:
                    stage.camera.orbitVelocity = .zero
                    stage.camera.orbit(by: delta)
                case .pan:
                    stage.camera.pan(by: delta, viewHeight: Float(size.height))
                case .push(_, let start):
                    let ray = stage.camera.ray(at: point(value.location), viewSize: viewSize(size))
                    if let end = stage.camera.dragPlaneHit(ray, through: start) { driver.pushDrag = (start, end) }
                }
            }
            .onEnded { value in
                defer { drag = nil; driver.pushDrag = nil }
                guard let d = drag else { return }
                let moved = hypot(value.translation.width, value.translation.height)
                switch d.mode {
                case .orbit:
                    if moved < 3 {
                        select(at: value.location, size: size)
                    } else {
                        stage.camera.release(dragVelocity: SIMD2(Float(value.velocity.width), Float(value.velocity.height)),
                                             reduceMotion: reduceMotion)
                    }
                case .pan:
                    break
                case .push(_, let start):
                    if let push = driver.pushDrag {
                        let force = StagePicking.pushForce(from: start, to: push.end)
                        if force != .zero { stage.onPush?(force) }
                    }
                }
            }
    }

    private func beginMode(at location: CGPoint, size: CGSize) -> DragState.Mode {
        let flags = NSEvent.modifierFlags
        if flags.contains(.shift) { return .pan }
        if flags.contains(.option), let plan = driver.scene.plan,
           let hit = StagePicking.pick(stage.camera.ray(at: point(location), viewSize: viewSize(size)), plan: plan, pose: driver.pose) {
            return .push(body: hit.body, start: hit.point)
        }
        return .orbit
    }

    private func select(at location: CGPoint, size: CGSize) {
        guard let plan = driver.scene.plan else { return }
        let hit = StagePicking.pick(stage.camera.ray(at: point(location), viewSize: viewSize(size)), plan: plan, pose: driver.pose)
        let name = hit.map { plan.bodyNames[$0.body] }
        // Clicking the selected body again clears the selection.
        let next = name == stage.selectedBodyName ? nil : name
        guard next != stage.selectedBodyName else { return }
        stage.selectedBodyName = next
        stage.onSelectBody?(next)
    }

    private var magnifyGesture: some Gesture {
        MagnifyGesture()
            .onChanged { value in
                let previous = magnification
                magnification = value.magnification
                stage.camera.zoom(by: Float(previous / max(value.magnification, 0.01)))
            }
            .onEnded { _ in magnification = 1 }
    }

    @State private var magnification: CGFloat = 1

    /// Returns whether the scroll event was used.
    private func scroll(_ event: NSEvent, height: Float) -> Bool {
        let d = SIMD2(Float(event.scrollingDeltaX), Float(event.scrollingDeltaY))
        guard d != .zero else { return false }
        let flags = event.modifierFlags
        if event.hasPreciseScrollingDeltas, !flags.contains(.command) {
            if flags.contains(.option) { stage.camera.pan(by: d, viewHeight: height) } else { stage.camera.orbit(by: d) }
        } else {
            stage.camera.zoom(by: exp(-d.y * (event.hasPreciseScrollingDeltas ? 0.01 : 0.08)))
        }
        return true
    }

    private func key(_ press: KeyPress) -> KeyPress.Result {
        switch press.key {
        case .leftArrow: stage.orbit(.left)
        case .rightArrow: stage.orbit(.right)
        case .upArrow: stage.orbit(.up)
        case .downArrow: stage.orbit(.down)
        case .escape:
            // Escape clears a body selection; with nothing selected it passes on (closing sheets, full screen).
            guard stage.selectedBodyName != nil else { return .ignored }
            stage.clearSelection()
        default:
            switch press.characters {
            case "+", "=": stage.zoomIn()
            case "-", "_": stage.zoomOut()
            case "f", "F": stage.toggleFollow()
            case "0": stage.resetCamera()
            default: return .ignored
            }
        }
        return .handled
    }

    private func point(_ p: CGPoint) -> SIMD2<Float> { SIMD2(Float(p.x), Float(p.y)) }
    private func viewSize(_ s: CGSize) -> SIMD2<Float> { SIMD2(Float(s.width), Float(s.height)) }
}

/// Scroll-wheel events while the pointer is over the stage (SwiftUI has no scroll gesture for a RealityView on
/// macOS). The same approach as Neural Cloth Studio's viewport.
@MainActor
final class StageScrollMonitor {
    var hovering = false
    private var monitor: Any?

    func install(_ handler: @escaping @MainActor (NSEvent) -> Bool) {
        guard monitor == nil else { return }
        monitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
            let used = MainActor.assumeIsolated { () -> Bool in
                guard let self, self.hovering else { return false }
                return handler(event)
            }
            return used ? nil : event
        }
    }

    func remove() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
    }
}
