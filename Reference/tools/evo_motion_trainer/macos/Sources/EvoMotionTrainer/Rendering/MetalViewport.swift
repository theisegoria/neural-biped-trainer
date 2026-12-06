import Metal
import MetalKit
import simd
import SwiftUI

struct MetalViewport: NSViewRepresentable {
    var snapshot: VisualizerSnapshot

    func makeCoordinator() -> Renderer {
        Renderer(snapshot: snapshot)
    }

    func makeNSView(context: Context) -> MTKView {
        let view = CameraMTKView()
        view.device = MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm
        view.clearColor = MTLClearColor(red: 0.08, green: 0.09, blue: 0.1, alpha: 1)
        view.preferredFramesPerSecond = snapshot.performanceSettings.targetFPS
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        view.delegate = context.coordinator
        view.onDrag = { [weak renderer = context.coordinator, weak view] delta in
            renderer?.rotateCamera(delta: delta)
            if let view {
                view.setNeedsDisplay(view.bounds)
            }
        }
        view.onReset = { [weak renderer = context.coordinator, weak view] in
            renderer?.resetCamera()
            if let view {
                view.setNeedsDisplay(view.bounds)
            }
        }
        context.coordinator.configure(device: view.device)
        AppTelemetry.viewport.info("viewport initialized in \(snapshot.performanceSettings.visualizerMode.rawValue, privacy: .public) mode")
        return view
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        let shouldRedraw = context.coordinator.update(snapshot: snapshot)
        nsView.preferredFramesPerSecond = snapshot.performanceSettings.targetFPS
        if nsView.device == nil {
            nsView.device = MTLCreateSystemDefaultDevice()
            context.coordinator.configure(device: nsView.device)
        }
        if shouldRedraw {
            nsView.setNeedsDisplay(nsView.bounds)
        }
    }

    final class CameraMTKView: MTKView {
        var onDrag: ((SIMD2<Float>) -> Void)?
        var onReset: (() -> Void)?

        private var lastDragLocation: CGPoint?

        override var acceptsFirstResponder: Bool { true }

        override func mouseDown(with event: NSEvent) {
            window?.makeFirstResponder(self)
            lastDragLocation = convert(event.locationInWindow, from: nil)
            if event.clickCount >= 2 {
                onReset?()
            }
        }

        override func mouseDragged(with event: NSEvent) {
            handleDrag(event)
        }

        override func rightMouseDown(with event: NSEvent) {
            mouseDown(with: event)
        }

        override func rightMouseDragged(with event: NSEvent) {
            handleDrag(event)
        }

        override func otherMouseDragged(with event: NSEvent) {
            handleDrag(event)
        }

        override func mouseUp(with event: NSEvent) {
            lastDragLocation = nil
        }

        override func rightMouseUp(with event: NSEvent) {
            lastDragLocation = nil
        }

        override func otherMouseUp(with event: NSEvent) {
            lastDragLocation = nil
        }

        private func handleDrag(_ event: NSEvent) {
            let location = convert(event.locationInWindow, from: nil)
            guard let previous = lastDragLocation else {
                lastDragLocation = location
                return
            }
            lastDragLocation = location
            onDrag?(SIMD2<Float>(Float(location.x - previous.x),
                                 Float(location.y - previous.y)))
        }
    }

    final class Renderer: NSObject, MTKViewDelegate {
        struct Vertex {
            var position: SIMD2<Float>
            var color: SIMD4<Float>
        }

        struct FrameBounds {
            var centerX: Float
            var centerY: Float
            var centerZ: Float
            var centerU: Float
            var centerV: Float
            var scale: Float
            var yaw: Float
            var pitch: Float
        }

        struct RenderGeometry {
            var backgroundLines: [Vertex] = []
            var surfaceTriangles: [Vertex] = []
            var surfaceLines: [Vertex] = []
            var capsuleTriangles: [Vertex] = []
            var overlayLines: [Vertex] = []
        }

        var snapshot: VisualizerSnapshot

        private var commandQueue: MTLCommandQueue?
        private var pipelineState: MTLRenderPipelineState?
        private var backgroundLineVertexBuffer: MTLBuffer?
        private var surfaceTriangleVertexBuffer: MTLBuffer?
        private var surfaceLineVertexBuffer: MTLBuffer?
        private var capsuleTriangleVertexBuffer: MTLBuffer?
        private var overlayLineVertexBuffer: MTLBuffer?
        private var cachedRenderKey: String?
        private var cachedGeometry = RenderGeometry()
        private var segmentCategoryCache: [String: SegmentCategory] = [:]
        private var cameraYaw: Float = -0.35
        private var cameraPitch: Float = 0.36

        init(snapshot: VisualizerSnapshot) {
            self.snapshot = snapshot
        }

        func update(snapshot: VisualizerSnapshot) -> Bool {
            let previousMode = self.snapshot.performanceSettings.visualizerMode
            self.snapshot = snapshot
            if previousMode != snapshot.performanceSettings.visualizerMode {
                cachedRenderKey = nil
                AppTelemetry.viewport.info("viewport mode \(snapshot.performanceSettings.visualizerMode.rawValue, privacy: .public) fps \(snapshot.performanceSettings.targetFPS, privacy: .public)")
            }
            return cachedRenderKey != renderKey(for: snapshot)
        }

        func configure(device: MTLDevice?) {
            guard let device else { return }
            commandQueue = device.makeCommandQueue()
            pipelineState = makePipeline(device: device)
        }

        func rotateCamera(delta: SIMD2<Float>) {
            cameraYaw += delta.x * 0.010
            cameraPitch = min(0.86, max(0.05, cameraPitch - delta.y * 0.006))
            cachedRenderKey = nil
        }

        func resetCamera() {
            cameraYaw = -0.35
            cameraPitch = 0.36
            cachedRenderKey = nil
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard
                let commandQueue,
                let drawable = view.currentDrawable,
                let descriptor = view.currentRenderPassDescriptor,
                let commandBuffer = commandQueue.makeCommandBuffer(),
                let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor)
            else {
                return
            }

            if let pipelineState {
                let geometry = cachedSceneGeometry(snapshot: snapshot)
                if let device = view.device {
                    encoder.setRenderPipelineState(pipelineState)
                    encode(vertices: geometry.backgroundLines,
                           primitiveType: .line,
                           minimumCount: 2,
                           device: device,
                           encoder: encoder,
                           into: &backgroundLineVertexBuffer,
                           label: "Neural Biped viewport background lines")
                    encode(vertices: geometry.surfaceTriangles,
                           primitiveType: .triangle,
                           minimumCount: 3,
                           device: device,
                           encoder: encoder,
                           into: &surfaceTriangleVertexBuffer,
                           label: "Neural Biped viewport surface triangles")
                    encode(vertices: geometry.surfaceLines,
                           primitiveType: .line,
                           minimumCount: 2,
                           device: device,
                           encoder: encoder,
                           into: &surfaceLineVertexBuffer,
                           label: "Neural Biped viewport surface lines")
                    encode(vertices: geometry.capsuleTriangles,
                           primitiveType: .triangle,
                           minimumCount: 3,
                           device: device,
                           encoder: encoder,
                           into: &capsuleTriangleVertexBuffer,
                           label: "Neural Biped opaque capsule triangles")
                    encode(vertices: geometry.overlayLines,
                           primitiveType: .line,
                           minimumCount: 2,
                           device: device,
                           encoder: encoder,
                           into: &overlayLineVertexBuffer,
                           label: "Neural Biped viewport overlay lines")
                }
            }

            encoder.endEncoding()
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }

        private func cachedSceneGeometry(snapshot: VisualizerSnapshot) -> RenderGeometry {
            let key = renderKey(for: snapshot)
            if key == cachedRenderKey {
                return cachedGeometry
            }
            let vertices = makeSceneGeometry(snapshot: snapshot)
            cachedRenderKey = key
            cachedGeometry = vertices
            return vertices
        }

        private func renderKey(for snapshot: VisualizerSnapshot) -> String {
            let cameraKey = "cam:\(Int(cameraYaw * 1_000)):\(Int(cameraPitch * 1_000))"
            let modeKey = "\(snapshot.performanceSettings.visualizerMode.rawValue):\(snapshot.performanceSettings.contactDetail.rawValue):\(snapshot.frameIsStale):\(cameraKey)"
            if let frameIdentity = snapshot.frameIdentity {
                return "\(modeKey):\(frameIdentity)"
            }
            if let frame = snapshot.liveFrame {
                return "\(modeKey):live:\(frame.timestep):\(frame.simulationTime)"
            }
            return "\(modeKey):mock:\(snapshot.mode.rawValue):\(Int(snapshot.progress * 1_000)):\(Int(snapshot.commandedSpeed * 100)):\(Int(snapshot.crouchAmount * 100))"
        }

        private func makePipeline(device: MTLDevice) -> MTLRenderPipelineState? {
            let shaderSource = """
            #include <metal_stdlib>
            using namespace metal;

            struct VertexIn {
                float2 position;
                float4 color;
            };

            struct VertexOut {
                float4 position [[position]];
                float4 color;
            };

            vertex VertexOut vertex_main(const device VertexIn *vertices [[buffer(0)]],
                                         uint vertexID [[vertex_id]]) {
                VertexIn input = vertices[vertexID];
                VertexOut output;
                output.position = float4(input.position, 0.0, 1.0);
                output.color = input.color;
                return output;
            }

            fragment float4 fragment_main(VertexOut input [[stage_in]]) {
                return input.color;
            }
            """

            do {
                let library = try device.makeLibrary(source: shaderSource, options: nil)
                let descriptor = MTLRenderPipelineDescriptor()
                descriptor.vertexFunction = library.makeFunction(name: "vertex_main")
                descriptor.fragmentFunction = library.makeFunction(name: "fragment_main")
                descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
                descriptor.colorAttachments[0].isBlendingEnabled = true
                descriptor.colorAttachments[0].rgbBlendOperation = .add
                descriptor.colorAttachments[0].alphaBlendOperation = .add
                descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
                descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
                descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
                descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
                return try device.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                assertionFailure("Failed to build Neural Biped viewport pipeline: \(error)")
                return nil
            }
        }

        private func upload(vertices: [Vertex],
                            device: MTLDevice,
                            into buffer: inout MTLBuffer?,
                            label: String) -> MTLBuffer? {
            let byteCount = MemoryLayout<Vertex>.stride * vertices.count
            guard byteCount > 0 else { return nil }

            if buffer == nil || (buffer?.length ?? 0) < byteCount {
                buffer = device.makeBuffer(length: byteCount, options: [.storageModeShared])
                buffer?.label = label
            }

            guard let vertexBuffer = buffer else { return nil }
            vertices.withUnsafeBytes { sourceBytes in
                if let sourceAddress = sourceBytes.baseAddress {
                    vertexBuffer.contents().copyMemory(from: sourceAddress, byteCount: sourceBytes.count)
                }
            }
            return vertexBuffer
        }

        private func encode(vertices: [Vertex],
                            primitiveType: MTLPrimitiveType,
                            minimumCount: Int,
                            device: MTLDevice,
                            encoder: MTLRenderCommandEncoder,
                            into buffer: inout MTLBuffer?,
                            label: String) {
            guard vertices.count >= minimumCount,
                  let vertexBuffer = upload(vertices: vertices,
                                            device: device,
                                            into: &buffer,
                                            label: label)
            else {
                return
            }
            encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
            encoder.drawPrimitives(type: primitiveType,
                                   vertexStart: 0,
                                   vertexCount: vertices.count)
        }

        private func makeSceneGeometry(snapshot: VisualizerSnapshot) -> RenderGeometry {
            var geometry = RenderGeometry()
            geometry.backgroundLines.reserveCapacity(64)
            geometry.surfaceLines.reserveCapacity(snapshot.performanceSettings.visualizerMode == .portable ? 128 : 384)
            geometry.overlayLines.reserveCapacity(snapshot.performanceSettings.visualizerMode == .portable ? 512 : 1_024)
            geometry.surfaceTriangles.reserveCapacity(snapshot.performanceSettings.visualizerMode == .portable ? 192 : 768)
            geometry.capsuleTriangles.reserveCapacity(snapshot.performanceSettings.visualizerMode == .portable ? 768 : 2_048)

            let gridColor = terrainColor(snapshot.terrain)
            for i in -6...6 {
                let t = Float(i) / 6.0
                addLine(from: SIMD2<Float>(-0.95, t * 0.72),
                        to: SIMD2<Float>(0.95, t * 0.72),
                        color: gridColor,
                        into: &geometry.backgroundLines)
                addLine(from: SIMD2<Float>(t * 0.95, -0.72),
                        to: SIMD2<Float>(t * 0.95, 0.72),
                        color: gridColor,
                        into: &geometry.backgroundLines)
            }

            if let liveFrame = snapshot.liveFrame {
                addLiveFrameGeometry(liveFrame,
                                     snapshot: snapshot,
                                     surfaceTriangles: &geometry.surfaceTriangles,
                                     surfaceLines: &geometry.surfaceLines,
                                     capsuleTriangles: &geometry.capsuleTriangles,
                                     overlayLines: &geometry.overlayLines)
                return geometry
            }

            let gaitPhase = Float(snapshot.progress.truncatingRemainder(dividingBy: 1.0))
            let speedScale = Float(max(0.1, min(1.0, snapshot.commandedSpeed / 3.4)))
            let sway = sin(gaitPhase * .pi * 2.0) * (0.035 + speedScale * 0.065)
            let crouch = Float(-0.18 * max(0.0, min(1.0, snapshot.crouchAmount)))
                + (snapshot.mode == .recovery ? Float(-0.08 * max(0.0, min(1.0, snapshot.recoveryBias))) : 0.0)
            let pelvis = SIMD2<Float>(0.0 + sway * 0.25, 0.03 + crouch)
            let chest = SIMD2<Float>(0.02 + sway * 0.1, 0.36 + crouch)
            let head = SIMD2<Float>(0.02 + sway * 0.08, 0.52 + crouch)
            let leftHip = pelvis + SIMD2<Float>(-0.1, -0.04)
            let rightHip = pelvis + SIMD2<Float>(0.1, -0.04)
            let leftKnee = SIMD2<Float>(-0.18 - sway, -0.26 + crouch)
            let rightKnee = SIMD2<Float>(0.18 + sway, -0.26 + crouch)
            let leftFoot = SIMD2<Float>(-0.28 + sway, -0.58)
            let rightFoot = SIMD2<Float>(0.28 - sway, -0.58)
            let leftShoulder = chest + SIMD2<Float>(-0.16, -0.03)
            let rightShoulder = chest + SIMD2<Float>(0.16, -0.03)

            let bodyColor = SIMD4<Float>(0.76, 0.88, 1.0, 1.0)
            let jointColor = SIMD4<Float>(1.0, 0.96, 0.64, 1.0)
            let footColor = SIMD4<Float>(0.32, 0.95, 0.72, 1.0)

            for segment in [
                (pelvis, chest), (chest, head),
                (pelvis, leftHip), (pelvis, rightHip),
                (leftHip, leftKnee), (leftKnee, leftFoot),
                (rightHip, rightKnee), (rightKnee, rightFoot),
                (leftShoulder, rightShoulder),
                (leftShoulder, SIMD2<Float>(-0.34, 0.12 + crouch)),
                (rightShoulder, SIMD2<Float>(0.36, 0.16 + crouch))
            ] {
                addCapsule(from: segment.0,
                           to: segment.1,
                           radius: 0.026,
                           baseColor: bodyColor,
                           into: &geometry.capsuleTriangles)
                addCapsuleOutline(from: segment.0,
                                  to: segment.1,
                                  radius: 0.028,
                                  color: outlineColor(for: bodyColor),
                                  into: &geometry.overlayLines)
            }

            for joint in [pelvis, chest, head, leftHip, rightHip, leftKnee, rightKnee] {
                addCross(center: joint, radius: 0.018, color: jointColor, into: &geometry.overlayLines)
            }
            addCross(center: leftFoot, radius: 0.026, color: footColor, into: &geometry.overlayLines)
            addCross(center: rightFoot, radius: 0.026, color: footColor, into: &geometry.overlayLines)

            let com = pelvis + SIMD2<Float>(0.0, 0.1)
            addDiamond(center: com, radius: 0.038, color: SIMD4<Float>(1.0, 0.52, 0.36, 1.0), into: &geometry.overlayLines)

            let rewardScale = Float(max(0.2, min(1.0, snapshot.rewardBalance)))
            let desiredTip = SIMD2<Float>(-0.74 + rewardScale * (0.22 + speedScale * 0.34), 0.62)
            addArrow(from: SIMD2<Float>(-0.74, 0.62),
                     to: desiredTip,
                     color: SIMD4<Float>(0.35, 0.78, 1.0, 1.0),
                     into: &geometry.overlayLines)

            if snapshot.randomizationEnabled {
                let supportY: Float = -0.68
                addQuad(SIMD2<Float>(-0.40, supportY + 0.035),
                        SIMD2<Float>(0.40, supportY + 0.035),
                        SIMD2<Float>(0.48, supportY - 0.055),
                        SIMD2<Float>(-0.48, supportY - 0.055),
                        topColor: SIMD4<Float>(0.34, 0.46, 0.36, 1.0),
                        bottomColor: SIMD4<Float>(0.17, 0.24, 0.19, 1.0),
                        into: &geometry.surfaceTriangles)
                addEllipse(center: SIMD2<Float>(0.0, supportY + 0.035),
                           radius: SIMD2<Float>(0.34, 0.035),
                           color: SIMD4<Float>(0.0, 0.0, 0.0, 0.24),
                           into: &geometry.surfaceTriangles)
                addLine(from: SIMD2<Float>(-0.34, supportY),
                        to: SIMD2<Float>(0.34, supportY),
                        color: SIMD4<Float>(0.9, 0.9, 0.9, 0.75),
                        into: &geometry.surfaceLines)
            }

            if snapshot.impulseFlash > 0.0 {
                addArrow(from: SIMD2<Float>(0.72, -0.24),
                         to: SIMD2<Float>(0.34, 0.04),
                         color: SIMD4<Float>(1.0, 0.34, 0.28, 1.0),
                         into: &geometry.overlayLines)
            }

            return geometry
        }

        private func addLiveFrameGeometry(_ frame: LiveMotionFrame,
                                          snapshot: VisualizerSnapshot,
                                          surfaceTriangles: inout [Vertex],
                                          surfaceLines: inout [Vertex],
                                          capsuleTriangles: inout [Vertex],
                                          overlayLines: inout [Vertex]) {
            var positionsByName: [String: SIMD3<Float>] = [:]
            positionsByName.reserveCapacity(frame.bodyTransforms.count)
            for body in frame.bodyTransforms {
                guard let position = vector3(body.position), positionsByName[body.name] == nil else { continue }
                positionsByName[body.name] = position
            }
            guard !positionsByName.isEmpty else { return }
            let bodyPositions = Array(positionsByName.values)
            let bounds = frameBounds(positions: bodyPositions, centerOfMass: vector3(frame.centerOfMass))
            let support = liveSupportSurface(frame: frame, bodyPositions: bodyPositions, bounds: bounds)
            addLiveSupportSurface(support, terrainProfile: frame.terrainProfile, into: &surfaceTriangles, lines: &surfaceLines)
            addLiveTerrainGrid(frame.terrainGrid,
                               anchorX: support.anchorX,
                               anchorY: support.anchorY,
                               groundZ: support.groundZ,
                               bounds: bounds,
                               into: &surfaceTriangles,
                               lines: &surfaceLines)
            addSupportShadow(support, into: &surfaceTriangles)

            let bodyColor = SIMD4<Float>(0.76, 0.88, 1.0, 1.0)
            let limbColor = SIMD4<Float>(0.60, 0.78, 1.0, 1.0)
            let handColor = SIMD4<Float>(0.98, 0.72, 0.42, 1.0)
            let footColor = SIMD4<Float>(0.32, 0.95, 0.72, 1.0)
            let jointColor = SIMD4<Float>(1.0, 0.96, 0.64, 1.0)

            for segment in frame.bodySegments {
                guard
                    let parent = positionsByName[segment.parent],
                    let child = positionsByName[segment.child]
                else { continue }
                let parentCategory = segmentCategory(name: segment.parent)
                let category = segmentCategory(name: segment.child)
                if category == .fineDetail || parentCategory == .fineDetail {
                    if snapshot.performanceSettings.visualizerMode == .highDetail {
                        addLine(from: project(parent, bounds: bounds),
                                to: project(child, bounds: bounds),
                                color: SIMD4<Float>(1.0, 0.78, 0.48, 0.38),
                                into: &overlayLines)
                    }
                    continue
                }
                let color = segmentColor(category: category,
                                         body: bodyColor,
                                         limb: limbColor,
                                         hand: handColor,
                                         foot: footColor)
                let start = project(parent, bounds: bounds)
                let end = project(child, bounds: bounds)
                let screenRadius = capsuleRadius(category: category, bounds: bounds)
                addLitCapsule(from: parent,
                              to: child,
                              bounds: bounds,
                              screenRadius: screenRadius,
                              baseColor: color,
                              into: &capsuleTriangles)
                addCapsuleOutline(from: start,
                                  to: end,
                                  radius: screenRadius * 1.08,
                                  color: outlineColor(for: color),
                                  into: &overlayLines)
            }

            for (name, position) in positionsByName {
                if snapshot.performanceSettings.visualizerMode == .portable,
                   segmentCategory(name: name) == .fineDetail {
                    continue
                }
                let radius: Float = name == "pelvis" || name == "head" ? 0.018 : 0.010
                addCross(center: project(position, bounds: bounds),
                         radius: radius,
                         color: segmentColor(category: segmentCategory(name: name), body: jointColor, limb: jointColor, hand: handColor, foot: footColor),
                         into: &overlayLines)
            }

            let contacts: ArraySlice<MotionContactPoint>
            if snapshot.performanceSettings.contactDetail == .capped {
                contacts = frame.contactPoints.prefix(24)
            } else {
                contacts = frame.contactPoints[...]
            }
            for contact in contacts {
                guard let position = vector3(contact.position) else { continue }
                addCross(center: project(position, bounds: bounds),
                         radius: 0.024,
                         color: SIMD4<Float>(0.25, 1.0, 0.55, 1.0),
                         into: &overlayLines)
                if snapshot.performanceSettings.visualizerMode == .highDetail,
                   let normal = vector3(contact.normal) {
                    let start = project(position, bounds: bounds)
                    let end = project(position + normal * 0.18, bounds: bounds)
                    addLine(from: start, to: end, color: SIMD4<Float>(0.55, 1.0, 0.70, 0.85), into: &overlayLines)
                }
            }

            if let com = vector3(frame.centerOfMass) {
                addDiamond(center: project(com, bounds: bounds),
                           radius: 0.036,
                           color: SIMD4<Float>(1.0, 0.52, 0.36, 1.0),
                           into: &overlayLines)

                if let desiredVelocity = vector3(frame.desiredVelocity), simd_length(desiredVelocity) > 0.001 {
                    let start = project(com, bounds: bounds)
                    let end = project(com + desiredVelocity * 0.35, bounds: bounds)
                        addArrow(from: start,
                                 to: end,
                                 color: SIMD4<Float>(0.35, 0.78, 1.0, 1.0),
                                 into: &overlayLines)
                }

                if let impulse = vector3(frame.impulseVector), simd_length(impulse) > 0.001 {
                    let start = project(com, bounds: bounds)
                    let end = project(com + simd_normalize(impulse) * 0.45, bounds: bounds)
                        addArrow(from: start,
                                 to: end,
                                 color: SIMD4<Float>(1.0, 0.34, 0.28, 1.0),
                                 into: &overlayLines)
                }
            }
        }

        private struct SupportSurface {
            var left: Float
            var right: Float
            var front: Float
            var back: Float
            var groundZ: Float
            var anchorX: Float
            var anchorY: Float
            var bounds: FrameBounds
        }

        private func liveSupportSurface(frame: LiveMotionFrame,
                                        bodyPositions: [SIMD3<Float>],
                                        bounds: FrameBounds) -> SupportSurface {
            let contactHeights = frame.contactPoints.compactMap { vector3($0.position)?.z }
            let gridHeights = frame.terrainGrid.compactMap { row -> Float? in
                guard row.count >= 3 else { return nil }
                return Float(row[2])
            }
            let groundZ = contactHeights.min() ?? gridHeights.min() ?? 0.0
            let bodyMinX = bodyPositions.map { $0.x }.min() ?? bounds.centerX - 0.7
            let bodyMaxX = bodyPositions.map { $0.x }.max() ?? bounds.centerX + 0.7
            let bodyMinY = bodyPositions.map { $0.y }.min() ?? bounds.centerY - 0.5
            let bodyMaxY = bodyPositions.map { $0.y }.max() ?? bounds.centerY + 0.5
            let contactMinX = frame.contactPoints.compactMap { vector3($0.position)?.x }.min()
            let contactMaxX = frame.contactPoints.compactMap { vector3($0.position)?.x }.max()
            let contactMinY = frame.contactPoints.compactMap { vector3($0.position)?.y }.min()
            let contactMaxY = frame.contactPoints.compactMap { vector3($0.position)?.y }.max()
            let left = min(bodyMinX, contactMinX ?? bodyMinX) - 0.48
            let right = max(bodyMaxX, contactMaxX ?? bodyMaxX) + 0.48
            let front = min(bodyMinY, contactMinY ?? bodyMinY) - 0.42
            let back = max(bodyMaxY, contactMaxY ?? bodyMaxY) + 0.42
            let anchorX = vector3(frame.centerOfMass)?.x ?? (left + right) * 0.5
            let anchorY = vector3(frame.centerOfMass)?.y ?? (front + back) * 0.5
            return SupportSurface(left: left,
                                  right: right,
                                  front: front,
                                  back: back,
                                  groundZ: groundZ,
                                  anchorX: anchorX,
                                  anchorY: anchorY,
                                  bounds: bounds)
        }

        private func addLiveSupportSurface(_ support: SupportSurface,
                                           terrainProfile: String?,
                                           into triangles: inout [Vertex],
                                           lines: inout [Vertex]) {
            let nearLeftWorld = SIMD3<Float>(support.left, support.front, support.groundZ)
            let nearRightWorld = SIMD3<Float>(support.right, support.front, support.groundZ)
            let farRightWorld = SIMD3<Float>(support.right, support.back, support.groundZ)
            let farLeftWorld = SIMD3<Float>(support.left, support.back, support.groundZ)
            let nearLeft = project(nearLeftWorld, bounds: support.bounds)
            let nearRight = project(nearRightWorld, bounds: support.bounds)
            let farRight = project(farRightWorld, bounds: support.bounds)
            let farLeft = project(farLeftWorld, bounds: support.bounds)
            let color = terrainSurfaceColor(terrainProfile)
            addLitQuad(farLeftWorld,
                       farRightWorld,
                       nearRightWorld,
                       nearLeftWorld,
                       bounds: support.bounds,
                       baseColor: color,
                       into: &triangles)
            let edgeColor = litMaterialColor(color,
                                             normal: SIMD3<Float>(0, 0, 1),
                                             material: .terrain,
                                             bounds: support.bounds,
                                             heightBias: 0.18)
            addLine(from: farLeft, to: farRight, color: edgeColor, into: &lines)
            addLine(from: farRight, to: nearRight, color: edgeColor, into: &lines)
            addLine(from: nearRight, to: nearLeft, color: edgeColor, into: &lines)
            addLine(from: nearLeft, to: farLeft, color: edgeColor, into: &lines)
        }

        private func addSupportShadow(_ support: SupportSurface,
                                      into triangles: inout [Vertex]) {
            let center = project(SIMD3<Float>(support.anchorX, support.anchorY, support.groundZ), bounds: support.bounds)
            let projectedLeft = project(SIMD3<Float>(support.left, support.anchorY, support.groundZ), bounds: support.bounds)
            let projectedRight = project(SIMD3<Float>(support.right, support.anchorY, support.groundZ), bounds: support.bounds)
            let projectedWidth = simd_length(projectedRight - projectedLeft)
            addEllipse(center: center + SIMD2<Float>(0.0, 0.018),
                       radius: SIMD2<Float>(min(0.42, max(0.16, projectedWidth * 0.28)), 0.035),
                       color: SIMD4<Float>(0.0, 0.0, 0.0, 0.28),
                       into: &triangles)
        }

        private func addLiveTerrainGrid(_ samples: [[Double]],
                                        anchorX: Float,
                                        anchorY: Float,
                                        groundZ: Float,
                                        bounds: FrameBounds,
                                        into triangles: inout [Vertex],
                                        lines: inout [Vertex]) {
            guard samples.count >= 9 else { return }
            let points = samples.compactMap { row -> (point: SIMD2<Float>, height: Float)? in
                guard row.count >= 3 else { return nil }
                let lateral = Float(row[1])
                let height = Float(row[2])
                let worldZ = height.isFinite ? height : groundZ
                let point = project(SIMD3<Float>(anchorX + Float(row[0]), anchorY + lateral, worldZ), bounds: bounds)
                return (point, height)
            }
            guard points.count >= 9 else { return }
            let low = points.map { $0.height }.min() ?? 0.0
            let high = points.map { $0.height }.max() ?? 0.0
            let roughness = min(1.0, max(0.0, (high - low) * 4.0))
            let base = SIMD4<Float>(0.30 + roughness * 0.16, 0.48 + roughness * 0.12, 0.31, 1.0)

            for row in 0..<2 {
                for col in 0..<2 {
                    guard
                        let a = terrainPoint(samples[row * 3 + col], anchorX: anchorX, anchorY: anchorY, groundZ: groundZ),
                        let b = terrainPoint(samples[row * 3 + col + 1], anchorX: anchorX, anchorY: anchorY, groundZ: groundZ),
                        let c = terrainPoint(samples[(row + 1) * 3 + col + 1], anchorX: anchorX, anchorY: anchorY, groundZ: groundZ),
                        let d = terrainPoint(samples[(row + 1) * 3 + col], anchorX: anchorX, anchorY: anchorY, groundZ: groundZ)
                    else { continue }
                    addLitQuad(a,
                               b,
                               c,
                               d,
                               bounds: bounds,
                               baseColor: base,
                               into: &triangles)
                }
            }
            let lineColor = litMaterialColor(base,
                                             normal: SIMD3<Float>(0, 0, 1),
                                             material: .terrain,
                                             bounds: bounds,
                                             heightBias: 0.18)
            for row in 0..<3 {
                for col in 0..<2 {
                    addLine(from: points[row * 3 + col].point,
                            to: points[row * 3 + col + 1].point,
                            color: lineColor,
                            into: &lines)
                }
            }
            for col in 0..<3 {
                for row in 0..<2 {
                    addLine(from: points[row * 3 + col].point,
                            to: points[(row + 1) * 3 + col].point,
                            color: lineColor,
                            into: &lines)
                }
            }
        }

        private func terrainPoint(_ row: [Double],
                                  anchorX: Float,
                                  anchorY: Float,
                                  groundZ: Float) -> SIMD3<Float>? {
            guard row.count >= 3 else { return nil }
            let height = Float(row[2])
            let z = height.isFinite ? height : groundZ
            return SIMD3<Float>(anchorX + Float(row[0]), anchorY + Float(row[1]), z)
        }

        private enum SegmentCategory {
            case body
            case limb
            case hand
            case foot
            case fineDetail
        }

        private func segmentCategory(name: String) -> SegmentCategory {
            if let category = segmentCategoryCache[name] {
                return category
            }
            let lower = name.lowercased()
            let category: SegmentCategory
            if lower.contains("finger") ||
                lower.contains("thumb") ||
                lower.contains("index") ||
                lower.contains("middle") ||
                lower.contains("ring") ||
                lower.contains("little") {
                category = .fineDetail
            } else if lower.contains("foot") || lower.contains("toe") {
                category = .foot
            } else if lower.contains("hand") || lower.contains("wrist") {
                category = .hand
            } else if lower.contains("leg") ||
                        lower.contains("arm") ||
                        lower.contains("thigh") ||
                        lower.contains("shin") ||
                        lower.contains("forearm") {
                category = .limb
            } else {
                category = .body
            }
            segmentCategoryCache[name] = category
            return category
        }

        private func segmentColor(category: SegmentCategory,
                                  body: SIMD4<Float>,
                                  limb: SIMD4<Float>,
                                  hand: SIMD4<Float>,
                                  foot: SIMD4<Float>) -> SIMD4<Float> {
            switch category {
            case .foot:
                return foot
            case .hand, .fineDetail:
                return hand
            case .limb:
                return limb
            case .body:
                return body
            }
        }

        private func frameBounds(positions: [SIMD3<Float>], centerOfMass: SIMD3<Float>?) -> FrameBounds {
            var minX = Float.greatestFiniteMagnitude
            var maxX = -Float.greatestFiniteMagnitude
            var minY = Float.greatestFiniteMagnitude
            var maxY = -Float.greatestFiniteMagnitude
            var minZ = Float.greatestFiniteMagnitude
            var maxZ = -Float.greatestFiniteMagnitude
            var minU = Float.greatestFiniteMagnitude
            var maxU = -Float.greatestFiniteMagnitude
            var minV = Float.greatestFiniteMagnitude
            var maxV = -Float.greatestFiniteMagnitude
            var allPositions = positions
            if let centerOfMass {
                allPositions.append(centerOfMass)
            }
            for position in allPositions {
                minX = min(minX, position.x)
                maxX = max(maxX, position.x)
                minY = min(minY, position.y)
                maxY = max(maxY, position.y)
                minZ = min(minZ, position.z)
                maxZ = max(maxZ, position.z)
                let plane = cameraPlane(position, yaw: cameraYaw, pitch: cameraPitch)
                minU = min(minU, plane.x)
                maxU = max(maxU, plane.x)
                minV = min(minV, plane.y)
                maxV = max(maxV, plane.y)
            }
            let width = max(0.9, maxU - minU)
            let height = max(1.6, maxV - minV)
            let scale = min(1.55 / width, 1.35 / height)
            return FrameBounds(centerX: (minX + maxX) * 0.5,
                               centerY: (minY + maxY) * 0.5,
                               centerZ: (minZ + maxZ) * 0.5,
                               centerU: (minU + maxU) * 0.5,
                               centerV: (minV + maxV) * 0.5,
                               scale: scale,
                               yaw: cameraYaw,
                               pitch: cameraPitch)
        }

        private func project(_ position: SIMD3<Float>, bounds: FrameBounds) -> SIMD2<Float> {
            let plane = cameraPlane(position, yaw: bounds.yaw, pitch: bounds.pitch)
            return SIMD2<Float>(
                (plane.x - bounds.centerU) * bounds.scale,
                (plane.y - bounds.centerV) * bounds.scale
            )
        }

        private func cameraPlane(_ position: SIMD3<Float>, yaw: Float, pitch: Float) -> SIMD2<Float> {
            let yawCos = cos(yaw)
            let yawSin = sin(yaw)
            let horizontal = position.x * yawCos + position.y * yawSin
            let depth = -position.x * yawSin + position.y * yawCos
            let vertical = position.z - depth * sin(pitch) * 0.46
            return SIMD2<Float>(horizontal, vertical)
        }

        private func screenBasis(yaw: Float, pitch: Float) -> (right: SIMD3<Float>, up: SIMD3<Float>, view: SIMD3<Float>) {
            let yawCos = cos(yaw)
            let yawSin = sin(yaw)
            let depthTilt = sin(pitch) * 0.46
            let right = safeNormalize(SIMD3<Float>(yawCos, yawSin, 0), fallback: SIMD3<Float>(1, 0, 0))
            let up = safeNormalize(SIMD3<Float>(yawSin * depthTilt, -yawCos * depthTilt, 1), fallback: SIMD3<Float>(0, 0, 1))
            let view = safeNormalize(simd_cross(right, up), fallback: SIMD3<Float>(0, -1, 0))
            return (right, up, view)
        }

        private func capsuleWorldNormal(screenNormal: SIMD2<Float>,
                                        tangent: SIMD3<Float>,
                                        bounds: FrameBounds) -> SIMD3<Float> {
            let basis = screenBasis(yaw: bounds.yaw, pitch: bounds.pitch)
            let raw = basis.right * screenNormal.x + basis.up * screenNormal.y
            let rejected = raw - tangent * simd_dot(raw, tangent)
            var normal = safeNormalize(rejected, fallback: simd_cross(tangent, basis.view))
            if simd_dot(normal, basis.view) < 0 {
                normal = -normal
            }
            return normal
        }

        private func safeNormalize(_ value: SIMD3<Float>, fallback: SIMD3<Float>) -> SIMD3<Float> {
            let lengthSquared = simd_length_squared(value)
            guard lengthSquared.isFinite && lengthSquared > 0.000001 else {
                let fallbackLength = simd_length_squared(fallback)
                if fallbackLength.isFinite && fallbackLength > 0.000001 {
                    return fallback / sqrt(fallbackLength)
                }
                return SIMD3<Float>(0, 0, 1)
            }
            return value / sqrt(lengthSquared)
        }

        private func vector3(_ values: [Double]) -> SIMD3<Float>? {
            guard values.count >= 3 else { return nil }
            return SIMD3<Float>(Float(values[0]), Float(values[1]), Float(values[2]))
        }

        private func terrainColor(_ terrain: TerrainProfile) -> SIMD4<Float> {
            switch terrain {
            case .flat:
                SIMD4<Float>(0.24, 0.34, 0.38, 1.0)
            case .slopes:
                SIMD4<Float>(0.32, 0.38, 0.28, 1.0)
            case .rubble:
                SIMD4<Float>(0.42, 0.34, 0.32, 1.0)
            case .outdoorMixed:
                SIMD4<Float>(0.28, 0.42, 0.30, 1.0)
            case .obstacleCourse:
                SIMD4<Float>(0.3, 0.3, 0.44, 1.0)
            }
        }

        private func terrainSurfaceColor(_ profile: String?) -> SIMD4<Float> {
            let normalizedProfile = profile?.lowercased() == "ar" + "ena" ? "obstacle_course" : profile?.lowercased()
            switch normalizedProfile {
            case "flat":
                return SIMD4<Float>(0.25, 0.38, 0.39, 1.0)
            case "slopes":
                return SIMD4<Float>(0.34, 0.42, 0.27, 1.0)
            case "rubble":
                return SIMD4<Float>(0.43, 0.34, 0.29, 1.0)
            case "obstacle_course":
                return SIMD4<Float>(0.30, 0.31, 0.46, 1.0)
            default:
                return SIMD4<Float>(0.31, 0.46, 0.31, 1.0)
            }
        }

        private func capsuleRadius(category: SegmentCategory, bounds: FrameBounds) -> Float {
            let worldRadius: Float
            switch category {
            case .body:
                worldRadius = 0.070
            case .limb:
                worldRadius = 0.045
            case .foot:
                worldRadius = 0.034
            case .hand:
                worldRadius = 0.026
            case .fineDetail:
                worldRadius = 0.014
            }
            return min(0.065, max(0.006, worldRadius * bounds.scale))
        }

        private func brighten(_ color: SIMD4<Float>, by amount: Float) -> SIMD4<Float> {
            SIMD4<Float>(
                min(1.0, max(0.0, color.x * amount)),
                min(1.0, max(0.0, color.y * amount)),
                min(1.0, max(0.0, color.z * amount)),
                color.w
            )
        }

        private func opaque(_ color: SIMD4<Float>) -> SIMD4<Float> {
            SIMD4<Float>(color.x, color.y, color.z, 1.0)
        }

        private func outlineColor(for color: SIMD4<Float>) -> SIMD4<Float> {
            SIMD4<Float>(
                max(0.0, color.x * 0.14),
                max(0.0, color.y * 0.16),
                max(0.0, color.z * 0.20),
                min(1.0, max(0.62, color.w))
            )
        }

        private enum LitMaterial {
            case capsule
            case terrain
        }

        private func shadedColor(_ baseColor: SIMD4<Float>, normal: SIMD2<Float>) -> SIMD4<Float> {
            let light = simd_normalize(SIMD2<Float>(-0.45, 0.89))
            let sideLight = max(0.0, simd_dot(normal, light))
            let topLight = max(0.0, normal.y) * 0.10
            return opaque(brighten(baseColor, by: 0.58 + sideLight * 0.36 + topLight))
        }

        private func litMaterialColor(_ baseColor: SIMD4<Float>,
                                      normal: SIMD3<Float>,
                                      material: LitMaterial,
                                      bounds: FrameBounds,
                                      heightBias: Float = 0.0) -> SIMD4<Float> {
            let n = safeNormalize(normal, fallback: SIMD3<Float>(0, 0, 1))
            let keyDirection = safeNormalize(SIMD3<Float>(-0.46, -0.35, 0.82), fallback: SIMD3<Float>(0, 0, 1))
            let fillDirection = safeNormalize(SIMD3<Float>(0.66, 0.24, 0.42), fallback: SIMD3<Float>(1, 0, 0))
            let basis = screenBasis(yaw: bounds.yaw, pitch: bounds.pitch)
            let key = max(0.0, simd_dot(n, keyDirection))
            let fill = max(0.0, simd_dot(n, fillDirection))
            let sky = max(0.0, n.z)
            let groundBounce = max(0.0, -n.z)
            let viewFacing = max(0.0, simd_dot(n, basis.view))
            let rim = pow(max(0.0, 1.0 - viewFacing), 2.0)

            let ambient: Float
            let keyWeight: Float
            let fillWeight: Float
            let rimWeight: Float
            switch material {
            case .capsule:
                ambient = 0.34
                keyWeight = 0.58
                fillWeight = 0.14
                rimWeight = 0.12
            case .terrain:
                ambient = 0.42
                keyWeight = 0.46
                fillWeight = 0.10
                rimWeight = 0.02
            }

            let exposure = ambient +
                key * keyWeight +
                fill * fillWeight +
                sky * 0.10 +
                groundBounce * 0.04 +
                rim * rimWeight +
                heightBias
            return opaque(brighten(baseColor, by: min(1.38, max(0.28, exposure))))
        }

        private func addLitQuad(_ a: SIMD3<Float>,
                                _ b: SIMD3<Float>,
                                _ c: SIMD3<Float>,
                                _ d: SIMD3<Float>,
                                bounds: FrameBounds,
                                baseColor: SIMD4<Float>,
                                into vertices: inout [Vertex]) {
            var normal = safeNormalize(simd_cross(b - a, c - a), fallback: SIMD3<Float>(0, 0, 1))
            if normal.z < 0 {
                normal = -normal
            }
            let heightRange = max(0.001, max(max(a.z, b.z), max(c.z, d.z)) - min(min(a.z, b.z), min(c.z, d.z)))
            func heightBias(_ p: SIMD3<Float>) -> Float {
                ((p.z - min(min(a.z, b.z), min(c.z, d.z))) / heightRange) * 0.08
            }
            vertices.append(Vertex(position: project(a, bounds: bounds), color: litMaterialColor(baseColor, normal: normal, material: .terrain, bounds: bounds, heightBias: heightBias(a))))
            vertices.append(Vertex(position: project(b, bounds: bounds), color: litMaterialColor(baseColor, normal: normal, material: .terrain, bounds: bounds, heightBias: heightBias(b))))
            vertices.append(Vertex(position: project(c, bounds: bounds), color: litMaterialColor(baseColor, normal: normal, material: .terrain, bounds: bounds, heightBias: heightBias(c))))
            vertices.append(Vertex(position: project(a, bounds: bounds), color: litMaterialColor(baseColor, normal: normal, material: .terrain, bounds: bounds, heightBias: heightBias(a))))
            vertices.append(Vertex(position: project(c, bounds: bounds), color: litMaterialColor(baseColor, normal: normal, material: .terrain, bounds: bounds, heightBias: heightBias(c))))
            vertices.append(Vertex(position: project(d, bounds: bounds), color: litMaterialColor(baseColor, normal: normal, material: .terrain, bounds: bounds, heightBias: heightBias(d))))
        }

        private func addQuad(_ a: SIMD2<Float>,
                             _ b: SIMD2<Float>,
                             _ c: SIMD2<Float>,
                             _ d: SIMD2<Float>,
                             topColor: SIMD4<Float>,
                             bottomColor: SIMD4<Float>,
                             into vertices: inout [Vertex]) {
            vertices.append(Vertex(position: a, color: topColor))
            vertices.append(Vertex(position: b, color: topColor))
            vertices.append(Vertex(position: c, color: bottomColor))
            vertices.append(Vertex(position: a, color: topColor))
            vertices.append(Vertex(position: c, color: bottomColor))
            vertices.append(Vertex(position: d, color: bottomColor))
        }

        private func addLitCapsule(from start: SIMD3<Float>,
                                   to end: SIMD3<Float>,
                                   bounds: FrameBounds,
                                   screenRadius: Float,
                                   baseColor: SIMD4<Float>,
                                   into vertices: inout [Vertex]) {
            let start2D = project(start, bounds: bounds)
            let end2D = project(end, bounds: bounds)
            let baseColor = opaque(baseColor)
            let outline = capsuleOutline(from: start2D, to: end2D, radius: screenRadius)
            guard !outline.isEmpty else {
                addDisc(center: start2D,
                        radius: min(0.08, max(0.004, screenRadius)),
                        baseColor: litMaterialColor(baseColor,
                                                    normal: screenBasis(yaw: bounds.yaw, pitch: bounds.pitch).view,
                                                    material: .capsule,
                                                    bounds: bounds),
                        into: &vertices)
                return
            }

            let tangent = safeNormalize(end - start, fallback: SIMD3<Float>(0, 0, 1))
            let center = (start2D + end2D) * 0.5
            let centerNormal = screenBasis(yaw: bounds.yaw, pitch: bounds.pitch).view
            let centerColor = litMaterialColor(baseColor,
                                               normal: centerNormal,
                                               material: .capsule,
                                               bounds: bounds,
                                               heightBias: 0.03)
            for index in 0..<outline.count {
                let current = outline[index]
                let next = outline[(index + 1) % outline.count]
                let currentNormal = capsuleWorldNormal(screenNormal: current.normal,
                                                       tangent: tangent,
                                                       bounds: bounds)
                let nextNormal = capsuleWorldNormal(screenNormal: next.normal,
                                                    tangent: tangent,
                                                    bounds: bounds)
                vertices.append(Vertex(position: center, color: centerColor))
                vertices.append(Vertex(position: current.point,
                                       color: litMaterialColor(baseColor,
                                                               normal: currentNormal,
                                                               material: .capsule,
                                                               bounds: bounds)))
                vertices.append(Vertex(position: next.point,
                                       color: litMaterialColor(baseColor,
                                                               normal: nextNormal,
                                                               material: .capsule,
                                                               bounds: bounds)))
            }
        }

        private func addCapsule(from start: SIMD2<Float>,
                                to end: SIMD2<Float>,
                                radius: Float,
                                baseColor: SIMD4<Float>,
                                into vertices: inout [Vertex]) {
            let baseColor = opaque(baseColor)
            let outline = capsuleOutline(from: start, to: end, radius: radius)
            guard !outline.isEmpty else {
                addDisc(center: start, radius: min(0.08, max(0.004, radius)), baseColor: baseColor, into: &vertices)
                return
            }

            let center = (start + end) * 0.5
            let centerColor = brighten(baseColor, by: 0.82)
            for index in 0..<outline.count {
                let current = outline[index]
                let next = outline[(index + 1) % outline.count]
                vertices.append(Vertex(position: center, color: centerColor))
                vertices.append(Vertex(position: current.point, color: shadedColor(baseColor, normal: current.normal)))
                vertices.append(Vertex(position: next.point, color: shadedColor(baseColor, normal: next.normal)))
            }
        }

        private func addCapsuleOutline(from start: SIMD2<Float>,
                                       to end: SIMD2<Float>,
                                       radius: Float,
                                       color: SIMD4<Float>,
                                       into vertices: inout [Vertex]) {
            let outline = capsuleOutline(from: start, to: end, radius: radius)
            guard !outline.isEmpty else {
                addDiamond(center: start, radius: min(0.08, max(0.006, radius)), color: color, into: &vertices)
                return
            }
            for index in 0..<outline.count {
                addLine(from: outline[index].point,
                        to: outline[(index + 1) % outline.count].point,
                        color: color,
                        into: &vertices)
            }
        }

        private func capsuleOutline(from start: SIMD2<Float>,
                                    to end: SIMD2<Float>,
                                    radius: Float) -> [(point: SIMD2<Float>, normal: SIMD2<Float>)] {
            let delta = end - start
            let lengthSquared = simd_length_squared(delta)
            let clampedRadius = min(0.08, max(0.004, radius))
            guard lengthSquared > 0.000001 && lengthSquared.isFinite else { return [] }

            let axis = delta / sqrt(lengthSquared)
            let perpendicular = SIMD2<Float>(-axis.y, axis.x)
            let steps = 8
            var outline: [(point: SIMD2<Float>, normal: SIMD2<Float>)] = []
            outline.reserveCapacity(steps * 2 + 4)
            outline.append((start + perpendicular * clampedRadius, perpendicular))
            outline.append((end + perpendicular * clampedRadius, perpendicular))

            for index in 1...steps {
                let angle = Float.pi * 0.5 - Float(index) * Float.pi / Float(steps)
                let normal = axis * cos(angle) + perpendicular * sin(angle)
                outline.append((end + normal * clampedRadius, normal))
            }

            outline.append((start - perpendicular * clampedRadius, -perpendicular))

            for index in 1...steps {
                let angle = -Float.pi * 0.5 - Float(index) * Float.pi / Float(steps)
                let normal = axis * cos(angle) + perpendicular * sin(angle)
                outline.append((start + normal * clampedRadius, normal))
            }
            return outline
        }

        private func addDisc(center: SIMD2<Float>,
                             radius: Float,
                             baseColor: SIMD4<Float>,
                             into vertices: inout [Vertex]) {
            let baseColor = opaque(baseColor)
            let steps = 18
            let centerColor = brighten(baseColor, by: 0.82)
            for index in 0..<steps {
                let angleA = Float(index) * 2.0 * Float.pi / Float(steps)
                let angleB = Float(index + 1) * 2.0 * Float.pi / Float(steps)
                let normalA = SIMD2<Float>(cos(angleA), sin(angleA))
                let normalB = SIMD2<Float>(cos(angleB), sin(angleB))
                vertices.append(Vertex(position: center, color: centerColor))
                vertices.append(Vertex(position: center + normalA * radius,
                                       color: shadedColor(baseColor, normal: normalA)))
                vertices.append(Vertex(position: center + normalB * radius,
                                       color: shadedColor(baseColor, normal: normalB)))
            }
        }

        private func addEllipse(center: SIMD2<Float>,
                                radius: SIMD2<Float>,
                                color: SIMD4<Float>,
                                into vertices: inout [Vertex]) {
            let steps = 24
            for index in 0..<steps {
                let angleA = Float(index) * 2.0 * Float.pi / Float(steps)
                let angleB = Float(index + 1) * 2.0 * Float.pi / Float(steps)
                vertices.append(Vertex(position: center, color: color))
                vertices.append(Vertex(position: center + SIMD2<Float>(cos(angleA) * radius.x, sin(angleA) * radius.y), color: color))
                vertices.append(Vertex(position: center + SIMD2<Float>(cos(angleB) * radius.x, sin(angleB) * radius.y), color: color))
            }
        }

        private func addLine(from: SIMD2<Float>,
                             to: SIMD2<Float>,
                             color: SIMD4<Float>,
                             into vertices: inout [Vertex]) {
            vertices.append(Vertex(position: from, color: color))
            vertices.append(Vertex(position: to, color: color))
        }

        private func addCross(center: SIMD2<Float>,
                              radius: Float,
                              color: SIMD4<Float>,
                              into vertices: inout [Vertex]) {
            addLine(from: center + SIMD2<Float>(-radius, 0),
                    to: center + SIMD2<Float>(radius, 0),
                    color: color,
                    into: &vertices)
            addLine(from: center + SIMD2<Float>(0, -radius),
                    to: center + SIMD2<Float>(0, radius),
                    color: color,
                    into: &vertices)
        }

        private func addDiamond(center: SIMD2<Float>,
                                radius: Float,
                                color: SIMD4<Float>,
                                into vertices: inout [Vertex]) {
            let top = center + SIMD2<Float>(0, radius)
            let right = center + SIMD2<Float>(radius, 0)
            let bottom = center + SIMD2<Float>(0, -radius)
            let left = center + SIMD2<Float>(-radius, 0)
            addLine(from: top, to: right, color: color, into: &vertices)
            addLine(from: right, to: bottom, color: color, into: &vertices)
            addLine(from: bottom, to: left, color: color, into: &vertices)
            addLine(from: left, to: top, color: color, into: &vertices)
        }

        private func addArrow(from start: SIMD2<Float>,
                              to end: SIMD2<Float>,
                              color: SIMD4<Float>,
                              into vertices: inout [Vertex]) {
            let delta = end - start
            let lengthSquared = simd_length_squared(delta)
            guard lengthSquared > 0.000001 && lengthSquared.isFinite else { return }
            addLine(from: start, to: end, color: color, into: &vertices)
            let direction = delta / sqrt(lengthSquared)
            let normal = SIMD2<Float>(-direction.y, direction.x)
            let headLength: Float = 0.05
            addLine(from: end,
                    to: end - direction * headLength + normal * headLength * 0.55,
                    color: color,
                    into: &vertices)
            addLine(from: end,
                    to: end - direction * headLength - normal * headLength * 0.55,
                    color: color,
                    into: &vertices)
        }
    }
}
