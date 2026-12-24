import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Metal
import NeuralBipedKit
import RealityKit
import UniformTypeIdentifiers

/// Offscreen captures of the stage, following Neural Cloth Studio's `ViewportCapture`: the same scene, camera and
/// overlays, rendered by a `RealityRenderer` into a texture. Nothing is grabbed from the screen and no window is
/// needed, so captures work at any size while the live stage keeps running.
@MainActor
final class StageCapture {
    enum CaptureError: LocalizedError {
        case noCharacter, noFrames, metal, writer(String)
        var errorDescription: String? {
            switch self {
            case .noCharacter: "There is no character on the stage to capture."
            case .noFrames: "No frames have been shown yet."
            case .metal: "The stage could not be rendered offscreen."
            case .writer(let message): "The capture could not be written: \(message)"
            }
        }
    }

    let width: Int, height: Int
    private let renderer: RealityRenderer
    let driver = StageDriver()
    private let texture: any MTLTexture
    private let output: RealityRenderer.CameraOutput
    private let backdrop: [UInt8]
    private var warmedUp = false

    /// A renderer for images of `width` × `height` pixels (rounded up to even sizes for video).
    init(width: Int, height: Int) throws {
        self.width = max(2, width + width % 2)
        self.height = max(2, height + height % 2)
        guard let device = MTLCreateSystemDefaultDevice() else { throw CaptureError.metal }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: self.width,
                                                                  height: self.height, mipmapped: false)
        descriptor.usage = [.renderTarget, .shaderRead, .shaderWrite]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { throw CaptureError.metal }
        self.texture = texture
        output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: texture))
        renderer = try RealityRenderer()
        driver.scene.buildsSkinSynchronously = true
        renderer.entities.append(driver.scene.root)
        renderer.activeCamera = driver.scene.camera
        // The backdrop gradient is written into the texture before each render and kept as the background.
        renderer.cameraSettings.colorBackground = .outputTexture()
        renderer.cameraSettings.antialiasing = .multisample4X
        backdrop = Self.gradient(width: self.width, height: self.height)
    }

    /// Steps the capture's stage with `model` by `dt` seconds and renders it. The first render is repeated once so
    /// lighting and shadows settle.
    func render(_ model: StageModel, dt: Double) async throws -> CGImage {
        driver.tick(model, dt: dt)
        if !warmedUp { try await draw(); warmedUp = true }
        try await draw()
        return try readImage()
    }

    private func draw() async throws {
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, any Error>) in
            do { try submitFrame { _ in done.resume() } }
            catch { done.resume(throwing: error) }
        }
    }

    /// Submit a frame with optional Metal event fences for measuring the render on the device timeline.
    func submitFrame(before: [RealityRenderer.MetalEventAction] = [], after: [RealityRenderer.MetalEventAction] = [],
                     completion: @escaping @Sendable (RealityRenderer) -> Void) throws {
        backdrop.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: base, bytesPerRow: 4 * width)
        }
        try renderer.updateAndRender(deltaTime: 1.0 / 60, cameraOutput: output, onComplete: completion,
                                     actionsBeforeRender: before, actionsAfterRender: after)
    }

    /// The backdrop as BGRA sRGB bytes, top to bottom.
    private static func gradient(width: Int, height: Int) -> [UInt8] {
        var bytes = [UInt8](repeating: 255, count: 4 * width * height)
        let aspect = Float(width) / Float(height)
        for y in 0..<height {
            for x in 0..<width {
                let c = StagePalette.backdrop(at: SIMD2((Float(x) + 0.5) / Float(width), (Float(y) + 0.5) / Float(height)), aspect: aspect)
                let o = 4 * (y * width + x)
                // A little ordered noise keeps the slow gradient from banding in eight bits.
                let dither = (Float((x &* 7 &+ y &* 13) & 15) / 16 - 0.5) / 255
                for (k, v) in [c.z, c.y, c.x].enumerated() { bytes[o + k] = UInt8(min(max(v + dither, 0), 1) * 255 + 0.5) }
            }
        }
        return bytes
    }

    func readImage() throws -> CGImage {
        var pixels = [UInt8](repeating: 0, count: 4 * width * height)
        pixels.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            texture.getBytes(base, bytesPerRow: 4 * width, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * width,
                                  space: space,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw CaptureError.metal }
        return image
    }

    fileprivate func copyPixels(into buffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return }
        texture.getBytes(base, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
    }

    nonisolated static func writePNG(_ image: CGImage, to url: URL) throws {
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw CaptureError.writer("cannot create \(url.lastPathComponent)")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw CaptureError.writer("cannot write \(url.lastPathComponent)") }
    }

    /// A stage model for offscreen rendering with the live stage's character, options, selection and camera (at
    /// rest), showing frames as they are (the capture paces them itself).
    static func mirror(of stage: StageModel) -> StageModel {
        let m = StageModel()
        m.header = stage.header
        m.terrain = stage.terrain
        m.stairBoxes = stage.stairBoxes
        m.showsContacts = stage.showsContacts
        m.showsCenterOfMass = stage.showsCenterOfMass
        m.showsVelocity = stage.showsVelocity
        m.showsTrail = stage.showsTrail
        m.bodyStyle = stage.bodyStyle
        m.cameraMode = stage.cameraMode
        m.camera = stage.camera.resting
        m.selectedBodyName = stage.selectedBodyName
        m.smoothing = false
        return m
    }

    /// The frame rate of a run of frames: the median spacing of their simulation times, clamped to 15–60 Hz.
    nonisolated static func frameRate(of frames: [FramePacket]) -> Int {
        guard frames.count > 1 else { return 30 }
        let gaps = zip(frames.dropFirst(), frames).map { $0.time - $1.time }.filter { $0 > 0 }.sorted()
        guard !gaps.isEmpty else { return 30 }
        let rate = 1 / gaps[gaps.count / 2]
        return Int(min(max(rate.rounded(), 15), 60))
    }

    /// Presentation timestamps are always relative to the first packet.
    /// For a high-rate source, keep the first and terminal poses even if
    /// the last interval is shorter than one display refresh.
    nonisolated static func timeline(_ frames: [FramePacket]) throws -> (indices: [Int], seconds: [Double], end: Double) {
        guard let first = frames.first, let last = frames.last else { throw CaptureError.noFrames }
        guard first.time.isFinite, zip(frames, frames.dropFirst()).allSatisfy({
            $1.time.isFinite && ($1.time - $0.time) >= 1.0 / 60000
        }), last.time - first.time < 86400 else { throw CaptureError.writer("invalid simulation timestamps") }
        let gaps = zip(frames.dropFirst(), frames).map { $0.time - $1.time }.sorted()
        let interval = gaps.isEmpty ? 1.0 / 30 : gaps[gaps.count / 2]
        var indices = [0]
        if frames.count > 1 {
            for i in 1..<frames.count {
                if frames[i].time - frames[indices.last!].time >= 1.0 / 60 - 1e-6 {
                    indices.append(i)
                }
            }
            if indices.last != frames.count - 1 {
                if indices.count > 1 { indices.removeLast() }
                indices.append(frames.count - 1)
            }
        }
        return (indices, indices.map { frames[$0].time - first.time }, last.time - first.time + interval)
    }
}

extension StageModel {
    /// The stage as it is now (latest frame, camera at rest), as an image.
    func captureImage(width: Int = 1280, height: Int = 720) async throws -> CGImage {
        guard header != nil else { throw StageCapture.CaptureError.noCharacter }
        guard let frame else { throw StageCapture.CaptureError.noFrames }
        let mirror = StageCapture.mirror(of: self)
        mirror.frame = frame
        return try await StageCapture(width: width, height: height).render(mirror, dt: 0)
    }

    /// Saves the stage as a PNG.
    func saveImage(to url: URL, width: Int = 1280, height: Int = 720) async throws {
        try StageCapture.writePNG(try await captureImage(width: width, height: height), to: url)
    }

    /// Saves the last `seconds` of shown frames (one continuous episode) as a QuickTime movie, HEVC by default, at
    /// the frames' own rate. The camera starts where it is now and follows the character in follow mode.
    func saveClip(to url: URL, seconds: Double = 8, width: Int = 1280, height: Int = 720, hevc: Bool = true,
                  progress: ((Double) -> Void)? = nil) async throws {
        guard header != nil else { throw StageCapture.CaptureError.noCharacter }
        let frames = history.recent(seconds: seconds)
        guard !frames.isEmpty else { throw StageCapture.CaptureError.noFrames }
        try await StageCapture.writeClip(frames: frames, stage: self, to: url, width: width, height: height, hevc: hevc, progress: progress)
    }
}

extension StageCapture {
    /// Renders `frames` with `stage`'s character and options into a movie at `url`.
    static func writeClip(frames: [FramePacket], stage: StageModel, to url: URL, width: Int, height: Int, hevc: Bool,
                          progress: ((Double) -> Void)?) async throws {
        let timing = try timeline(frames)
        let capture = try StageCapture(width: width, height: height)
        let mirror = mirror(of: stage)
        let staged = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: staged) }
        let writer = try AVAssetWriter(outputURL: staged, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: hevc ? AVVideoCodecType.hevc : AVVideoCodecType.h264,
            AVVideoWidthKey: capture.width, AVVideoHeightKey: capture.height,
        ])
        guard writer.canAdd(input) else { throw CaptureError.writer("the video input was refused") }
        // The receiver attaches the input; `append` waits until the encoder is ready for more.
        let receiver = writer.inputPixelBufferReceiver(for: input, pixelBufferAttributes: nil)
        var pool: CVPixelBufferPool?
        let attributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: capture.width, kCVPixelBufferHeightKey as String: capture.height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
        ]
        CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
        guard let pool else { throw CaptureError.writer("no pixel buffers") }
        do { try writer.start() } catch { throw CaptureError.writer(writer.error?.localizedDescription ?? "cannot start: \(error)") }
        writer.startSession(atSourceTime: .zero)
        do {
            for (i, index) in timing.indices.enumerated() {
                try Task.checkCancellation()
                mirror.frame = frames[index]
                let dt = i > 0 ? timing.seconds[i] - timing.seconds[i-1] : 0
                _ = try await capture.render(mirror, dt: dt)
                var buffer: CVPixelBuffer?
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
                guard let buffer else { throw CaptureError.writer("no pixel buffer") }
                capture.copyPixels(into: buffer)
                // Handed over to the writer: this function never touches the buffer again (the pool recycles it).
                nonisolated(unsafe) let filled = buffer
                do {
                    try await receiver.append(CVReadOnlyPixelBuffer(unsafeBuffer: filled), with: CMTime(seconds: timing.seconds[i], preferredTimescale: 60000))
                } catch {
                    throw CaptureError.writer(writer.error?.localizedDescription ?? "frame \(i) was refused: \(error)")
                }
                progress?(Double(i + 1) / Double(timing.indices.count))
            }
        } catch {
            writer.cancelWriting()
            throw error
        }
        writer.endSession(atSourceTime: CMTime(seconds: timing.end, preferredTimescale: 60000))
        receiver.finish()
        await writer.finishWriting()
        guard writer.status == .completed else { throw CaptureError.writer(writer.error?.localizedDescription ?? "status \(writer.status.rawValue)") }
        try Task.checkCancellation()
        if FileManager.default.fileExists(atPath: url.path) {
            guard try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw CaptureError.writer("the destination is not a file")
            }
            _ = try FileManager.default.replaceItemAt(url, withItemAt: staged)
        } else {
            try FileManager.default.moveItem(at: staged, to: url)
        }
    }
}
