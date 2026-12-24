import AVFoundation
import CryptoKit
import Foundation
import NeuralBipedKit
import Testing
import simd
@testable import NeuralBipedStudio

/// Recorded-policy captures only. No scripted gait generation, pose repair, fall trimming or simulation.
/// Run after training has released the GPU:
/// NBS_GPU_TESTS=1 NBS_POLICY_RECORDING=/absolute/recording.nbframes \
/// NBS_POLICY_REPLAY_OUT=/absolute/replays swift test --filter RecordedPolicyReplayTests
/// Optional: NBS_POLICY_SCENARIOS=walk-forward-slow,turn-left,turn-right
/// Optional: NBS_POLICY_RECORDING_INDEX=/absolute/custom.index.json
private struct PolicyReplayInput {
    struct Shot {
        var name: String
        var segment: RecordingIndex.Segment
        var header: FrameHeader
        var frames: [FramePacket]
        var firstPacket: Int
    }
    let shots: [Shot]
    let missing: [String]

    init(data: Data, index: RecordingIndex, requested: [String]?) throws {
        // The normal player decoder supports multiple character headers. Match each index range against its
        // decoded header, and refuse a segment crossing a character change or an episode reset.
        try index.validateSource(data)
        let recording = try Recording.decode(data)
        var shots: [Shot] = []
        var next = 0
        for segment in index.segments {
            guard segment.firstPacket == next, segment.packetCount > 0,
                  segment.packetCount <= recording.frameCount - next else { throw BipedError("Invalid or incomplete recording index.") }
            next += segment.packetCount
            let selected = requested?.contains(segment.scenario)
                ?? (segment.scenario == "walk-forward-slow" || segment.scenario == "turn"
                    || segment.scenario.hasPrefix("turn-left") || segment.scenario.hasPrefix("turn-right"))
            guard selected else { continue }
            guard segment.firstPacket >= 0, segment.firstPacket < recording.frameCount,
                  segment.packetCount > 0, segment.packetCount <= recording.frameCount - segment.firstPacket,
                  let start = recording.locate(segment.firstPacket),
                  let end = recording.locate(segment.firstPacket + segment.packetCount - 1),
                  start.segment == end.segment else {
                throw BipedError("Invalid recording index range for \(segment.scenario).")
            }
            let source = recording.segments[start.segment]
            let frames = Array(source.frames[start.frame...end.frame])
            guard zip(frames, frames.dropFirst()).allSatisfy({ $1.time > $0.time }) else {
                throw BipedError("\(segment.scenario) crosses an episode reset; supply separate indexed episodes.")
            }
            let spacing = frames.count > 1 ? frames[1].time - frames[0].time : 1.0 / 30
            _ = try StageCapture.timeline(frames)
            guard zip(frames, frames.dropFirst()).allSatisfy({ abs(($1.time - $0.time) - spacing) < 0.0001 }) else {
                throw BipedError("\(segment.scenario) is not a uniformly sampled recording; refusing to change playback timing.")
            }
            shots.append(Shot(name: segment.scenario, segment: segment, header: source.header, frames: frames, firstPacket: segment.firstPacket))
        }
        guard next == recording.frameCount else { throw BipedError("Unindexed recording packets.") }
        guard !shots.isEmpty else { throw BipedError("No requested recorded scenarios were found.") }
        self.shots = shots
        missing = (requested ?? []).filter { name in
            !shots.contains { $0.name == name }
        }
    }
}

@Suite(.enabled(if: ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1"
    && ProcessInfo.processInfo.environment["NBS_POLICY_RECORDING"] != nil
    && ProcessInfo.processInfo.environment["NBS_POLICY_REPLAY_OUT"] != nil))
@MainActor struct RecordedPolicyReplayTests {
    @Test func capturesRecordedEpisodesWithoutRepairingMotion() async throws {
        let environment = ProcessInfo.processInfo.environment
        let inputURL = URL(fileURLWithPath: try #require(environment["NBS_POLICY_RECORDING"]))
        let indexURL = environment["NBS_POLICY_RECORDING_INDEX"].map { URL(fileURLWithPath: $0) }
            ?? inputURL.appendingPathExtension("index.json")
        let folder = URL(fileURLWithPath: try #require(environment["NBS_POLICY_REPLAY_OUT"]), isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let bytes = try Data(contentsOf: inputURL)
        let indexBytes = try Data(contentsOf: indexURL)
        let index = try JSONDecoder().decode(RecordingIndex.self, from: indexBytes)
        let requested = environment["NBS_POLICY_SCENARIOS"]?.split(separator: ",").map(String.init)
        let input = try PolicyReplayInput(data: bytes, index: index, requested: requested)
        guard input.missing.isEmpty else { throw BipedError("Missing requested scenarios \(input.missing)") }
        struct Receipt: Encodable {
            struct Camera: Encodable {
                let yaw, pitch, distance, fieldOfView: Float
                let followsSupport: Bool
            }
            struct Command: Encodable {
                let seconds: Double
                let values: [Float]
            }
            struct Clip: Encodable {
                var scenario: String
                var sourceSegment: RecordingIndex.Segment
                var displayedPackets: [Int]
                var presentationSeconds: [Double]
                var file: String
                var sha256: String
                var camera: Camera
                var initialPoseSHA256: String
                var commands: [Command]
                var firstPacket: Int
                var packetCount: Int
                var firstRecordedTime: Double
                var lastRecordedTime: Double
                var frameRate: Int
                var durationSeconds: Double
                var firstCommand: [Float]
                var finalCommand: [Float]
            }
            var source: String
            var sourceSHA256: String
            var indexSHA256: String
            var evidence: RecordingIndex.Evidence?
            var missingRequestedScenarios: [String]
            var policy: String
            var clips: [Clip]
        }
        func hash(_ bytes: Data) -> String { SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined() }
        var receipt = Receipt(source: inputURL.lastPathComponent, sourceSHA256: hash(bytes), indexSHA256: hash(indexBytes),
                              evidence: index.evidence,
                              missingRequestedScenarios: input.missing,
                              policy: "Recorded transforms with original simulation timing, at most 60 Hz. First and last recorded poses retained. No smoothing or pose correction.", clips: [])
        for (number, shot) in input.shots.enumerated() {
            let stage = StageModel()
            stage.header = shot.header
            stage.showSurface(try TerrainSurface(shot.segment.terrain))
            stage.cameraMode = .follow
            stage.smoothing = false
            stage.showsContacts = false
            stage.showsCenterOfMass = false
            stage.showsVelocity = false
            stage.showsTrail = false
            stage.camera.apply(.threeQuarter, reduceMotion: true)
            // Choose a three-quarter view relative to the first recorded heading. Hold that yaw through the
            // whole episode so a turn remains visible even when the evaluator randomizes the initial orientation.
            if let root = StageScenePlan(header: shot.header).rootBody, let first = shot.frames.first,
               root < first.bodyCount {
                let (_, rotation) = StageAxes.bodyPose(positions: first.bodyPositions,
                                                       orientations: first.bodyOrientations, index: root)
                let forward = rotation.act(SIMD3<Float>(1, 0, 0))
                stage.camera.yaw += atan2(-forward.z, forward.x)
            }
            stage.camera.distance = 3.9
            let safe = shot.name.map { $0.isLetter || $0.isNumber || $0 == "-" ? $0 : "-" }
            let stem = String(format: "%02d-", number + 1) + String(safe)
            let movie = folder.appendingPathComponent(stem + ".mov")
            let mp4 = folder.appendingPathComponent(stem + ".mp4")
            guard !FileManager.default.fileExists(atPath: movie.path), !FileManager.default.fileExists(atPath: mp4.path) else {
                throw BipedError("Capture exists: \(stem). Choose a new output folder.")
            }
            try await StageCapture.writeClip(frames: shot.frames, stage: stage, to: movie,
                                             width: 1920, height: 1080, hevc: false, progress: nil)
            let asset = AVURLAsset(url: movie)
            let exporter = try #require(AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetPassthrough))
            // H.264 is copied into MP4 without re-encoding or any frame selection.
            try await exporter.export(to: mp4, as: .mp4)
            let duration = try await AVURLAsset(url: mp4).load(.duration).seconds
            let fps = StageCapture.frameRate(of: shot.frames)
            let timing = try StageCapture.timeline(shot.frames)
            try #require(abs(duration - timing.end) < 1 / Double(fps))
            let first = try #require(shot.frames.first), last = try #require(shot.frames.last)
            let pose = try FormatsJSON.compactEncoder().encode([first.bodyPositions, first.bodyOrientations])
            let camera = Receipt.Camera(yaw: stage.camera.yaw, pitch: stage.camera.pitch, distance: stage.camera.distance,
                                        fieldOfView: stage.camera.fieldOfView, followsSupport: stage.cameraMode == .follow)
            var commands = [Receipt.Command]()
            for frame in shot.frames where commands.last?.values != frame.command {
                commands.append(.init(seconds: frame.time - first.time, values: frame.command))
            }
            receipt.clips.append(.init(scenario: shot.name, sourceSegment: shot.segment,
                                       displayedPackets: timing.indices.map { shot.firstPacket + $0 },
                                       presentationSeconds: timing.seconds, file: mp4.lastPathComponent,
                                       sha256: hash(try Data(contentsOf: mp4, options: .mappedIfSafe)), camera: camera,
                                       initialPoseSHA256: hash(pose), commands: commands, firstPacket: shot.firstPacket,
                                       packetCount: shot.frames.count, firstRecordedTime: first.time,
                                       lastRecordedTime: last.time, frameRate: fps, durationSeconds: duration,
                                       firstCommand: first.command, finalCommand: last.command))
            try FileManager.default.removeItem(at: movie)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(receipt).write(to: folder.appendingPathComponent("replay-provenance.json"), options: .atomic)
            print("Recorded policy replay: \(mp4.path)")
        }
        if !input.missing.isEmpty { print("Not recorded; not fabricated: \(input.missing.joined(separator: ", "))") }
    }
}

/// CPU coverage for selection, terminal-pose retention and refusing time resets. Never creates a renderer.
@Suite struct RecordedPolicyReplayInputTests {
    @Test func preservesPhysicalTimeAtDoubleRate() throws {
        for count in [1, 2, 119, 120, 121, 1200] {
            let poses = (0..<count).map { i in
                FramePacket(time: 37 + Double(i) / 120, bodyPositions: [0, 0, Float(i)], bodyOrientations: [1, 0, 0, 0])
            }
            let timing = try StageCapture.timeline(poses)
            #expect(timing.indices.first == 0 && timing.indices.last == count - 1)
            if count > 2 {
                #expect(timing.indices.count == (count+1)/2)
                #expect(abs(timing.end - Double(count)/120) < 1e-8)
            }
            for (index, time) in zip(timing.indices, timing.seconds) {
                #expect(abs(time - Double(index)/120) < 1e-8)
            }
        }
    }

    @Test func retainsTerminalPoseAndRejectsEpisodeReset() throws {
        let header = FrameHeader(bodyNames: ["pelvis"], rewardTermNames: [], commandCount: 3, shapes: [])
        func frame(_ time: Double, _ z: Float) -> FramePacket {
            FramePacket(time: time, bodyPositions: [0, 0, z], bodyOrientations: [1, 0, 0, 0], command: [0, 0, -0.5])
        }
        let frames = [frame(0, 1), frame(1.0 / 60, 0.6), frame(2.0 / 60, 0.1)]
        let indexData = Data("{\"path\":\"recording.nbframes\",\"segments\":[{\"scenario\":\"turn-right\",\"firstPacket\":0,\"packetCount\":3}]}".utf8)
        let index = try JSONDecoder().decode(RecordingIndex.self, from: indexData)
        let input = try PolicyReplayInput(data: DemoRecording.encoded(header: header, packets: frames), index: index,
                                         requested: ["turn-right", "turn-left"])
        #expect(input.shots.count == 1)
        #expect(input.shots[0].frames == frames)
        #expect(input.shots[0].frames.last?.bodyPositions[2] == 0.1)
        #expect(input.missing == ["turn-left"])
        #expect(throws: BipedError.self) {
            try PolicyReplayInput(data: DemoRecording.encoded(header: header, packets: [frames[0], frames[1], frames[0]]),
                                  index: index, requested: ["turn-right"])
        }
    }
}
