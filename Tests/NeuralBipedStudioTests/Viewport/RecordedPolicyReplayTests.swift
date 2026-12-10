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
        var header: FrameHeader
        var frames: [FramePacket]
        var firstPacket: Int
    }
    let shots: [Shot]
    let missing: [String]

    init(data: Data, index: RecordingIndex, requested: [String]?) throws {
        // The normal player decoder supports multiple character headers. Match each index range against its
        // decoded header, and refuse a segment crossing a character change or an episode reset.
        let recording = try Recording.decode(data)
        var shots: [Shot] = []
        for segment in index.segments {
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
            let fps = StageCapture.frameRate(of: frames)
            guard zip(frames, frames.dropFirst()).allSatisfy({ abs(($1.time - $0.time) - 1 / Double(fps)) < 0.0001 }) else {
                throw BipedError("\(segment.scenario) is not a uniform 15–60 Hz recording; refusing to change playback timing.")
            }
            shots.append(Shot(name: segment.scenario, header: source.header, frames: frames, firstPacket: segment.firstPacket))
        }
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
        struct Receipt: Encodable {
            struct Clip: Encodable {
                var scenario: String
                var file: String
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
            var missingRequestedScenarios: [String]
            var policy: String
            var clips: [Clip]
        }
        func hash(_ bytes: Data) -> String { SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined() }
        var receipt = Receipt(source: inputURL.lastPathComponent, sourceSHA256: hash(bytes), indexSHA256: hash(indexBytes),
                              missingRequestedScenarios: input.missing,
                              policy: "Actual recorded transforms; smoothing off; every indexed packet retained. A terminated episode ends at the last recorded state before the simulator reset. Seed selection belongs to the upstream evaluator; pose recordings do not store seed identity. Each video frame occupies one recorded control interval.", clips: [])
        for (number, shot) in input.shots.enumerated() {
            let stage = StageModel()
            stage.header = shot.header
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
            #expect(abs(duration - Double(shot.frames.count) / Double(fps)) < 1 / Double(fps))
            let first = try #require(shot.frames.first), last = try #require(shot.frames.last)
            receipt.clips.append(.init(scenario: shot.name, file: mp4.lastPathComponent, firstPacket: shot.firstPacket,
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
