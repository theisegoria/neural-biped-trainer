import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

@MainActor
@Suite("Viewer and recording", .timeLimit(.minutes(1)))
struct ViewerAndRecordingTests {
    @Test("The viewer feeds the header and the newest frame to the stage")
    func viewerFeedsStage() async throws {
        let stage = StageModel()
        let viewer = ViewerClient()
        let transport = FakeViewerTransport([try viewerStream(frames: 30)])
        viewer.start(transport, stage: stage, retryDelay: 0.05)
        #expect(await eventually { stage.frame?.step == 29 })
        #expect(stage.header?.bodyNames == ["pelvis", "thigh_l", "thigh_r"])
        #expect(viewer.framesReceived == 30)
        viewer.stop()
        #expect(viewer.status == .stopped)
    }

    @Test("Frames before a header are dropped; failed connections are retried")
    func reconnects() async throws {
        let stage = StageModel()
        let viewer = ViewerClient()
        let transport = FakeViewerTransport([nil, try viewerStream(frames: 5, header: false), try viewerStream(frames: 4, startStep: 100)])
        viewer.start(transport, stage: stage, retryDelay: 0.02)
        #expect(await eventually { stage.frame?.step == 103 })
        #expect(viewer.framesReceived == 4, "Headerless frames are not counted")
        #expect(transport.openCount >= 3)
        viewer.stop()
    }

    @Test("A paused stage keeps its frame while the stream goes on")
    func pausedStage() async throws {
        let stage = StageModel()
        stage.isPaused = true
        let viewer = ViewerClient()
        viewer.start(FakeViewerTransport([try viewerStream(frames: 10)]), stage: stage, retryDelay: 0.05)
        #expect(await eventually { viewer.framesReceived == 10 })
        #expect(stage.header != nil)
        #expect(stage.frame == nil)
        viewer.stop()
    }

    @Test("The viewer reads from a real Unix socket")
    func realSocket() async throws {
        let path = shortSocketPath("viewer.sock")
        let bytes = try viewerStream(frames: 12)
        let server = try FakeSocketServer(path: path, stream: { _ in bytes })
        defer { server.stop() }
        let stage = StageModel()
        let viewer = ViewerClient()
        viewer.start(SocketViewerTransport(path: path), stage: stage, retryDelay: 0.05)
        #expect(await eventually { stage.frame?.step == 11 })
        #expect(viewer.status == .connected)
        viewer.stop()
    }

    @Test("A recording decodes and plays onto the stage, with seeking and stepping")
    func recordingPlayback() async throws {
        let recording = SampleRuns.recording(frames: 60)
        var bytes: [UInt8] = []
        try FrameStream.append(recording.segments[0].header.encoded(), to: &bytes)
        for frame in recording.segments[0].frames { try FrameStream.append(frame.encoded(), to: &bytes) }
        let decoded = try Recording.decode(Data(bytes))
        #expect(decoded == recording)

        let stage = StageModel()
        let player = RecordingPlayer()
        player.show(decoded, on: stage)
        #expect(stage.header == recording.segments[0].header)
        #expect(stage.frame?.step == 0)

        player.seek(to: 30)
        #expect(stage.frame?.step == 30)
        #expect(abs(player.currentTime - 0.5) < 1e-9)
        player.step(by: -5)
        #expect(stage.frame?.step == 25)
        player.seek(to: 10_000)
        #expect(player.position == 59)

        player.seek(to: 50)
        player.speed = 8
        player.play()
        #expect(player.isPlaying)
        #expect(await eventually { !player.isPlaying })
        #expect(stage.frame?.step == 59)
    }

    @Test("A recording exposes indexed scenarios and drops an index from a different recording")
    func indexedReplay() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let url = RunLayout.url(RunLayout.recording, in: folder.url)
        let clip = SampleRuns.recording(frames: 8).segments[0]
        try DemoRecording.encoded(header: clip.header, packets: clip.frames).write(to: url)
        let indexURL = url.appendingPathExtension("index.json")
        let index = #"{"path":"recording.nbframes","segments":[{"scenario":"stand","firstPacket":0,"packetCount":3},{"scenario":"turn","firstPacket":3,"packetCount":5}]}"#
        try Data(index.utf8).write(to: indexURL)
        let player = RecordingPlayer()
        let stage = StageModel()
        await player.load(run: folder.url, into: stage)
        #expect(player.currentScenario?.scenario == "stand")
        player.seek(to: 3)
        #expect(player.currentScenario?.scenario == "turn")
        #expect(stage.frame?.step == 3)
        try Data(index.replacingOccurrences(of: #""packetCount":5"#, with: #""packetCount":6"#).utf8).write(to: indexURL)
        await player.load(run: folder.url, into: stage)
        #expect(player.frameCount == 8)
        #expect(player.currentScenario == nil)
    }

    @Test("A recording with two segments switches headers as playback crosses them")
    func segments() throws {
        let first = SampleRuns.recording(frames: 3).segments[0]
        var second = first
        second.header = FrameHeader(bodyNames: ["torso"], rewardTermNames: [], commandCount: 0,
                                    shapes: [FrameHeader.Shape(bodyIndex: 0, kind: .box, size: SIMD3(0.1, 0.1, 0.1))])
        second.frames = [FramePacket(step: 99, time: 0, bodyPositions: [0, 0, 1], bodyOrientations: [1, 0, 0, 0])]
        let stage = StageModel()
        let player = RecordingPlayer()
        player.show(Recording(segments: [first, second]), on: stage)
        player.seek(to: 3)
        #expect(stage.header?.bodyNames == ["torso"])
        #expect(stage.frame?.step == 99)
        player.seek(to: 0)
        #expect(stage.header?.bodyNames.count == 3)
    }

    @Test("A run without a recording shows nothing; a corrupt one reports an error")
    func missingRecording() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let stage = StageModel()
        let player = RecordingPlayer()
        await player.load(run: folder.url, into: stage)
        #expect(player.frameCount == 0)
        #expect(player.loadError == nil)
        #expect(stage.frame == nil)

        try Data([0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x02]).write(to: RunLayout.url(RunLayout.recording, in: folder.url))
        await player.load(run: folder.url, into: stage)
        #expect(player.frameCount == 0)
        #expect(player.loadError != nil)
    }
}
