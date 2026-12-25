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

    @Test("Unused live previews release the socket and a new stream cannot be overwritten by a late packet")
    func previewVisibility() async throws {
        let stage = StageModel(), viewer = ViewerClient()
        let transport = FakeViewerTransport([try viewerStream(frames: 9), try viewerStream(frames: 2, startStep: 99)])
        viewer.follow(transport, stage: stage, visible: false)
        #expect(transport.openCount == 0)
        viewer.follow(transport, stage: stage, visible: true)
        #expect(await eventually { stage.frame?.step == 8 })
        stage.isPaused = true
        viewer.follow(transport, stage: stage, visible: true)
        #expect(viewer.status == .stopped && stage.frame?.step == 8)
        stage.isPaused = false
        viewer.follow(transport, stage: stage, visible: false)
        #expect(transport.openCount == 1)
        viewer.follow(transport, stage: stage, visible: true)
        viewer.follow(transport, stage: stage, visible: true)
        #expect(await eventually { stage.frame?.step == 100 })
        #expect(transport.openCount == 2)
        viewer.stop()
    }

    @Test("Occlusion suspends replay and explicit pause cancels automatic resume")
    func replayVisibility() {
        let player = RecordingPlayer(), stage = StageModel()
        player.show(SampleRuns.recording(frames: 60), on: stage)
        player.play()
        player.setVisible(false)
        #expect(!player.isPlaying)
        player.setVisible(true)
        #expect(player.isPlaying)
        player.setVisible(false)
        player.pause()
        player.setVisible(true)
        #expect(!player.isPlaying)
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

    @Test func fileReplayKeepsCompletePosesAcrossCutsAndTornWrites() throws {
        let sample = SampleRuns.recording(frames: 4).segments[0]
        var bytes = [UInt8](repeating: 0xff, count: 3)
        try FrameStream.append(sample.frames[3].encoded(), to: &bytes) // Before the first header.
        try FrameStream.append(sample.header.encoded(), to: &bytes)
        try FrameStream.append([], to: &bytes)
        try FrameStream.append([0xff], to: &bytes)
        for frame in sample.frames { try FrameStream.append(frame.encoded(), to: &bytes) }
        try FrameStream.append(sample.frames[0].encoded(), to: &bytes)
        try FrameStream.append(sample.header.encoded(), to: &bytes)
        try FrameStream.append(sample.frames[2].encoded(), to: &bytes)
        try FrameStream.append(sample.frames[3].encoded(), to: &bytes)
        let data = Data(bytes).dropFirst(3).dropLast()
        let recording = try Recording.decode(data)
        #expect(recording.segments.count == 2)
        #expect(recording.segments.first?.frames == sample.frames + [sample.frames[0]])
        #expect(recording.segments.last?.frames == [sample.frames[2]])
        #expect(recording.clockResets == [4])
        #expect(recording.frameCount == 6)
        var corrupt = Data(bytes.dropFirst(3))
        corrupt.append(contentsOf: [0xff, 0xff, 0xff, 0xff])
        #expect(throws: BipedError.self) { try Recording.decode(corrupt) }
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
        stage.history.record(clip.frames[2])
        player.seek(to: 3)
        #expect(player.currentScenario?.scenario == "turn")
        #expect(stage.frame?.step == 3)
        #expect(player.currentTime == 0)
        #expect(stage.history.count == 0)
        stage.history.record(clip.frames[3])
        player.step(by: 1)
        #expect(abs(player.currentTime - 1.0 / 60) < 1e-9)
        #expect(stage.history.count == 1)
        player.seek(to: 2)
        #expect(stage.history.count == 0)
        try Data(index.replacingOccurrences(of: #""packetCount":5"#, with: #""packetCount":6"#).utf8).write(to: indexURL)
        await player.load(run: folder.url, into: stage)
        #expect(player.frameCount == 8)
        #expect(player.currentScenario == nil)
    }

    @Test("Jumping between indexed scenarios resets the displayed motion even on the same ground")
    func replayCutsWithSharedHeader() throws {
        let source = StageSyntheticSource()
        var segment = SampleRuns.recording(frames: 12).segments[0]
        segment.header = source.header
        segment.frames = (0..<12).map { source.frame(time: Double($0) / 60, step: UInt64($0)) }
        let json = #"{"path":"recording.nbframes","segments":[{"scenario":"walk","firstPacket":0,"packetCount":6},{"scenario":"turn","firstPacket":6,"packetCount":6}]}"#
        let index = try JSONDecoder().decode(RecordingIndex.self, from: Data(json.utf8))
        let stage = StageModel()
        let player = RecordingPlayer()
        let driver = StageDriver()
        player.show(Recording(segments: [segment], scenarios: index.segments), on: stage)
        for frame in 0..<6 {
            player.seek(to: frame)
            driver.tick(stage, dt: 1.0 / 60)
        }
        #expect(stage.rootSpeed > 0)
        #expect(stage.history.count == 6)
        #expect(!driver.interpolator.smoothing)
        #expect(abs((stage.rootPosition?.x ?? -1) - Float(5.0 / 60)) < 0.0001)
        let entity = try #require(driver.scene.shapeEntities.first)
        // An indexed jump can land *inside* the next scenario, at a later
        // timestamp and with a small enough displacement to look continuous.
        player.seek(to: 9)
        driver.tick(stage, dt: 1.0 / 60)
        #expect(stage.history.count == 1)
        #expect(stage.history.newest?.step == 9)
        #expect(stage.rootSpeed == 0)
        #expect(driver.interpolator.smoothing == stage.smoothing)
        #expect(stage.motionReading == nil)
        #expect(driver.interpolator.playhead == segment.frames[9].time)
        #expect(driver.scene.shapeEntities.first === entity)
        #expect(abs(player.currentTime - 0.05) < 1e-9)
    }

    @Test("Fast playback keeps both sides of each cut, including a one-frame take")
    func preservesScenarioEndpoints() throws {
        var clip = SampleRuns.recording(frames: 12).segments[0]
        for i in clip.frames.indices {
            clip.frames[i].time = Double(i < 4 ? i : max(0, i - 5)) / 120
        }
        let json = #"{"path":"recording.nbframes","segments":[{"scenario":"walk","firstPacket":0,"packetCount":4},{"scenario":"stop","firstPacket":4,"packetCount":1},{"scenario":"walk","firstPacket":5,"packetCount":7}]}"#
        let index = try JSONDecoder().decode(RecordingIndex.self, from: Data(json.utf8))
        let stage = StageModel()
        let player = RecordingPlayer()
        let indexed = Recording(segments: [clip], scenarios: index.segments)
        let unindexed = try Recording.decode(DemoRecording.encoded(header: clip.header, packets: clip.frames))
        #expect(unindexed.clockResets == [4, 5])
        player.speed = 2
        for recording in [indexed, unindexed] {
            player.show(recording, on: stage)
            var sequence: [Int] = []
            for _ in 0..<12 {
                sequence.append(player.position)
                let next = player.nextPresentation()
                if next.index == player.position {
                    #expect(next.delay == .zero)
                    break
                }
                if player.position <= 5 {
                    #expect(next.delay >= .seconds(1.0 / 60))
                }
                if player.position == 4 || player.position == 5 {
                    #expect(player.currentTime == 0)
                    #expect(stage.history.count == 0)
                }
                stage.history.record(try #require(stage.frame))
                player.seek(to: next.index)
            }
            #expect(sequence == [0, 3, 4, 5, 9, 11])
        }

        // Two copies of the same rig can have different headers in the
        // stream but identical content and no scenario index.
        player.show(Recording(segments: [clip, clip]), on: stage)
        player.seek(to: 10)
        #expect(player.nextPresentation().index == 11)
        player.seek(to: 11)
        #expect(player.nextPresentation().index == 12)
        stage.history.record(clip.frames[11])
        player.seek(to: 12)
        #expect(stage.history.count == 0)
        #expect(player.currentTime == 0)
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

extension ViewerAndRecordingTests {
    @Test func mixedFrameIdentifiesTheActualWorkerAfterTransport() throws {
        let stage = StageModel()
        let order = BipedEnvironmentConfiguration.Terrain.trainingOrder
        var packet = FramePacket()
        let original = try packet.encoded()
        #expect(original[2] == 0 && original[3] == 0)
        for slot in [0, 5, 3, 1, 2, 4, 0] {
            packet.liveCourseSlot = slot
            let bytes = try packet.encoded()
            #expect(bytes.count == original.count)
            let received = try FramePacket(decoding: bytes)
            stage.showLive(received, layoutSeed: 321)
            let route = order[slot].map { BipedEnvironmentConfiguration.Terrain.course($0, seed: 321) }
            let support = try TerrainSurface(route)
            #expect(stage.liveCourseSlot == slot && stage.frame?.liveCourseSlot == slot)
            #expect(stage.terrain == support.field && stage.stairBoxes == support.boxes)
            #expect(stage.history.count == 0)
            stage.history.record(received)
            stage.showLive(received, layoutSeed: 321)
            #expect(stage.history.count == 1 && stage.history.newest?.liveCourseSlot == slot)
        }
        try packet.decode(original)
        #expect(packet.liveCourseSlot == nil)
        packet.liveCourseSlot = order.count
        #expect(throws: BipedError.self) { _ = try packet.encoded() }
    }
}
