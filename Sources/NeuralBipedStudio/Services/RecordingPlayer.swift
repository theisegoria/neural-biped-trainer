import Foundation
import NeuralBipedKit
import Observation

/// A run's recorded evaluation rollouts (`recording.nbframes`), decoded: each segment is a header and the frames
/// drawn with it.
struct Recording: Sendable, Equatable {
    struct Segment: Sendable, Equatable {
        var header: FrameHeader
        var frames: [FramePacket]
    }

    var segments: [Segment]
    var scenarios: [RecordingIndex.Segment] = []

    var frameCount: Int { segments.reduce(0) { $0 + $1.frames.count } }
    var isEmpty: Bool { frameCount == 0 }

    /// The segment and frame at a flat frame index.
    func locate(_ index: Int) -> (segment: Int, frame: Int)? {
        guard index >= 0 else { return nil }
        var remaining = index
        for (s, segment) in segments.enumerated() {
            if remaining < segment.frames.count { return (s, remaining) }
            remaining -= segment.frames.count
        }
        return nil
    }

    /// Decodes a `FrameStream` file. Frames before the first header are skipped; a torn last packet (the helper was
    /// still writing) is ignored.
    static func decode(_ data: Data) throws -> Recording {
        var reader = FrameStreamReader()
        reader.append(data)
        var segments: [Segment] = []
        while let bytes = try reader.next() {
            switch FramePacketKind.of(bytes) {
            case .header: segments.append(Segment(header: try FrameHeader(decoding: bytes), frames: []))
            case .frame where !segments.isEmpty: segments[segments.count - 1].frames.append(try FramePacket(decoding: bytes))
            default: continue
            }
        }
        return Recording(segments: segments.filter { !$0.frames.isEmpty })
    }

    static func load(from run: URL) throws -> Recording {
        let url = RunLayout.url(RunLayout.recording, in: run)
        guard FileManager.default.fileExists(atPath: url.path) else { return Recording(segments: []) }
        let frames = try Data(contentsOf: url, options: .mappedIfSafe)
        var recording = try decode(frames)
        if let data = try? Data(contentsOf: url.appendingPathExtension("index.json")),
           let index = try? JSONDecoder().decode(RecordingIndex.self, from: data) {
            try index.validateSource(frames)
            let count = recording.frameCount
            var next = 0
            for scenario in index.segments {
                guard scenario.firstPacket == next, scenario.packetCount > 0,
                      scenario.packetCount <= count - next else { return recording }
                next += scenario.packetCount
            }
            if next == count { recording.scenarios = index.segments }
        }
        return recording
    }
}

/// Plays a recording into a `StageModel`, with scrubbing. Loading happens off the main thread; playback advances at
/// the recorded frame times.
@MainActor @Observable final class RecordingPlayer {
    private(set) var recording = Recording(segments: [])
    private(set) var isLoading = false
    private(set) var loadError: String?
    /// The flat frame index on the stage.
    private(set) var position = 0
    private(set) var isPlaying = false
    /// Playback speed multiplier.
    var speed: Double = 1

    @ObservationIgnored private weak var stage: StageModel?
    @ObservationIgnored private var playback: Task<Void, Never>?
    @ObservationIgnored private var shownSegment: Int?
    @ObservationIgnored private var shownScenario: Int?

    @ObservationIgnored private var loadGeneration = 0
    /// The run's seeded height field, shown under the rough-ground scenario only: every other evaluation scenario is
    /// simulated on flat ground. `load(run:into:)` reads it from the run.
    @ObservationIgnored var terrain: SimulationOptions.HeightField?

    init() {}

    var currentScenario: RecordingIndex.Segment? {
        recording.scenarios.last { $0.firstPacket <= position }
    }

    /// Invalidate a background decode before switching the stage to another live run.
    func unload() {
        loadGeneration += 1
        pause()
        isLoading = false
        loadError = nil
        recording = Recording(segments: [])
        position = 0
        shownSegment = nil
        shownScenario = nil
        terrain = nil
        stage = nil
    }

    var frameCount: Int { recording.frameCount }

    /// The time of the current frame within its segment, in seconds.
    var currentTime: Double {
        guard let (s, f) = recording.locate(position) else { return 0 }
        let frames = recording.segments[s].frames
        return frames[f].time - (frames.first?.time ?? 0)
    }

    /// Loads `run`'s recording and shows its first frame on `stage`.
    func load(run: URL, into stage: StageModel) async {
        pause()
        loadGeneration += 1
        let generation = loadGeneration
        self.stage = stage
        isLoading = true
        loadError = nil
        let (result, terrain) = await Task.detached { () -> (Result<Recording, Error>, SimulationOptions.HeightField?) in
            (Result { try Recording.load(from: run) }, RunConfigurationMapping.terrain(in: run))
        }.value
        guard generation == loadGeneration else { return }
        isLoading = false
        self.terrain = terrain
        switch result {
        case .success(let recording): show(recording)
        case .failure(let error):
            show(Recording(segments: []))
            loadError = String(localized: "The recording could not be read: \(String(describing: error))")
        }
    }

    /// Uses an already decoded recording (tests and previews).
    func show(_ recording: Recording, on stage: StageModel? = nil) {
        if let stage { self.stage = stage }
        self.recording = recording
        if recording.isEmpty {
            self.stage?.header = nil
            self.stage?.showSurface(nil)
            self.stage?.frame = nil
        }
        shownSegment = nil
        shownScenario = nil
        position = 0
        seek(to: 0)
    }

    func seek(to index: Int) {
        guard frameCount > 0, let stage else { position = 0; return }
        position = min(max(index, 0), frameCount - 1)
        guard let (s, f) = recording.locate(position) else { return }
        if shownSegment != s {
            stage.header = recording.segments[s].header
            shownSegment = s
        }
        let scenario = currentScenario
        if shownScenario != scenario?.firstPacket || scenario == nil {
            shownScenario = scenario?.firstPacket
            if let route = scenario?.terrain {
                stage.showSurface(try? TerrainSurface(route))
            } else {
                stage.stairBoxes = []
                stage.terrain = scenario?.scenario == EvaluationSuite.roughGroundScenario ? terrain : nil
            }
        }
        stage.frame = recording.segments[s].frames[f]
    }

    func step(by delta: Int) {
        pause()
        seek(to: position + delta)
    }

    @ObservationIgnored private var visible = true
    @ObservationIgnored private var resumeWhenVisible = false

    func setVisible(_ value: Bool) {
        guard visible != value else { return }
        visible = value
        if !visible && isPlaying {
            pause()
            resumeWhenVisible = true
        } else if visible && resumeWhenVisible {
            resumeWhenVisible = false
            play()
        }
    }

    func play() {
        guard frameCount > 1, !isPlaying else { return }
        guard visible else { resumeWhenVisible = true; return }
        if position >= frameCount - 1 { seek(to: 0) }
        isPlaying = true
        stage?.isPaused = false
        playback = Task { [weak self] in
            var deadline = ContinuousClock.now
            while let self, self.isPlaying, !Task.isCancelled {
                guard self.position < self.frameCount - 1 else { self.pause(); return }
                // Integrate original timestamps instead of accumulating the
                // duration of UI work on every tick. At 120 Hz present the
                // newest due sample at display rate, never blend across cuts.
                let start = self.position
                var target = start
                let nextPresentation = deadline + .seconds(1.0 / 60)
                repeat {
                    deadline += .seconds(self.interval(after: target) / max(self.speed, 0.05))
                    target += 1
                } while target < self.frameCount - 1 && target-start < 16 &&
                        deadline + .microseconds(1) < nextPresentation &&
                        self.recording.locate(target)?.frame != 0
                try? await Task.sleep(until: deadline, clock: .continuous)
                guard self.isPlaying, !Task.isCancelled else { return }
                if self.position == start { self.seek(to: target) }
                if self.position != target || deadline < .now - .milliseconds(100) { deadline = .now }
            }
        }
    }

    func pause() {
        resumeWhenVisible = false
        isPlaying = false
        playback?.cancel()
        playback = nil
    }

    func togglePlayback() { isPlaying ? pause() : play() }

    /// Seconds between frame `index` and the next, from their recorded times (bounded, for frames across segments).
    private func interval(after index: Int) -> Double {
        guard let (s, f) = recording.locate(index), let (s2, f2) = recording.locate(index + 1), s == s2 else { return 1.0 / 60 }
        let dt = recording.segments[s2].frames[f2].time - recording.segments[s].frames[f].time
        return dt.isFinite ? min(max(dt, 1.0 / 240), 0.25) : 1.0 / 60
    }
}
