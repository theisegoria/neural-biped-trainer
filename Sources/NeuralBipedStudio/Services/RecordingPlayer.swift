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
    /// Flat packet offsets for the fallback when the optional index is absent.
    var clockResets: [Int] = []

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
        var clockResets: [Int] = []
        var packet = 0
        while let bytes = try reader.next() {
            switch FramePacketKind.of(bytes) {
            case .header: segments.append(Segment(header: try FrameHeader(decoding: bytes), frames: []))
            case .frame where !segments.isEmpty:
                let frame = try FramePacket(decoding: bytes)
                if let previous = segments.last?.frames.last, frame.time <= previous.time {
                    clockResets.append(packet)
                }
                segments[segments.count - 1].frames.append(frame)
                packet += 1
            default: continue
            }
        }
        return Recording(segments: segments.filter { !$0.frames.isEmpty }, clockResets: clockResets)
    }

    static func load(from run: URL) throws -> Recording {
        let frames: Data
        let index: RecordingIndex?
        if TrainingRun.isReferencePlayback(in: run) {
            let replay = try MotionLibrary.Replay(in: run)
            frames = replay.recording
            index = replay.index
        } else {
            let url = RunLayout.url(RunLayout.recording, in: run)
            guard FileManager.default.fileExists(atPath: url.path) else { return Recording(segments: []) }
            frames = try Data(contentsOf: url, options: .mappedIfSafe)
            index = try? FormatsJSON.read(RecordingIndex.self, from: url.appendingPathExtension("index.json"))
            try index?.validateSource(frames)
        }
        var recording = try decode(frames)
        if let index {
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
    @ObservationIgnored private var shownStart: Int?

    @ObservationIgnored private var loadGeneration = 0
    /// The run's seeded height field, shown under the rough-ground scenario only: every other evaluation scenario is
    /// simulated on flat ground. `load(run:into:)` reads it from the run.
    @ObservationIgnored var terrain: SimulationOptions.HeightField?

    init() {}

    /// Motion references can contain many short clips sharing a single header.
    private func upperBound(_ count: Int, offset: (Int) -> Int) -> Int {
        var low = 0, high = count
        while low < high {
            let mid = low + (high - low) / 2
            if offset(mid) <= position { low = mid + 1 } else { high = mid }
        }
        return low
    }

    var currentScenario: RecordingIndex.Segment? {
        let entries = recording.scenarios
        let end = upperBound(entries.count) { entries[$0].firstPacket }
        return end == 0 ? nil : entries[end - 1]
    }

    /// Clip the scenario to its header. The index, when valid, takes
    /// precedence over inferred clock resets.
    private func takeRange(segment: Int, frame: Int, scenario: RecordingIndex.Segment?) -> Range<Int> {
        let start = position - frame
        let end = start + recording.segments[segment].frames.count
        if let scenario {
            let first = scenario.firstPacket
            return max(start, first)..<min(end, first + scenario.packetCount)
        }
        let resets = recording.clockResets
        let next = upperBound(resets.count) { resets[$0] }
        let first = next == 0 ? start : max(start, resets[next - 1])
        return first..<(next == resets.count ? end : min(end, resets[next]))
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
        shownStart = nil
        terrain = nil
        stage = nil
    }

    var frameCount: Int { recording.frameCount }

    /// Elapsed time since the current take began.
    var currentTime: Double {
        guard let (s, f) = recording.locate(position) else { return 0 }
        let frames = recording.segments[s].frames
        let first = takeRange(segment: s, frame: f, scenario: currentScenario).lowerBound - (position - f)
        return frames[f].time - frames[first].time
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
        shownStart = nil
        position = 0
        seek(to: 0)
    }

    func seek(to index: Int) {
        guard frameCount > 0, let stage else { position = 0; return }
        position = min(max(index, 0), frameCount - 1)
        guard let (s, f) = recording.locate(position) else { return }
        let scenario = currentScenario
        let range = takeRange(segment: s, frame: f, scenario: scenario)
        if shownSegment != s {
            stage.header = recording.segments[s].header
            shownSegment = s
        }
        if shownStart != range.lowerBound {
            stage.beginReplaySegment()
            shownStart = range.lowerBound
            if let route = scenario?.terrain {
                stage.showSurface(try? TerrainSurface(route))
            } else {
                stage.stairBoxes = []
                stage.terrain = scenario?.scenario == EvaluationSuite.roughGroundScenario ? terrain : nil
            }
        }
        stage.frame = recording.segments[s].frames[f]
        if position == range.upperBound - 1 { stage.markReplayEndpoint() }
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
                let (target, delay) = self.nextPresentation()
                if self.stage?.isReplayEndpoint == true { deadline = .now }
                deadline += delay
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

    /// Present both sides of a cut. Scenario clocks can restart, continue
    /// or jump even when a single header covers the entire recording.
    func nextPresentation() -> (index: Int, delay: Duration) {
        guard let (s, f) = recording.locate(position) else { return (position, .zero) }
        let frames = recording.segments[s].frames
        let range = takeRange(segment: s, frame: f, scenario: currentScenario)
        let remaining = range.upperBound - position
        let speed = max(self.speed, 0.05)
        if remaining == 1 {
            guard position + 1 < frameCount else { return (position, .zero) }
            // Reserve a full 60 Hz tick even for a one-packet take at 2×.
            return (position + 1, .seconds(1.0 / 60 / min(speed, 1)))
        }
        var advance = 0
        var delay = Duration.zero
        repeat {
            let i = f + advance
            let dt = frames[i + 1].time - frames[i].time
            let interval = dt.isFinite ? min(max(dt, 1.0 / 240), 0.25) : 1.0 / 60
            delay += .seconds(interval / speed)
            advance += 1
        } while advance < min(16, remaining - 1) &&
                delay + .microseconds(1) < .seconds(1.0 / 60)
        if position == range.lowerBound { delay = max(delay, .seconds(1.0 / 60)) }
        return (position + advance, delay)
    }
}
