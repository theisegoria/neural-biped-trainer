import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

enum MotionExample {
    static func write(in folder: URL, split: Bool = false) throws -> URL {
        let joint: [Double] = [0, 0, 0, 0, 0, 0, 1]
        let rest = Array(repeating: joint, count: 7).flatMap { $0 }
        var poses = [[Double]](), contacts = [Int]()
        for i in 0..<62 {
            var pose = rest
            pose[2] = Double(i) / 60 + (split && i >= 31 ? 900 : 0)
            let half = 0.175 * sin(Double(i - 1) * .pi / 30)
            pose[10] = sin(half)
            pose[13] = cos(half)
            poses.append(pose)
            contacts.append((1...12).contains(i) || i == 61 ? 1 : (29...42).contains(i) ? 2 : 0)
        }
        let json: [String: Any] = [
            "schema": "neural-motion.reference/1", "fps": 60, "units": "m", "up": "+Y", "forward": "+Z",
            "names": ["root","a","b","c","d","e","f"], "parents": [-1,0,1,2,0,4,5],
            "chains": ["leftLeg":[1,2,3], "rightLeg":[4,5,6]], "rest": rest,
            "clipEndExclusive": split ? [31,62] : [62], "poses": poses, "contacts": contacts
        ]
        let url = folder.appendingPathComponent("Test walk.nbref")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        return url
    }
}

@Suite struct MotionLibraryTests {
    private func expectRejected(_ replay: URL, matching stride: ReferenceStride, library: URL) {
        #expect(throws: BipedError.self) { try Recording.load(from: replay) }
        #expect(throws: BipedError.self) { try MotionReview(source: replay.appendingPathComponent("reference.nbref")) }
        #expect(throws: BipedError.self) { try MotionLibrary.draft(for: replay, matching: stride, in: library) }
        #expect(throws: BipedError.self) { try TrainingRun.validateDraft(in: replay) }
        #expect(LibraryScanner.scan(library).flatMap(\.runs).map(\.state) == [.reference])
    }

    @MainActor @Test func swappedEqualLengthTakeCannotDriveTheStageInspectorOrDraft() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let root = folder.url.appendingPathComponent("Library")
        let split = try MotionExample.write(in: folder.url, split: true)
        let replay = try MotionLibrary.importReplay(from: split, library: root)
        let local = replay.appendingPathComponent("reference.nbref")
        let original = try Data(contentsOf: local)
        let player = RecordingPlayer(), stage = StageModel()
        await player.load(run: replay, into: stage)
        #expect(player.frameCount == 62 && stage.frame != nil)
        // Changing the external source alone never invalidates the private copy.
        let other = try MotionExample.write(in: folder.url)
        let stride = try ReferenceStride(from: other)
        let review = try MotionReview(source: local)
        #expect(review.summary.contacts.count == 62 && review.summary.cuts == [31, 62])
        #expect(review.summary.stride == nil)
        try Data(contentsOf: other).write(to: local, options: .atomic)
        let raw = try ReferencePlayback.Summary(source: local)
        #expect(raw.contacts.count == 62 && raw.cuts == [62] && raw.stride == stride)
        expectRejected(replay, matching: stride, library: root)
        await player.load(run: replay, into: stage)
        #expect(player.frameCount == 0 && player.loadError != nil && stage.frame == nil)
        try original.write(to: local, options: .atomic)
        await player.load(run: replay, into: stage)
        #expect(player.frameCount == 62 && player.loadError == nil)
    }

    @Test func referenceChecksBothFilesAndTheRoleAgainAtDraftTime() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let root = folder.url.appendingPathComponent("Library")
        let source = try MotionExample.write(in: folder.url)
        let replay = try MotionLibrary.importReplay(from: source, library: root)
        let local = replay.appendingPathComponent("reference.nbref")
        let stride = try #require(try MotionReview(source: local).summary.stride)
        let frames = RunLayout.url(RunLayout.recording, in: replay)
        let sidecar = frames.appendingPathExtension("index.json")
        let index = try FormatsJSON.read(RecordingIndex.self, from: sidecar)
        try #require(index.evidence != nil)
        for field in ["role", "engine", "source", "recording"] {
            var wrong = index
            switch field {
            case "role": wrong.evidence?.role = "policy"
            case "engine": wrong.evidence?.engine = "physics"
            case "source": wrong.evidence?.sourceSHA256 = String(repeating: "0", count: 64)
            default: wrong.evidence?.recordingSHA256 = nil
            }
            try FormatsJSON.write(wrong, to: sidecar)
            expectRejected(replay, matching: stride, library: root)
        }
        try Data("broken".utf8).write(to: sidecar)
        expectRejected(replay, matching: stride, library: root)
        try FileManager.default.removeItem(at: sidecar)
        try FileManager.default.createSymbolicLink(at: sidecar, withDestinationURL: replay.appendingPathComponent("missing.json"))
        expectRejected(replay, matching: stride, library: root)
        try FileManager.default.removeItem(at: sidecar)
        try FormatsJSON.write(index, to: sidecar)
        // The guide alone does not identify the reviewed source.
        let original = try Data(contentsOf: source)
        try (original + Data([10])).write(to: local, options: .atomic)
        #expect(try ReferenceStride(from: local) == stride)
        expectRejected(replay, matching: stride, library: root)
        try original.write(to: local, options: .atomic)
        let recording = try Data(contentsOf: frames)
        try (recording + Data([0])).write(to: frames, options: .atomic)
        expectRejected(replay, matching: stride, library: root)
        try recording.write(to: frames, options: .atomic)
        try FileManager.default.removeItem(at: local)
        expectRejected(replay, matching: stride, library: root)
    }

    @Test func legacyReplaysWithoutEvidenceRemainPortable() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let root = folder.url.appendingPathComponent("Library")
        let source = try MotionExample.write(in: folder.url)
        let original = try MotionLibrary.importReplay(from: source, library: root)
        let replay = original.deletingLastPathComponent().appendingPathComponent("Moved")
        try FileManager.default.moveItem(at: original, to: replay)
        let local = replay.appendingPathComponent("reference.nbref")
        let stride = try ReferenceStride(from: source)
        let sidecar = RunLayout.url(RunLayout.recording, in: replay).appendingPathExtension("index.json")
        var index = try FormatsJSON.read(RecordingIndex.self, from: sidecar)
        for state in ["moved", "legacy", "unindexed"] {
            if state == "legacy" {
                index.evidence = nil
                try FormatsJSON.write(index, to: sidecar)
            } else if state == "unindexed" {
                try FileManager.default.removeItem(at: sidecar)
            }
            #expect(try Recording.load(from: replay).frameCount == 62)
            #expect(try MotionReview(source: local).summary.stride == stride)
            let draft = try MotionLibrary.draft(for: replay, matching: stride, in: root)
            #expect(RunConfigurationMapping.read(from: draft)?.referenceStride == stride)
        }
    }

    @Test func portableDraftKeepsTheReplayIntact() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let source = try MotionExample.write(in: folder.url)
        let root = folder.url.appendingPathComponent("Library")
        let replay = try MotionLibrary.importReplay(from: source, library: root)
        let copy = try MotionLibrary.importReplay(from: source, library: root)
        #expect(replay != copy)
        #expect(LibraryScanner.scan(root).flatMap(\.runs).map(\.state) == [.reference, .reference])
        let backup = try Data(contentsOf: source)
        try FileManager.default.removeItem(at: source)
        let saved = replay.appendingPathComponent("reference.nbref")
        let recording = RunLayout.url(RunLayout.recording, in: replay)
        let original = try Data(contentsOf: recording)
        let index = try FormatsJSON.read(RecordingIndex.self, from: recording.appendingPathExtension("index.json"))
        #expect(index.path == recording.path)
        #expect(try Recording.load(from: replay).frameCount == 62)
        #expect(throws: (any Error).self) { try TrainingRun.validateDraft(in: replay) }
        let info = try MotionReview(source: saved)
        #expect(info.summary.strideFrames == 1..<61)
        #expect(info.bands == [[1..<13, 61..<62], [29..<43]])
        let stride = try #require(info.summary.stride)
        let draft = try MotionLibrary.draft(for: replay, matching: stride, in: root)
        #expect(draft.deletingLastPathComponent() == replay.deletingLastPathComponent())
        #expect(RunConfigurationMapping.isEditableDraft(in: draft))
        try RunConfigurationMapping.prepareDraft(in: draft)
        var settings = try #require(RunConfigurationMapping.read(from: draft))
        #expect(settings.referenceStride == stride)
        settings.curriculum.restoreStageBest = true
        settings.gaitClock = .init()
        try RunConfigurationMapping.write(settings, to: draft)
        #expect(RunConfigurationMapping.isEditableDraft(in: draft))
        let trained = try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: draft))
        #expect(trained.ppo.network.observationCount == 130)
        #expect(trained.environment.withoutPerturbations().referenceStride == nil)
        #expect(trained.environment.withoutPerturbations().gaitClock != nil)
        #expect(trained.curriculum.compactMap(\.demotion).map(\.restoreStageBest) == [true, true])
        #expect(try Data(contentsOf: recording) == original)
        #expect(try Data(contentsOf: saved) == backup)
        #expect(!TrainingRun.isReferencePlayback(in: draft))
        #expect(try RunConfigurationMapping.configuration(.init()).environment.gaitClock == nil)
        #expect(try RunConfigurationMapping.configuration(.init()).ppo.network.observationCount == 126)
    }

    @Test(arguments: ReferencePlayback.characters)
    func replayAndDraftUseTheActualBody(_ name: String) throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let root = folder.url.appendingPathComponent("Library")
        let source = try MotionExample.write(in: folder.url)
        let replay = try MotionLibrary.importReplay(from: source, library: root, character: name)
        let stride = try ReferenceStride(from: source)
        let start = try ReferenceInitialisation(probability: 1).filled(from: source, character: name)
        #expect(start.frames?.isEmpty == false)
        let draft = try MotionLibrary.draft(for: replay, matching: stride, in: root)
        #expect(RunConfigurationMapping.character(in: draft) == name)
        #expect(RunConfigurationMapping.character(in: replay) == name)
        try FileManager.default.removeItem(at: source)
        try RunConfigurationMapping.prepareDraft(in: draft)
        let config = try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: draft))
        let expected = try RunConfiguration.defaults(character: .builtIn(name: name, options: [:]))
        #expect(config.ppo.network.observationCount == expected.ppo.network.observationCount)
        #expect(config.ppo.network.actionCount == expected.ppo.network.actionCount)
        #expect(config.environment.referenceStride == stride)
        #expect(try Recording.load(from: replay).frameCount == 62)
    }

    @Test func aCutBreaksTheStrideAndTravel() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let source = try MotionExample.write(in: folder.url)
        let stride = try ReferenceStride(from: source)
        let cut = try MotionExample.write(in: folder.url, split: true)
        let review = try MotionReview(source: cut)
        #expect(review.summary.stride == nil && review.summary.strideFrames == nil)
        #expect(review.summary.strideIssue != nil)
        #expect(review.bands[1] == [29..<31, 31..<43])
        #expect(abs(review.summary.distanceMetres - 1) < 0.0001)
        let root = folder.url.appendingPathComponent("Library")
        let replay = try MotionLibrary.importReplay(from: cut, library: root)
        #expect(throws: (any Error).self) { try MotionLibrary.draft(for: replay, matching: stride, in: root) }
        #expect(LibraryScanner.scan(root).flatMap(\.runs).count == 1)
        try Data("{}".utf8).write(to: cut)
        #expect(throws: (any Error).self) { try MotionLibrary.importReplay(from: cut, library: root) }
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).count == 1)
    }

    @Test @MainActor func importSelectsASafeReplayAndDraft() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let source = try MotionExample.write(in: folder.url)
        let studio = StudioModel(library: RunLibrary(root: folder.url, watch: false), settings: AppSettings(defaults: scratchDefaults()),
                                 queue: TrainingQueue(), helper: HelperClient(executable: { nil }, launcher: FakeLauncher()),
                                 viewerTransport: { _ in FakeViewerTransport([]) })
        await studio.importReference(source)
        let replay = try #require(studio.currentRun)
        #expect(replay.state == .reference)
        #expect(await eventually { studio.player.frameCount == 62 && studio.session?.isLoaded == true })
        #expect(RunCommand.allCases.allSatisfy { !studio.availability($0).isEnabled })
        let stride = try ReferenceStride(from: source)
        await studio.draftMatching(stride, replay: replay.url)
        #expect(studio.currentRun?.state == .draft)
        #expect(await eventually { studio.editable?.settings.referenceStride == stride })
        #expect(studio.availability(.train).isEnabled)
        #expect(studio.errors.isEmpty)
        studio.selection = []
    }
}
