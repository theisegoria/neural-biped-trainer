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
