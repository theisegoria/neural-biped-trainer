import Foundation
import NeuralBipedKit
import Testing
@testable import NeuralBipedStudio

@MainActor
@Suite("Run library")
struct LibraryTests {
    @Test("A project named Unfiled cannot absorb loose runs or redirect the current selection")
    func unfiledProjectCollision() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let root = folder.url
        let loose = root.appendingPathComponent("loose run")
        try SampleRuns.writeRun(at: loose, state: .finished, updates: 10)
        let library = RunLibrary(root: root, watch: false)
        let studio = StudioModel(library: library, settings: AppSettings(defaults: scratchDefaults()),
                                 queue: TrainingQueue(), helper: HelperClient(executable: { nil }, launcher: FakeLauncher()),
                                 viewerTransport: { _ in FakeViewerTransport([]) })
        await library.rescan()
        let initial = try #require(library.projects.first)
        let name = LibraryScanner.looseProjectName
        #expect(initial.name == name)
        studio.selection = [.project(initial.id)]
        defer { studio.selection = [] }

        // The group label is localized. A library copied from another Mac can
        // already contain that name, including the first disambiguating suffix.
        let named = root.appendingPathComponent(name, isDirectory: true)
        let another = root.appendingPathComponent(name + " 2", isDirectory: true)
        try ProjectDocument(name: name).write(to: named)
        try ProjectDocument(name: another.lastPathComponent).write(to: another)
        try SampleRuns.writeRun(at: named.appendingPathComponent("inside"), state: .finished, updates: 10)
        await library.rescan()
        #expect(Set(library.visibleProjects.map(\.id)).count == 3)
        #expect(Set(library.visibleProjects.map(\.name)).count == 3)
        #expect(studio.currentProject?.url == root)
        #expect(studio.currentProject?.runs.map(\.name) == ["loose run"])
        let project = try #require(library.projects.first { $0.url == named })
        #expect(project.name == name && project.runs.map(\.name) == ["inside"])
        studio.selection = [.project(project.id)]
        #expect(studio.currentProject?.url == named)
        let looseRun = try #require(library.runs.first { $0.name == "loose run" })
        studio.selection = [.run(looseRun.id)]
        #expect(studio.currentProject?.url == root)
        await library.refresh(paths: [loose.appendingPathComponent("status.json").path])
        #expect(studio.currentProject?.runs.map(\.name) == ["loose run"])
    }

    @Test("Scanning groups runs by project, with loose runs under Unfiled")
    func scanGroups() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        try SampleRuns.writeLibrary(at: folder.url)
        try SampleRuns.writeRun(at: folder.url.appendingPathComponent("loose run"), state: .finished, updates: 10)
        try FileManager.default.createDirectory(at: folder.url.appendingPathComponent("Walking/not a run"), withIntermediateDirectories: true)

        let projects = LibraryScanner.scan(folder.url)
        let names = Set(projects.map(\.name))
        #expect(names == ["Walking", "Turning", LibraryScanner.looseProjectName])
        let walking = try #require(projects.first { $0.name == "Walking" })
        #expect(walking.runs.count == 3)
        let states = Dictionary(uniqueKeysWithValues: walking.runs.map { ($0.name, $0.state) })
        #expect(states["2026-12-07 09.12.40"] == .finished)
        #expect(states["2026-12-07 13.05.02"] == .training)
        #expect(states["2026-12-07 15.40.18"] == .draft)
    }

    @Test("A live status that stopped updating reads as interrupted")
    func staleStatus() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let run = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("P/r"), state: .training, updates: 5)
        let summary = LibraryScanner.summarize(run, project: "P", now: Date().addingTimeInterval(RunDisplayState.staleAfter + 5))
        #expect(summary.state == .interrupted)
        #expect(LibraryScanner.summarize(run, project: "P", now: Date()).state == .training)

        // An evaluation writes no status until it ends, so it is given longer.
        let evaluating = try SampleRuns.writeRun(at: folder.url.appendingPathComponent("P/e"), state: .evaluating, updates: 5)
        #expect(LibraryScanner.summarize(evaluating, project: "P", now: Date().addingTimeInterval(120)).state == .evaluating)
        let longAfter = Date().addingTimeInterval(RunDisplayState.staleAfterWhileEvaluating + 5)
        #expect(LibraryScanner.summarize(evaluating, project: "P", now: longAfter).state == .interrupted)
    }

    @Test("Sorting by name, newest and best score; search filters runs and projects")
    func sortingAndSearch() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        try SampleRuns.writeLibrary(at: folder.url)
        let library = RunLibrary(root: folder.url, watch: false)
        await library.rescan()

        library.sortOrder = .name
        let walking = try #require(library.visibleProjects.first { $0.name == "Walking" })
        #expect(walking.runs.map(\.name) == walking.runs.map(\.name).sorted())

        library.sortOrder = .bestScore
        let byScore = try #require(library.visibleProjects.first { $0.name == "Walking" }).runs
        #expect(byScore.first?.name == "2026-12-07 09.12.40")

        library.searchText = "18.22"
        #expect(library.visibleProjects.map(\.name) == ["Turning"])
        #expect(library.visibleProjects.first?.runs.count == 1)
        library.searchText = "walking"
        #expect(library.visibleProjects.map(\.name) == ["Walking"])
        #expect(library.visibleProjects.first?.runs.count == 3)
    }

    @Test("Refreshing a changed run re-reads only that run; an unknown path rescans")
    func refreshPaths() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        try SampleRuns.writeLibrary(at: folder.url)
        let library = RunLibrary(root: folder.url, watch: false)
        await library.rescan()
        let run = folder.url.appendingPathComponent("Walking/2026-12-07 15.40.18")
        #expect(library.runs.first { $0.url.path == run.path }?.state == .draft)

        try SampleRuns.writeRun(at: run, state: .training, updates: 3)
        await library.refresh(paths: [RunLayout.url(RunLayout.status, in: run).path])
        #expect(library.runs.first { $0.url.path == run.path }?.state == .training)

        let added = folder.url.appendingPathComponent("Turning/new run")
        try SampleRuns.writeRun(at: added, state: .finished, updates: 2)
        await library.refresh(paths: [added.path])
        #expect(library.runs.contains { $0.url.path == added.path })
    }

    @Test("Enclosing run of a nested path")
    func enclosingRun() {
        let known = ["/lib/P/r1": "P", "/lib/P/r2": "P"]
        #expect(RunLibrary.enclosingRun(of: "/lib/P/r1/evaluations/3.json", in: known) == "/lib/P/r1")
        #expect(RunLibrary.enclosingRun(of: "/lib/P/r2", in: known) == "/lib/P/r2")
        #expect(RunLibrary.enclosingRun(of: "/lib/P/r3/status.json", in: known) == nil)
    }

    @Test("The watcher picks up a new run written while watching", .timeLimit(.minutes(1)))
    func liveUpdates() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        try SampleRuns.writeLibrary(at: folder.url)
        let library = RunLibrary(root: folder.url, watch: true)
        library.start()
        #expect(await eventually { library.hasScanned })
        let before = library.runs.count
        try SampleRuns.writeRun(at: folder.url.appendingPathComponent("Turning/live"), state: .training, updates: 4)
        #expect(await eventually(timeout: .seconds(10)) { library.runs.count == before + 1 })
        let live = folder.url.appendingPathComponent("Turning/live")
        try SampleRuns.writeRun(at: live, state: .finished, updates: 8)
        #expect(await eventually(timeout: .seconds(10)) { library.runs.first { $0.url.path == live.path }?.state == .finished })
    }
}
