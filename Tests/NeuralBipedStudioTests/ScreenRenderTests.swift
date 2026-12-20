import AppKit
import Foundation
import SwiftUI
import Testing
@testable import NeuralBipedStudio

/// Renders the main screens offscreen with sample data, in light and dark, and writes PNGs to `NBS_RENDER_SCREENS`
/// (or `$TMPDIR/nbs-screens`). The hosting view is never put in a window, and glass is drawn flat, so this needs no
/// window server session beyond AppKit's drawing.
@MainActor
@Suite("Screen renders", .serialized, .timeLimit(.minutes(2)))
struct ScreenRenderTests {
    static let output: URL = {
        if let path = ProcessInfo.processInfo.environment["NBS_RENDER_SCREENS"], !path.isEmpty { return URL(fileURLWithPath: path, isDirectory: true) }
        return FileManager.default.temporaryDirectory.appendingPathComponent("nbs-screens", isDirectory: true)
    }()

    /// A studio over the sample library with `runName` selected and loaded.
    private func studio(selecting runName: String?, in folder: TemporaryFolder) async throws -> StudioModel {
        try SampleRuns.writeLibrary(at: folder.url)
        let studio = StudioModel(library: RunLibrary(root: folder.url, watch: false), settings: AppSettings(defaults: scratchDefaults()),
                                 queue: TrainingQueue(), helper: HelperClient(executable: { nil }, launcher: FakeLauncher()),
                                 viewerTransport: { _ in FakeViewerTransport([]) })
        await studio.library.rescan()
        if let runName {
            let run = try #require(studio.library.runs.first { $0.name == runName })
            studio.selection = [.run(run.id)]
            _ = await eventually { studio.session?.isLoaded == true && studio.editable != nil }
        }
        studio.player.show(SampleRuns.recording(), on: studio.stage)
        return studio
    }

    private func render(_ name: String, size: CGSize, @ViewBuilder content: () -> some View) throws -> URL {
        try FileManager.default.createDirectory(at: Self.output, withIntermediateDirectories: true)
        var last: URL?
        for scheme in [ColorScheme.light, .dark] {
            let view = content()
                .environment(\.drawsGlass, false)
                .environment(\.colorScheme, scheme)
                .frame(width: size.width, height: size.height)
                .background(Color(nsColor: .windowBackgroundColor))
            let host = NSHostingView(rootView: view)
            host.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
            host.frame = CGRect(origin: .zero, size: size)
            host.layoutSubtreeIfNeeded()
            let bitmap = try #require(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let png = try #require(bitmap.representation(using: .png, properties: [:]))
            let url = Self.output.appendingPathComponent("\(name)-\(scheme == .dark ? "dark" : "light").png")
            try png.write(to: url)
            #expect(png.count > 2_000, "\(name) rendered something")
            last = url
        }
        return try #require(last)
    }

    @Test("Main window on a training run")
    func mainWindow() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let studio = try await studio(selecting: "2026-12-07 13.05.02", in: folder)
        _ = try render("main-window", size: CGSize(width: 1360, height: 840)) {
            ContentView().environment(studio)
        }
    }

    /// The stage's floating controls must not set the window's minimum size. The project card once asked for 1,460
    /// points at the narrowest width, so the window was laid out taller than the screen, with the sidebar rows and
    /// the inspector tabs pushed out of view.
    @Test("The stage fits the window's minimum height whatever is selected")
    func stageFitsMinimumHeight() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let studio = try await studio(selecting: nil, in: folder)
        let run = try #require(studio.library.runs.first { $0.name == "2026-12-07 09.12.40" })
        for selection: Set<SidebarItem> in [[], [.project("Walking")], [.run(run.id)]] {
            studio.selection = selection
            _ = await eventually { selection.isEmpty || studio.editable != nil }
            let host = NSHostingController(rootView: StageWorkspace().environment(studio).environment(\.drawsGlass, false))
            let minimum = host.sizeThatFits(in: CGSize(width: 10, height: 10))
            #expect(minimum.height <= 640, "\(selection): the stage asks for \(minimum.height) points of height")
            // 960 wide at least, less the widest sidebar (360) and inspector (480).
            #expect(minimum.width <= 120, "\(selection): the stage asks for \(minimum.width) points of width")
        }
        studio.selection = [.project("Walking")]
        studio.inspectorTab = .setup
        _ = try render("main-window-project", size: CGSize(width: 1394, height: 884)) { ContentView().environment(studio) }
    }

    @Test("Inspector tabs")
    func inspectorTabs() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let finished = try await studio(selecting: "2026-12-07 09.12.40", in: folder)
        _ = try render("inspector-training", size: CGSize(width: 360, height: 1100)) { TrainingTab().environment(finished) }
        _ = try render("inspector-evaluation", size: CGSize(width: 360, height: 900)) { EvaluationTab().environment(finished) }
        _ = try render("inspector-export", size: CGSize(width: 360, height: 700)) { ExportTab().environment(finished) }

        let draftFolder = try TemporaryFolder()
        defer { draftFolder.cleanUp() }
        let draft = try await studio(selecting: "2026-12-07 15.40.18", in: draftFolder)
        _ = try render("inspector-setup", size: CGSize(width: 360, height: 1400)) { SetupTab().environment(draft) }
    }

    @Test("Welcome, queue, pre-flight and comparison")
    func otherScreens() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let studio = try await studio(selecting: nil, in: folder)
        _ = try render("welcome", size: CGSize(width: 1000, height: 720)) { WelcomeView().environment(studio) }

        let walking = folder.url.appendingPathComponent("Walking")
        studio.queue.add(project: walking, overrides: JobOverrides(seed: 2))
        studio.queue.add(project: folder.url.appendingPathComponent("Turning"), overrides: JobOverrides(totalSteps: 50_000_000))
        studio.queue.update(studio.queue.jobs[0].id) { $0.state = .running }
        _ = try render("queue", size: CGSize(width: 720, height: 420)) { QueueWindow().environment(studio) }

        let report = PreflightReport(checks: await LocalPreflight(helper: { nil }).check(StudioRunSettings(), library: folder.url))
        studio.preflight = PreflightRequest(plan: .newRun(project: walking, settings: StudioRunSettings()), report: report)
        _ = try render("preflight", size: CGSize(width: 560, height: 420)) { PreflightSheet().environment(studio) }

        let runs = studio.library.runs.filter { $0.project == "Walking" && $0.state != .draft }
        _ = try render("compare", size: CGSize(width: 1100, height: 1000)) { CompareView(runs: runs) }
    }

    @Test("Experiment pair against its control")
    func experiment() async throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        let studio = try await studio(selecting: nil, in: folder)
        let control = folder.url.appendingPathComponent("trials/control", isDirectory: true)
        let arm = folder.url.appendingPathComponent("trials/recovery", isDirectory: true)
        try TrialFixtures.writePair(at: control, summaries: [0: TrialFixtures.controlSummary,
                                                             1: TrialFixtures.summary(TrialFixtures.controlSummary, seed: 1)])
        try TrialFixtures.writePair(at: arm, summaries: [0: TrialFixtures.recoverySummary])
        let comparison = TrialFixtures.comparison.replacingOccurrences(of: "/trials/control", with: control.path)
            .replacingOccurrences(of: "/trials/recovery", with: arm.path)
        try Data(comparison.utf8).write(to: arm.appendingPathComponent("comparison.json"))
        await studio.library.rescan()
        let pair = try #require(studio.library.experiments.first { $0.name == "recovery" })
        studio.selection = [.experiment(pair.id)]
        #expect(studio.currentExperiment == pair)
        #expect(studio.currentRun == nil && studio.currentProject == nil)
        _ = try render("experiment", size: CGSize(width: 1100, height: 900)) { ExperimentView(pair: pair) }
        // A List does not draw into an offscreen bitmap, so the sidebar rows are rendered on their own.
        #expect(studio.library.visibleExperiments.map(\.name) == ["control", "recovery"])
        _ = try render("sidebar-experiments", size: CGSize(width: 280, height: 120)) {
            VStack(alignment: .leading, spacing: Theme.Space.medium) {
                ForEach(studio.library.visibleExperiments) { ExperimentRow(pair: $0) }
            }
            .padding(Theme.Space.medium)
        }
        let solo = try #require(studio.library.experiments.first { $0.name == "control" })
        _ = try render("experiment-solo", size: CGSize(width: 1100, height: 700)) { ExperimentView(pair: solo) }
    }
}
