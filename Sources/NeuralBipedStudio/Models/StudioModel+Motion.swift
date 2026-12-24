import Foundation
import NeuralBipedKit

/// Import into a new project. Nothing appears in the library until all files are readable.
enum MotionLibrary {
    static func importReplay(from source: URL, library: URL, character: String = CharacterRegistry.defaultName) throws -> URL {
        let fm = FileManager.default
        let accessed = source.startAccessingSecurityScopedResource()
        defer { if accessed { source.stopAccessingSecurityScopedResource() } }
        try fm.createDirectory(at: library, withIntermediateDirectories: true)
        let stage = library.appendingPathComponent(".motion-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: stage) }
        let title = source.deletingPathExtension().lastPathComponent
            .replacingOccurrences(of: ":", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        var base = "Motion"
        if !title.isEmpty, title.utf8.count <= 180 { base += " · " + title }
        var project = library.appendingPathComponent(base, isDirectory: true)
        var suffix = 2
        while fm.fileExists(atPath: project.path) {
            project = library.appendingPathComponent("\(base) \(suffix)", isDirectory: true)
            suffix += 1
        }
        let replay = stage.appendingPathComponent("Reference", isDirectory: true)
        let final = LibraryScanner.canonical(project.appendingPathComponent("Reference", isDirectory: true))
        try ReferencePlayback.write(source: source, folder: replay, character: character)
        let index = RunLayout.url(RunLayout.recording, in: replay).appendingPathExtension("index.json")
        var manifest = try FormatsJSON.read(RecordingIndex.self, from: index)
        manifest.path = RunLayout.url(RunLayout.recording, in: final).path
        try FormatsJSON.write(manifest, to: index)
        try ProjectDocument(name: project.lastPathComponent).write(to: stage)
        try fm.moveItem(at: stage, to: project)
        return final
    }

    static func draft(for replay: URL, matching stride: ReferenceStride, in library: URL, character: String? = nil) throws -> URL {
        let project = replay.deletingLastPathComponent()
        let root = LibraryScanner.canonical(library)
        let owner = LibraryScanner.canonical(project)
        guard owner.path == root.path || LibraryScanner.canonical(owner.deletingLastPathComponent()).path == root.path,
              TrainingRun.isReferencePlayback(in: replay),
              try ReferenceStride(from: replay.appendingPathComponent("reference.nbref")) == stride else {
            throw BipedError(String(localized: "Select the reference again before creating a draft."))
        }
        var settings = StudioRunSettings()
        settings.referenceStride = stride
        // A CLI replay can be unfiled or live in a project with another character.
        // Never overwrite its configuration or change the project's defaults.
        let name = character ?? RunConfigurationMapping.character(in: replay) ?? CharacterRegistry.defaultName
        guard ReferencePlayback.supports(name) else { throw BipedError("Unsupported motion target.") }
        return try RunFolders.createRun(in: owner, settings: settings, character: name)
    }
}

extension StudioModel {
    func importReference(_ source: URL, character: String? = nil) async {
        guard !isBusy else { return }
        let root = library.root
        let selected = character ?? editable?.shownCharacter ?? CharacterRegistry.defaultName
        let target = ReferencePlayback.supports(selected) ? selected : CharacterRegistry.defaultName
        await openMotionResult {
            try MotionLibrary.importReplay(from: source, library: root, character: target)
        }
    }

    func draftMatching(_ stride: ReferenceStride, replay: URL, character: String? = nil) async {
        guard !isBusy, currentRun?.url == replay else { return }
        let root = library.root
        await openMotionResult {
            try MotionLibrary.draft(for: replay, matching: stride, in: root, character: character)
        }
    }

    private func openMotionResult(_ work: @escaping @Sendable () throws -> URL) async {
        let root = library.root
        let before = selection
        isBusy = true
        defer { isBusy = false }
        do {
            let url = try await Task.detached(priority: .userInitiated, operation: work).value
            guard library.root == root else { return }
            await library.rescan()
            guard library.root == root, selection == before else { return }
            selection = [.run(url.path)]
            inspectorTab = .setup
            showInspector = true
        } catch {
            report(StudioAlert(message: String(localized: "Could not prepare the motion reference."),
                               recovery: error.localizedDescription))
        }
    }
}
