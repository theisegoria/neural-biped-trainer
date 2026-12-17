import Foundation
import NeuralBipedKit

/// A project's saved configuration: the settings its next run starts from. Stored as `project.json` in the project's
/// folder in the library, beside the project's runs.
struct ProjectDocument: Codable, Sendable, Equatable {
    static let schema = "neural-biped-studio-project/1"
    static let fileName = "project.json"

    var schema: String = ProjectDocument.schema
    var name: String
    var settings: StudioRunSettings
    var notes: String = ""
    var character: String?

    mutating func setCharacter(_ name: String?) throws {
        if let name, CharacterRegistry.named(name) == nil {
            throw BipedError(String(localized: "Unknown built-in character."), recovery: CharacterRegistry.names.joined(separator: ", "))
        }
        character = name
    }

    init(name: String, settings: StudioRunSettings = StudioRunSettings(), notes: String = "") {
        self.name = name
        self.settings = settings
        self.notes = notes
    }

    static func url(in project: URL) -> URL { project.appendingPathComponent(fileName) }

    /// The project document in `project`, or a default one named after the folder if there is none (or it cannot
    /// be read).
    static func read(from project: URL) -> ProjectDocument {
        let fallback = ProjectDocument(name: project.lastPathComponent)
        guard let data = try? Data(contentsOf: url(in: project)),
              let document = try? FormatsJSON.decoder().decode(ProjectDocument.self, from: data),
              document.schema == schema else { return fallback }
        return document
    }

    func write(to project: URL) throws {
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        var data = try FormatsJSON.prettyEncoder().encode(self)
        data.append(0x0A)
        try FormatsJSON.writeAtomically(data, to: Self.url(in: project))
    }
}

/// Creating, duplicating and removing run folders. Every function does file I/O and is called off the main thread.
enum RunFolders {
    /// A new run folder in `project`, named by date ("2026-12-07 14.32.05"), holding `run.json` for `settings`.
    static func createRun(in project: URL, settings: StudioRunSettings, now: Date = Date(),
                          character override: String? = nil) throws -> URL {
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd HH.mm.ss"
        let base = formatter.string(from: now)
        var url = project.appendingPathComponent(base, isDirectory: true)
        var suffix = 2
        while FileManager.default.fileExists(atPath: url.path) {
            url = project.appendingPathComponent("\(base) \(suffix)", isDirectory: true)
            suffix += 1
        }
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        do {
            let character = override ?? ProjectDocument.read(from: project).character ?? RunConfigurationMapping.defaultCharacter
            try RunConfigurationMapping.write(settings, to: url, character: character)
        } catch {
            try? FileManager.default.removeItem(at: url)
            throw error
        }
        return LibraryScanner.canonical(url)
    }

    /// Stage a single recoverable Trash item. Restore moved files if the system rejects the operation.
    static func startOver(_ run: URL, trashItem: (URL) throws -> Void = { _ = try trash($0) }) throws {
        guard !TrainingRun.isReferencePlayback(in: run) else {
            throw BipedError(String(localized: "This motion reference is for replay only. Create a separate run for training."))
        }
        let fm = FileManager.default
        let checkpoints = RunLayout.url(RunLayout.checkpoints, in: run)
        let entries = fm.fileExists(atPath: checkpoints.path) ? try fm.contentsOfDirectory(atPath: checkpoints.path) : []
        guard !entries.contains(where: { $0.hasSuffix(".nbcheckpoint") }) else {
            throw BipedError(String(localized: "This run has a checkpoint."), recovery: String(localized: "Choose Resume to continue training."))
        }
        let names = [RunLayout.status, RunLayout.metrics, RunLayout.interventions, RunLayout.log, "preflight.json",
                     RunLayout.checkpoints, RunLayout.evaluations, RunLayout.recording, RunLayout.recording + ".index.json"]
        let staging = run.appendingPathComponent(".previous-run-" + UUID().uuidString)
        try fm.createDirectory(at: staging, withIntermediateDirectories: false)
        var moved: [URL] = []
        do {
            for name in names {
                let file = RunLayout.url(name, in: run)
                guard fm.fileExists(atPath: file.path) else { continue }
                try fm.moveItem(at: file, to: staging.appendingPathComponent(name))
                moved.append(file)
            }
            try trashItem(staging)
        } catch {
            for file in moved.reversed() { try fm.moveItem(at: staging.appendingPathComponent(file.lastPathComponent), to: file) }
            try fm.removeItem(at: staging)
            throw error
        }
    }

    /// A new project folder named `name` (made unique) with a default project document.
    static func createProject(named name: String, in library: URL) throws -> URL {
        let clean = name.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let base = clean.isEmpty ? String(localized: "Untitled Project") : clean
        var url = library.appendingPathComponent(base, isDirectory: true)
        var suffix = 2
        while FileManager.default.fileExists(atPath: url.path) {
            url = library.appendingPathComponent("\(base) \(suffix)", isDirectory: true)
            suffix += 1
        }
        try ProjectDocument(name: url.lastPathComponent).write(to: url)
        return url
    }

    /// Moves a run folder to the Trash (recoverable), and returns where it went.
    @discardableResult
    static func trash(_ run: URL) throws -> URL? {
        var resulting: NSURL?
        try FileManager.default.trashItem(at: run, resultingItemURL: &resulting)
        return resulting as URL?
    }
}
