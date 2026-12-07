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
    static func createRun(in project: URL, settings: StudioRunSettings, now: Date = Date()) throws -> URL {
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
        try RunConfigurationMapping.write(settings, to: url)
        return LibraryScanner.canonical(url)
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
