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

    static var unreadable: BipedError {
        BipedError(String(localized: "This project cannot be edited or used for training. Check project.json or open it in the version that saved it."))
    }

    static var changed: BipedError {
        BipedError(String(localized: "The project settings changed. Select the project again before editing or starting a run."))
    }

    /// A loose run group or a folder made outside Studio may have no project.json.
    /// A missing project folder, an unreadable file and a newer schema are different.
    static func stored(in project: URL) throws -> ProjectDocument? {
        let fm = FileManager.default
        guard let folder = try? fm.attributesOfItem(atPath: project.path),
              folder[.type] as? FileAttributeType == .typeDirectory else { throw unreadable }
        let file = url(in: project)
        let attributes: [FileAttributeKey: Any]
        do {
            attributes = try fm.attributesOfItem(atPath: file.path)
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile {
            return nil
        } catch { throw unreadable }
        guard attributes[.type] as? FileAttributeType == .typeRegular,
              let data = try? Data(contentsOf: file),
              let document = try? FormatsJSON.decoder().decode(Self.self, from: data),
              document.schema == schema,
              document.character.map({ CharacterRegistry.named($0) != nil }) ?? true,
              let encoded = try? FormatsJSON.compactEncoder().encode(document),
              let source = try? JSONSerialization.jsonObject(with: data),
              let output = try? JSONSerialization.jsonObject(with: encoded),
              represented(source, by: output) else { throw unreadable }
        return document
    }

    /// Codable silently skips unfamiliar fields, including inside a stride or settings.
    /// Check keys recursively without comparing JSON formatting or floating-point spellings.
    private static let nullableFields: Set<[String]> = [
        ["character"], ["settings", "referenceStride"], ["settings", "gaitClock"],
        ["settings", "task", "senseTerrain"], ["settings", "task", "layoutSeed"],
        ["settings", "curriculum", "restoreStageBest"]
    ]

    private static func represented(_ source: Any, by output: Any, path: [String] = []) -> Bool {
        if let fields = source as? [String: Any] {
            guard let saved = output as? [String: Any] else { return false }
            return fields.allSatisfy { key, value in
                // Synthesized encoders omit nil optionals even when the input spelled out null.
                let child = path + [key]
                guard let counterpart = saved[key] else { return value is NSNull && nullableFields.contains(child) }
                return represented(value, by: counterpart, path: child)
            }
        }
        if let elements = source as? [Any] {
            guard let saved = output as? [Any], saved.count == elements.count else { return false }
            return zip(elements, saved).allSatisfy { represented($0.0, by: $0.1, path: path) }
        }
        return true
    }

    static func read(from project: URL, requireFile: Bool = false) throws -> ProjectDocument {
        if let document = try stored(in: project) { return document }
        guard !requireFile else { throw unreadable }
        return ProjectDocument(name: project.lastPathComponent)
    }

    /// Compare the canonical saved values. Swift equality treats an unchanged
    /// NaN as a conflict and considers differently encoded Unicode strings equal.
    static func matches(_ lhs: ProjectDocument?, _ rhs: ProjectDocument?) throws -> Bool {
        let encoder = FormatsJSON.compactEncoder()
        return try encoder.encode(lhs) == encoder.encode(rhs)
    }

    /// Only new projects create a directory. An editor must never recreate a
    /// folder removed by the user while a debounced write was waiting.
    func write(to project: URL) throws {
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        guard try Self.stored(in: project) == nil else { throw Self.changed }
        try save(to: project, creating: true)
    }

    fileprivate func save(to project: URL, creating: Bool) throws {
        var data = try FormatsJSON.prettyEncoder().encode(self)
        data.append(0x0A)
        if creating {
            try data.write(to: Self.url(in: project), options: .withoutOverwriting)
        } else {
            try FormatsJSON.writeAtomically(data, to: Self.url(in: project))
        }
    }
}

/// One selection's saved state. Serializing saves keeps an earlier in-flight
/// edit from replacing a later one, even if the user changes selection.
actor ProjectEditor {
    nonisolated let project: URL
    nonisolated let initial: ProjectDocument
    nonisolated let hadFile: Bool
    private var saved: ProjectDocument?

    init(project: URL) throws {
        let stored = try ProjectDocument.stored(in: project)
        self.project = project
        self.saved = stored
        self.hadFile = stored != nil
        self.initial = stored ?? ProjectDocument(name: project.lastPathComponent)
    }

    func save(_ settings: StudioRunSettings, character: String?) throws {
        var document = initial
        document.settings = settings
        try document.setCharacter(character)
        guard try ProjectDocument.matches(ProjectDocument.stored(in: project), saved) else { throw ProjectDocument.changed }
        try document.save(to: project, creating: saved == nil)
        saved = document
    }
}

/// Creating, duplicating and removing run folders. Every function does file I/O and is called off the main thread.
enum RunFolders {
    /// A new run folder in `project`, named by date ("2026-12-07 14.32.05"), holding `run.json` for `settings`.
    static func createRun(in project: URL, settings: StudioRunSettings, now: Date = Date(),
                          character override: String? = nil, expected: ProjectDocument? = nil,
                          requireFile: Bool = true) throws -> URL {
        let character: String
        if let override {
            // Motion drafts and duplicates have an explicit character and settings.
            character = override
        } else {
            let document = try ProjectDocument.read(from: project, requireFile: expected != nil && requireFile)
            if let expected, try !ProjectDocument.matches(expected, document) { throw ProjectDocument.changed }
            character = document.character ?? RunConfigurationMapping.defaultCharacter
        }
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
