import Foundation
import NeuralBipedKit

/// The one place that turns `StudioRunSettings` into a run folder's `run.json` and back. When the training helper's
/// configuration type lands, only this file changes: encode builds that type, decode reads it.
enum RunConfigurationMapping {
    static let schema = "neural-biped-run-configuration/0-studio"

    /// The document written as `run.json`.
    struct Document: Codable, Sendable, Equatable {
        var schema: String = RunConfigurationMapping.schema
        /// The character to train, by name (the canonical humanoid until character import exists).
        var character: String
        var seed: UInt64
        var settings: StudioRunSettings
        var createdBy: String
    }

    static let defaultCharacter = "canonical-humanoid"

    /// `run.json`'s bytes for `settings`: sorted-key JSON, so the same settings always give the same file.
    static func encode(_ settings: StudioRunSettings, character: String = defaultCharacter) throws -> Data {
        let document = Document(character: character, seed: settings.seed, settings: settings,
                                createdBy: "Neural Biped Studio \(NeuralBipedKit.version)")
        var data = try FormatsJSON.prettyEncoder().encode(document)
        data.append(0x0A)
        return data
    }

    /// The settings in a `run.json`, or nil if it was written in a form this build does not read.
    static func decode(_ data: Data) -> StudioRunSettings? {
        guard let document = try? FormatsJSON.decoder().decode(Document.self, from: data), document.schema == schema else { return nil }
        var settings = document.settings
        settings.seed = document.seed
        return settings
    }

    /// Writes `run.json` into `run`, atomically.
    static func write(_ settings: StudioRunSettings, to run: URL) throws {
        try FormatsJSON.writeAtomically(encode(settings), to: RunLayout.url(RunLayout.configuration, in: run))
    }

    /// Reads `run.json` from `run`.
    static func read(from run: URL) -> StudioRunSettings? {
        (try? Data(contentsOf: RunLayout.url(RunLayout.configuration, in: run))).flatMap(decode)
    }

    /// The settings that differ between runs, as a title and one value per run, in Setup-tab order: the compare
    /// view's settings diff.
    static func differences(_ settings: [StudioRunSettings]) -> [(title: String, values: [String])] {
        guard settings.count > 1 else { return [] }
        var rows: [(String, [String])] = []
        func add(_ title: String, _ value: (StudioRunSettings) -> String) {
            let values = settings.map(value)
            if Set(values).count > 1 { rows.append((title, values)) }
        }
        add(String(localized: "Command")) { $0.task.command.title }
        add(String(localized: "Terrain")) { $0.task.terrain.title }
        for field in SettingField.all { add(field.title) { field.format(field.get($0)) + (field.unit.isEmpty ? "" : " \(field.unit)") } }
        add(String(localized: "Adaptive learning rate")) { $0.optimizer.adaptiveLearningRate ? String(localized: "On") : String(localized: "Off") }
        add(String(localized: "Advance on competence")) { $0.curriculum.advanceOnCompetence ? String(localized: "On") : String(localized: "Off") }
        add(String(localized: "Stop when passed")) { $0.budget.stopOnPass ? String(localized: "On") : String(localized: "Off") }
        add(String(localized: "Seed")) { String($0.seed) }
        return rows
    }
}
