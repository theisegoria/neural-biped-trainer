import Foundation
import Testing

@Suite struct LocalizationTests {
    /// Translators may reorder arguments by position. Each still needs its original type.
    private func arguments(_ string: String) throws -> [String] {
        let text = string.replacingOccurrences(of: "%%", with: "")
        let matches = text.matches(of: /%(?:([0-9]+)\$)?(lld|d|@)/)
        try #require(matches.count == text.filter { $0 == "%" }.count, "Unknown placeholder in \(string)")
        let indexed = matches.filter { $0.1 != nil }
        try #require(indexed.isEmpty || indexed.count == matches.count, "Mixed addressing in \(string)")
        return matches.enumerated().map { i, match in
            (match.1.map(String.init) ?? String(i + 1)) + ":" + String(match.2)
        }.sorted()
    }

    @Test func japaneseCatalogKeepsArgumentTypesAndLineBreaks() throws {
        let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "Sources/NeuralBipedStudio/Resources/Localizable.xcstrings")
        let source = try JSONSerialization.jsonObject(with: Data(contentsOf: file))
        let catalog = try #require(source as? [String: Any])
        let rows = try #require(catalog["strings"] as? [String: [String: Any]])
        for key in ["New Project", "Reference replay", "Create stride draft", "Training", "Evaluation", "Export"] {
            #expect(rows[key] != nil, "Missing \(key)")
        }
        for (key, row) in rows {
            let languages = try #require(row["localizations"] as? [String: [String: Any]], "\(key)")
            let unit = try #require(languages["ja"]?["stringUnit"] as? [String: String], "\(key)")
            let translation = try #require(unit["value"], "\(key)")
            #expect(!translation.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "\(key)")
            let original = try arguments(key)
            let localized = try arguments(translation)
            #expect(original == localized, "\(key)")
            #expect(key.filter(\.isNewline).count == translation.filter(\.isNewline).count, "\(key)")
        }
    }
}
