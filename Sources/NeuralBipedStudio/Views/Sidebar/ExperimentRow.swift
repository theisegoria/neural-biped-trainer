import SwiftUI

/// A walk-trials pair in the sidebar: its verdict or progress as a glyph (never colour alone), its name and its arm.
struct ExperimentRow: View {
    let pair: ExperimentPair

    var body: some View {
        HStack(spacing: Theme.Space.small) {
            Image(systemName: symbol)
                .foregroundStyle(color)
                .symbolRenderingMode(.hierarchical)
                .frame(width: Theme.Size.rowIcon)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                Text(verbatim: pair.name).lineLimit(1).truncationMode(.middle)
                Text(verbatim: detail).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(verbatim: pair.name))
        .accessibilityValue(Text(verbatim: detail))
    }

    private var verdict: TrialDecision.Verdict? { pair.currentComparison?.decision?.verdict }

    private var symbol: String {
        switch verdict {
        case .beatsControl: "checkmark.seal.fill"
        case .noResult: "equal.circle"
        case .other: "questionmark.circle"
        case nil: pair.comparisonIssue != nil ? "exclamationmark.triangle" : (pair.isFinished ? "flask.fill" : "flask")
        }
    }

    private var color: Color {
        verdict == .beatsControl ? Theme.good : .secondary
    }

    private var detail: String {
        var parts: [String] = []
        if let arm = pair.arm { parts.append(Formatting.plainWords(arm)) }
        if pair.comparisonIssue == .changed {
            parts.append(String(localized: "Comparison out of date"))
        } else if pair.comparisonIssue == .controlUnavailable {
            parts.append(String(localized: "Control unavailable"))
        } else if let verdict {
            parts.append(verdict.title)
        } else {
            let summarised = ExperimentPair.expectedSeeds.filter { pair.seed($0)?.summary != nil }.count
            parts.append(String(localized: "\(summarised) of \(ExperimentPair.expectedSeeds.count) seeds"))
        }
        return parts.joined(separator: " · ")
    }
}
