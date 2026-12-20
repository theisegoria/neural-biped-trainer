import SwiftUI

/// The run's health at a glance, floating on the stage: the supervisor's state in words with its own glyph, and
/// progress with time remaining. Clicking it opens the Training tab's health section.
struct HealthPill: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let session: RunSession

    var body: some View {
        let summary = SupervisorSummary(status: session.status, interventions: session.snapshot.interventions)
        Button {
            studio.inspectorTab = .training
            studio.showInspector = true
        } label: {
            HStack(spacing: Theme.Space.small) {
                Image(systemName: summary.symbol)
                    .foregroundStyle(tint(summary.condition))
                    .symbolEffect(.pulse, isActive: !reduceMotion && session.displayState == .training && summary.condition == .healthy)
                    .accessibilityHidden(true)
                Text(summary.title).font(.callout.weight(.semibold))
                if let line = progressLine {
                    Text(verbatim: "·").foregroundStyle(.secondary)
                    Text(verbatim: line).font(.callout.monospacedDigit()).foregroundStyle(.secondary).lineLimit(1)
                }
            }
            .padding(.horizontal, Theme.Space.regular).padding(.vertical, Theme.Space.small + Theme.Space.hairline)
            .contentShape(.capsule)
        }
        .buttonStyle(.plain)
        .glassSurface(.capsule, interactive: true)
        .help(summary.detail)
        .accessibilityLabel(Text("Run health"))
        .accessibilityValue(Text(verbatim: [summary.title, summary.detail, progressLine].compactMap { $0 }.joined(separator: ". ")))
        .accessibilityHint(Text("Shows the training health section."))
    }

    private var progressLine: String? {
        guard let status = session.status else { return session.displayState == .draft ? session.displayState.title : nil }
        var parts = [session.displayState.title, Formatting.percent(status.progress)]
        if let remaining = session.timeRemaining { parts.append(String(localized: "\(Formatting.duration(remaining)) left")) }
        return parts.joined(separator: " · ")
    }

    private func tint(_ condition: SupervisorSummary.Condition) -> Color {
        switch condition {
        case .healthy: Theme.good
        case .watching, .adjusted: Theme.caution
        case .rolledBack: Theme.caution
        case .stopped: Theme.bad
        case .unknown: .secondary
        }
    }
}
