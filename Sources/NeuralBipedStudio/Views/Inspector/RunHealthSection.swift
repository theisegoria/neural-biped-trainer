import NeuralBipedKit
import SwiftUI

/// The supervisor's state in plain words, and every intervention with its cause, newest first.
struct RunHealthSection: View {
    let session: RunSession
    @State private var showAll = false

    static let collapsedCount = 5

    var body: some View {
        let summary = SupervisorSummary(status: session.status, interventions: session.snapshot.interventions)
        let interventions = Array(session.snapshot.interventions.reversed())
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            Text("Run health").font(.headline)
            HStack(alignment: .top, spacing: Theme.Space.medium) {
                Image(systemName: summary.symbol)
                    .font(.title2)
                    .symbolRenderingMode(.hierarchical)
                    .foregroundStyle(summary.condition == .healthy ? Theme.good : summary.condition == .stopped ? Theme.bad : Theme.caution)
                    .frame(width: Theme.Size.rowIcon)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                    Text(summary.title).font(.callout.weight(.semibold))
                    Text(verbatim: summary.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    if let status = session.status, status.elapsedSeconds > 0, status.bestEvaluationScore == nil, session.displayState.isLive {
                        Text("Not passed yet after \(Formatting.duration(status.elapsedSeconds)).").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .accessibilityElement(children: .combine)
            if interventions.isEmpty {
                Text("The supervisor has not needed to intervene.").font(.caption).foregroundStyle(.secondary)
            } else {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(interventions.prefix(showAll ? interventions.count : Self.collapsedCount).enumerated()), id: \.offset) { _, record in
                        InterventionRow(record: record)
                        Divider()
                    }
                }
                if interventions.count > Self.collapsedCount {
                    Button(showAll ? String(localized: "Show Fewer") : String(localized: "Show All \(interventions.count)")) {
                        withThemeAnimation { showAll.toggle() }
                    }
                    .buttonStyle(.link)
                }
            }
        }
    }
}

/// One intervention: when, what triggered it, and what was done.
struct InterventionRow: View {
    let record: InterventionRecord

    var body: some View {
        HStack(alignment: .top, spacing: Theme.Space.small) {
            Image(systemName: kind.symbol)
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(kind.tint)
                .font(.body)
                .frame(width: Theme.Size.rowIcon)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                Text(verbatim: Formatting.plainWords(record.signal)).font(.callout.weight(.medium))
                Text(verbatim: Formatting.plainWords(record.action)).font(.callout).foregroundStyle(kind.tint)
                if !record.detail.isEmpty {
                    Text(verbatim: record.detail).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: Theme.Space.small)
            VStack(alignment: .trailing, spacing: Theme.Space.hairline) {
                Text(verbatim: Formatting.duration(record.timeSeconds)).font(.caption.monospacedDigit())
                Text("Update \(record.updateIndex.formatted())").font(.caption2).foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, Theme.Space.small)
        .accessibilityElement(children: .combine)
    }

    private var kind: InterventionKind { InterventionKind(action: record.action) }
}

/// What the supervisor did, by how drastic it was. Each kind has its own symbol as well as its own colour.
enum InterventionKind: Equatable {
    /// Moved the run forward: a curriculum stage passed.
    case progress
    /// Noted a signal and kept going.
    case watch
    /// Adjusted a setting, such as the learning rate.
    case adjust
    /// Went back to an earlier checkpoint.
    case rollBack
    /// Ended the run.
    case stop

    init(action: String) {
        let name = action.lowercased()
        if name.contains("stop") { self = .stop }
        else if name == "restore-verified-stage" || name.contains("roll") || name.contains("fallback") { self = .rollBack }
        else if name == "save-stage" || name.contains("advance") || name.contains("curriculum") { self = .progress }
        else if name.contains("watch") { self = .watch }
        else { self = .adjust }
    }

    var symbol: String {
        switch self {
        case .progress: "arrow.up.forward.circle.fill"
        case .watch: "eye.circle.fill"
        case .adjust: "dial.medium.fill"
        case .rollBack: "arrow.uturn.backward.circle.fill"
        case .stop: "xmark.octagon.fill"
        }
    }

    var tint: Color {
        switch self {
        case .progress: Theme.good
        case .watch: .secondary
        case .adjust: Theme.accent
        case .rollBack: Theme.caution
        case .stop: Theme.bad
        }
    }
}
