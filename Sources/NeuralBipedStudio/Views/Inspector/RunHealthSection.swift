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
            Image(systemName: record.action == "rollback" ? "arrow.uturn.backward.circle" : "dial.medium")
                .foregroundStyle(Theme.caution)
                .frame(width: 18)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                Text(verbatim: Formatting.plainWords(record.signal)).font(.callout)
                Text(verbatim: Formatting.plainWords(record.action)).font(.caption).foregroundStyle(.secondary)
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
}
