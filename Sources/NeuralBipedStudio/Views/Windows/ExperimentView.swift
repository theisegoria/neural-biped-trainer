import SwiftUI

/// A walk-trials experiment: both seeds of one arm, against its control when compare-trials.py has compared them, in
/// compare-trials.py's columns, with its verdict.
struct ExperimentView: View {
    let pair: ExperimentPair

    var body: some View {
        let table = pair.table
        let solo = pair.comparison == nil || pair.comparisonIssue == .changed
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.large) {
                header
                if let decision = table.decision { VerdictCard(decision: decision, rule: table.rule) }
                if pair.comparisonIssue == .changed {
                    Label("The saved comparison no longer matches these results. Showing current summaries. Run Scripts/compare-trials.py again to update the verdict.",
                          systemImage: "exclamationmark.triangle")
                        .font(.callout).fixedSize(horizontal: false, vertical: true)
                } else if pair.comparisonIssue == .controlUnavailable {
                    Label("Showing saved rows. Open a library containing both experiments to verify the control and see the verdict.",
                          systemImage: "exclamationmark.triangle")
                        .font(.callout).fixedSize(horizontal: false, vertical: true)
                } else if solo {
                    Text(verbatim: comparisonHint)
                        .font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
                TrialGrid(title: "Checkpoints", columns: TrialTable.checkpointColumns, numericFrom: 3, solo: solo,
                          rows: table.checkpointRows.map { TrialGrid.Row(id: $0.id, side: $0.side, seed: $0.seed, cells: $0.cells) })
                TrialGrid(title: "Runs", columns: TrialTable.runColumns, numericFrom: 2, solo: solo,
                          rows: table.runRows.map { TrialGrid.Row(id: $0.id, side: $0.side, seed: $0.seed, cells: $0.cells) })
                SeedsSection(pair: pair)
                if !pair.problems.isEmpty {
                    VStack(alignment: .leading, spacing: Theme.Space.tight) {
                        Text("Could not be read").font(.headline)
                        ForEach(pair.problems, id: \.self) { Text(verbatim: $0).font(.callout).foregroundStyle(.secondary) }
                    }
                }
            }
            .padding(Theme.Space.large)
            .frame(maxWidth: Theme.Size.contentMaxWidth + 200, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle(Text(verbatim: pair.name))
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: Theme.Space.hairline) {
            Text(verbatim: pair.name).font(.title2.weight(.semibold))
            Text(verbatim: subtitle).font(.callout).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }

    /// What to run to fill the verdict in: a control pair is compared with an arm, an arm with its control.
    private var comparisonHint: String {
        let folder = "\"\(pair.url.standardizedFileURL.path)\""
        return pair.arm == "control"
            ? String(localized: "A control pair: compare an arm with it to get a verdict. python3 Scripts/compare-trials.py \(folder) <arm folder>")
            : String(localized: "No comparison yet. Compare this pair with its control: python3 Scripts/compare-trials.py <control folder> \(folder)")
    }

    private var subtitle: String {
        var parts: [String] = []
        if let arm = pair.arm { parts.append(String(localized: "Arm \(Formatting.plainWords(arm))")) }
        if let project = pair.project { parts.append(String(localized: "in \(project)")) }
        let seeds = pair.tableSeeds
        let summarised = seeds.filter { pair.seed($0)?.summary != nil }.count
        parts.append(String(localized: "\(summarised) of \(seeds.count) seeds summarised"))
        if let control = pair.currentComparison?.controlURL {
            parts.append(String(localized: "compared with \(control.lastPathComponent)"))
        }
        return parts.joined(separator: " · ")
    }
}

/// compare-trials.py's decision: the verdict, the reason, and what else it noticed.
private struct VerdictCard: View {
    let decision: TrialDecision
    let rule: [String]

    var body: some View {
        let (symbol, color) = style
        HStack(alignment: .top, spacing: Theme.Space.medium) {
            Image(systemName: symbol).font(.title2).foregroundStyle(color).frame(width: Theme.Size.rowIcon).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.tight) {
                Text(verbatim: decision.verdict?.title ?? String(localized: "No verdict")).font(.headline)
                if let reason = decision.reason { Text(verbatim: reason).font(.callout).fixedSize(horizontal: false, vertical: true) }
                ForEach(decision.observations, id: \.self) { observation in
                    Label { Text(verbatim: observation) } icon: { Image(systemName: "circle.fill").imageScale(.small) }
                        .labelStyle(.titleAndIcon)
                        .font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if !rule.isEmpty {
                    Text("An arm wins only if it is better on every paired seed on the first metric that differs. The metrics in order are \(rule.joined(separator: ", ")).")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(Theme.Space.medium)
        .background(color.opacity(0.1), in: RoundedRectangle(cornerRadius: Theme.Radius.card, style: .continuous))
        .accessibilityElement(children: .combine)
    }

    private var style: (String, Color) {
        switch decision.verdict {
        case .beatsControl: ("checkmark.seal.fill", Theme.good)
        case .noResult: ("equal.circle", Theme.neutral)
        case .other, nil: ("questionmark.circle", Theme.neutral)
        }
    }
}

/// One of compare-trials.py's tables as a grid: control and arm rows of each seed together, numbers aligned right.
/// Without a comparison only the pair's own rows are shown, without the Pair column.
private struct TrialGrid: View {
    struct Row: Identifiable {
        let id: String
        let side: TrialTable.Side
        let seed: UInt64
        let cells: [String]
    }

    let title: LocalizedStringKey
    let columns: [String]
    /// Columns from this index on hold numbers.
    let numericFrom: Int
    let solo: Bool
    let rows: [Row]

    var body: some View {
        let shown = solo ? rows.filter { $0.side == .arm } : rows
        let first = solo ? 1 : 0
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            Text(title).font(.headline)
            ScrollView(.horizontal) {
                Grid(alignment: .leading, horizontalSpacing: Theme.Space.large, verticalSpacing: Theme.Space.tight) {
                    GridRow {
                        ForEach(first..<columns.count, id: \.self) { i in
                            Text(verbatim: columns[i])
                                .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                                .gridColumnAlignment(i >= numericFrom ? .trailing : .leading)
                        }
                    }
                    .accessibilityHidden(true)
                    ForEach(Array(shown.enumerated()), id: \.element.id) { index, row in
                        if index > 0, shown[index - 1].seed != row.seed { Divider() }
                        GridRow {
                            ForEach(first..<row.cells.count, id: \.self) { i in
                                Text(verbatim: row.cells[i])
                                    .monospacedDigit()
                                    .fontWeight(i == 0 && row.side == .arm ? .semibold : .regular)
                                    .foregroundStyle(row.side == .control && i == 0 ? .secondary : .primary)
                            }
                        }
                        .accessibilityElement(children: .ignore)
                        .accessibilityLabel(Text(verbatim: spoken(row, from: first)))
                    }
                }
                .font(.callout)
                .padding(.bottom, Theme.Space.tight)
            }
            .scrollIndicators(.automatic)
        }
    }

    /// The row read as "column value" pairs, skipping empty cells.
    private func spoken(_ row: Row, from first: Int) -> String {
        zip(columns, row.cells).dropFirst(first).filter { !$0.1.isEmpty }.map { "\($0.0) \($0.1)" }.joined(separator: ", ")
    }
}

/// Where each seed stands: prepared, training or interrupted, reviewed; and anything that did not go as configured.
private struct SeedsSection: View {
    let pair: ExperimentPair

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            Text("Seeds").font(.headline)
            ForEach(pair.tableSeeds, id: \.self) { index in
                let seed = pair.seed(index)
                VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                    Text("Seed \(String(index)): \(state(seed))").font(.callout.weight(.medium))
                    if let detail = detail(seed?.summary) {
                        Text(verbatim: detail).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    if let unapplied = seed?.summary?.unappliedSettings, !unapplied.isEmpty {
                        Label {
                            Text("Settings the run did not keep: \(unapplied.joined(separator: ", ")).")
                        } icon: {
                            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.caution)
                        }
                        .font(.caption)
                    }
                    if let provenance = seed?.summary?.provenance {
                        Text(verbatim: Self.provenance(provenance)).font(.caption).foregroundStyle(.secondary)
                            .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                    }
                }
                .accessibilityElement(children: .combine)
            }
        }
    }

    private func state(_ seed: ExperimentSeed?) -> String {
        switch seed?.state {
        case nil: String(localized: "not prepared")
        case .prepared: String(localized: "prepared, not started")
        case .started: String(localized: "started, no summary yet (training or interrupted)")
        case .unreviewed: String(localized: "summarised, not reviewed")
        case .reviewed: String(localized: "reviewed")
        }
    }

    private func detail(_ summary: TrialSummary?) -> String? {
        guard let summary else { return nil }
        var parts: [String] = []
        if let state = summary.runState { parts.append(String(localized: "Run \(Formatting.plainWords(state))")) }
        if let stage = summary.finalStage { parts.append(String(localized: "ended in \(Formatting.plainWords(stage))")) }
        if let seconds = summary.seconds { parts.append(Formatting.duration(seconds)) }
        if let error = summary.reviewError { parts.append(String(localized: "review: \(error)")) }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    /// Which helper, commit and baseline produced the seed, shortened to what identifies them.
    static func provenance(_ p: TrialProvenance) -> String {
        var parts: [String] = []
        if let sha = p.helperSHA256 { parts.append(String(localized: "helper \(sha.prefix(12))")) }
        if let head = p.gitHead {
            parts.append(p.gitDirty == true ? String(localized: "commit \(head.prefix(7)) with uncommitted changes")
                                            : String(localized: "commit \(head.prefix(7))"))
        }
        if let sha = p.baselineSHA256 { parts.append(String(localized: "baseline \(sha.prefix(12))")) }
        if let sha = p.referenceSHA256 { parts.append(String(localized: "reference \(sha.prefix(12))")) }
        if let started = p.started { parts.append(started.formatted(date: .abbreviated, time: .shortened)) }
        return parts.joined(separator: " · ")
    }
}
