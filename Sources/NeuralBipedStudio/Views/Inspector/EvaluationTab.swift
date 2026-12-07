import Charts
import NeuralBipedKit
import SwiftUI

/// The latest evaluation per scenario with pass or fail and its measurements, the history of scores, and the
/// robustness results.
struct EvaluationTab: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        if let session = studio.session {
            let entries = session.snapshot.evaluations
            let nominal = entries.filter { !$0.isRobustness }
            let robustness = entries.filter(\.isRobustness)
            if entries.isEmpty {
                ContentUnavailableView {
                    Label("No Evaluations Yet", systemImage: "checklist")
                } description: {
                    Text("Training evaluates the policy as it goes, without the balance assist. Results appear here.")
                } actions: {
                    let evaluate = studio.availability(.evaluate)
                    Button("Evaluate Now") { studio.evaluate() }
                        .disabled(!evaluate.isEnabled)
                        .help(evaluate.reason ?? String(localized: "Run the evaluation suite now (⇧⌘E)"))
                }
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: Theme.Space.large) {
                        if let latest = nominal.last { ReportSection(title: "Latest evaluation", entry: latest) }
                        if nominal.count > 1 { ScoreHistoryChart(entries: nominal) }
                        if let latest = robustness.last { ReportSection(title: "Robustness", entry: latest) }
                    }
                    .padding(Theme.Space.regular)
                }
            }
        } else {
            NeedsRunPlaceholder(title: "No Run Selected", symbol: "checklist", message: "Select a run to see how its policy evaluates.")
        }
    }
}

/// One report: overall result and each scenario.
private struct ReportSection: View {
    let title: LocalizedStringKey
    let entry: EvaluationEntry

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            HStack(alignment: .firstTextBaseline) {
                Text(title).font(.headline)
                Spacer()
                PassBadge(passed: entry.report.passed)
            }
            Text(entry.updateIndex.map { String(localized: "\(entry.report.suite) · update \($0.formatted())") } ?? entry.report.suite)
                .font(.caption).foregroundStyle(.secondary)
            ForEach(Array(entry.report.scenarios.enumerated()), id: \.offset) { _, scenario in
                ScenarioRow(scenario: scenario)
                Divider()
            }
        }
    }
}

private struct ScenarioRow: View {
    let scenario: EvaluationReport.ScenarioResult

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.tight) {
            HStack {
                Text(verbatim: Formatting.plainWords(scenario.name)).font(.callout.weight(.medium))
                Spacer()
                PassBadge(passed: scenario.passed, compact: true)
            }
            Grid(alignment: .leading, horizontalSpacing: Theme.Space.medium, verticalSpacing: Theme.Space.hairline) {
                ForEach(Formatting.metricOrder(scenario.metrics.keys), id: \.self) { key in
                    let metric = Formatting.metric(key, scenario.metrics[key] ?? .nan)
                    GridRow {
                        Text(verbatim: metric.label).foregroundStyle(.secondary)
                        Text(verbatim: metric.value).monospacedDigit().gridColumnAlignment(.trailing)
                    }
                }
            }
            .font(.caption)
            if let note = scenario.note { Text(verbatim: note).font(.caption).foregroundStyle(.secondary) }
        }
        .padding(.vertical, Theme.Space.small)
        .accessibilityElement(children: .combine)
    }
}

/// Passed or failed, with a glyph and the word.
struct PassBadge: View {
    let passed: Bool
    var compact = false

    var body: some View {
        Label(passed ? String(localized: "Passed") : String(localized: "Failed"),
              systemImage: passed ? "checkmark.circle.fill" : "xmark.circle.fill")
            .font(compact ? .caption.weight(.semibold) : .callout.weight(.semibold))
            .foregroundStyle(passed ? Theme.good : Theme.bad)
    }
}

/// The fraction of scenarios passed at each evaluation.
private struct ScoreHistoryChart: View {
    let entries: [EvaluationEntry]

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.tight) {
            Text("Score history").font(.subheadline.weight(.semibold))
            Chart(Array(entries.enumerated()), id: \.offset) { i, entry in
                LineMark(x: .value("Update", entry.updateIndex ?? i), y: .value("Scenarios passed", entry.score))
                    .foregroundStyle(Theme.Chart.evaluation)
                PointMark(x: .value("Update", entry.updateIndex ?? i), y: .value("Scenarios passed", entry.score))
                    .foregroundStyle(entry.report.passed ? Theme.good : Theme.bad)
                    .symbol(entry.report.passed ? .circle : .cross)
            }
            .chartYScale(domain: 0...1)
            .chartYAxis { AxisMarks(values: [0, 0.5, 1]) { value in
                AxisGridLine()
                AxisValueLabel { if let y = value.as(Double.self) { Text(verbatim: Formatting.percent(y)) } }
            } }
            .chartXAxisLabel(String(localized: "Update"))
            .frame(height: Theme.Size.compactChartHeight)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("Score history"))
        .accessibilityValue(Text("\(entries.count) evaluations; latest \(Formatting.score(entries.last?.score)), best \(Formatting.score(entries.map(\.score).max()))"))
    }
}
