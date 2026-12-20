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

/// One report: overall result, how many scenarios passed, and each scenario as a row that opens to its measurements.
private struct ReportSection: View {
    let title: LocalizedStringKey
    let entry: EvaluationEntry

    var body: some View {
        let scenarios = entry.report.scenarios
        let passed = scenarios.count(where: \.passed)
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            HStack(alignment: .firstTextBaseline) {
                Text(title).font(.headline)
                Spacer()
                PassBadge(passed: entry.report.passed)
            }
            Text(verbatim: [entry.report.suite,
                            entry.updateIndex.map { String(localized: "update \($0.formatted())") },
                            String(localized: "\(passed) of \(scenarios.count) scenarios passed")]
                .compactMap { $0 }.joined(separator: " · "))
                .font(.caption).foregroundStyle(.secondary)
            VStack(spacing: 0) {
                ForEach(Array(scenarios.enumerated()), id: \.offset) { index, scenario in
                    if index > 0 { Divider() }
                    ScenarioRow(scenario: scenario)
                }
            }
            .padding(.horizontal, Theme.Space.medium)
            .background(.quaternary.opacity(0.5), in: .rect(cornerRadius: Theme.Radius.control))
        }
    }
}

/// One scenario: its name, score and result on one line. Its measurements are shown when it is opened; a failed
/// scenario starts open, since that is the one to read.
private struct ScenarioRow: View {
    let scenario: EvaluationReport.ScenarioResult
    @State private var expanded: Bool

    init(scenario: EvaluationReport.ScenarioResult) {
        self.scenario = scenario
        _expanded = State(initialValue: !scenario.passed)
    }

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                ForEach(Formatting.metricOrder(scenario.metrics.keys).filter { $0 != "score" }, id: \.self) { key in
                    let metric = Formatting.metric(key, scenario.metrics[key] ?? .nan)
                    HStack(alignment: .firstTextBaseline) {
                        Text(verbatim: metric.label).foregroundStyle(.secondary)
                        Spacer(minLength: Theme.Space.small)
                        Text(verbatim: metric.value).monospacedDigit()
                    }
                }
                if let note = scenario.note {
                    Text(verbatim: note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            .font(.caption)
            .padding(.bottom, Theme.Space.small)
        } label: {
            HStack(alignment: .firstTextBaseline, spacing: Theme.Space.small) {
                Text(verbatim: Formatting.plainWords(scenario.name)).font(.callout.weight(.medium)).lineLimit(1)
                Spacer(minLength: Theme.Space.small)
                if let score = scenario.metrics["score"] {
                    Text(verbatim: Formatting.score(score)).font(.callout).monospacedDigit().foregroundStyle(.secondary)
                }
                Image(systemName: scenario.passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                    .foregroundStyle(scenario.passed ? Theme.good : Theme.bad)
                    .accessibilityLabel(scenario.passed ? Text("Passed") : Text("Failed"))
            }
            .padding(.vertical, Theme.Space.small)
            .contentShape(.rect)
            .onTapGesture { withThemeAnimation(.snappy(duration: 0.2)) { expanded.toggle() } }
        }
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
        let usesUpdates = entries.allSatisfy { $0.updateIndex != nil }
        let axis = usesUpdates ? String(localized: "Update") : String(localized: "Evaluation")
        VStack(alignment: .leading, spacing: Theme.Space.tight) {
            Text("Score history").font(.subheadline.weight(.semibold))
            Chart(Array(entries.enumerated()), id: \.offset) { i, entry in
                let x = usesUpdates ? (entry.updateIndex ?? i + 1) : i + 1
                LineMark(x: .value(axis, x), y: .value("Scenarios passed", entry.score))
                    .foregroundStyle(Theme.Chart.evaluation)
                PointMark(x: .value(axis, x), y: .value("Scenarios passed", entry.score))
                    .foregroundStyle(entry.report.passed ? Theme.good : Theme.bad)
                    .symbol(entry.report.passed ? .circle : .cross)
            }
            .chartYScale(domain: 0...1)
            .chartYAxis { AxisMarks(values: [0, 0.5, 1]) { value in
                AxisGridLine()
                AxisValueLabel { if let y = value.as(Double.self) { Text(verbatim: Formatting.percent(y)) } }
            } }
            .chartXAxisLabel(axis)
            .frame(height: Theme.Size.compactChartHeight)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("Score history"))
        .accessibilityValue(Text("\(entries.count) evaluations; latest \(Formatting.score(entries.last?.score)), best \(Formatting.score(entries.map(\.score).max()))"))
    }
}
