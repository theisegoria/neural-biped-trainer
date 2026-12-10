import NeuralBipedKit
import SwiftUI

/// The run as it trains: progress and time remaining, the supervisor's health and interventions, and the charts.
struct TrainingTab: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        if let session = studio.session {
            ScrollView {
                VStack(alignment: .leading, spacing: Theme.Space.large) {
                    ProgressSection(session: session)
                    MotionChecks(entries: session.snapshot.evaluations)
                    RunHealthSection(session: session)
                    ChartsSection(charts: session.snapshot.charts)
                    if !session.snapshot.problems.isEmpty { ProblemsSection(problems: session.snapshot.problems) }
                }
                .padding(Theme.Space.regular)
            }
        } else {
            NeedsRunPlaceholder(title: "No Run Selected", symbol: "chart.xyaxis.line",
                                message: "Train the project, or select one of its runs, to see its charts.")
        }
    }
}

/// Progress, rate and time remaining.
private struct ProgressSection: View {
    let session: RunSession

    var body: some View {
        let status = session.status
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            HStack(alignment: .firstTextBaseline) {
                Label(session.displayState.title, systemImage: session.displayState.symbol).font(.headline)
                Spacer()
                if let status { Text(verbatim: Formatting.percent(status.progress)).font(.headline.monospacedDigit()) }
            }
            ProgressView(value: min(max(status?.progress ?? 0, 0), 1))
                .tint(Theme.accent)
                .accessibilityLabel(Text("Training progress"))
                .accessibilityValue(Text(verbatim: Formatting.percent(status?.progress ?? 0)))
            Grid(alignment: .leading, horizontalSpacing: Theme.Space.medium, verticalSpacing: Theme.Space.tight) {
                if let status {
                    row("Elapsed", Formatting.duration(status.elapsedSeconds))
                    if let remaining = session.timeRemaining { row("Remaining", String(localized: "about \(Formatting.duration(remaining))")) }
                    row("Steps", status.totalSteps.formatted())
                    row("Updates", status.updateIndex.formatted())
                    row("Throughput", Formatting.rate(status.samplesPerSecond))
                    if let stage = status.curriculumStage { row("Curriculum", stage) }
                    if let best = status.bestEvaluationScore { row("Best checkpoint pass rate", Formatting.score(best)) }
                } else {
                    row("Status", String(localized: "Not started"))
                }
            }
            .font(.callout)
            if let message = status?.message, !message.isEmpty {
                // A sentence, not a value: it reads better under the figures than squeezed into their column.
                Text(verbatim: message).font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            }
        }
    }

    private func row(_ title: LocalizedStringKey, _ value: String) -> some View {
        GridRow {
            Text(title).foregroundStyle(.secondary)
            Text(verbatim: value).monospacedDigit().textSelection(.enabled)
        }
    }
}

/// Track a single physical measurement across like-for-like evaluations, including after a
/// curriculum demotion. Each displayed value identifies the evaluation that measured it.
private struct MotionChecks: View {
    private enum Check: String, CaseIterable {
        case slow = "walk-forward-slow"
        case fast = "walk-forward-fast"
        case turn
        case stand

        var title: LocalizedStringKey {
            switch self {
            case .slow: "Slow walk"
            case .fast: "Fast walk"
            case .turn: "Turn"
            case .stand: "Stand"
            }
        }
        var metric: EvaluationMetric {
            switch self {
            case .slow, .fast: .planarVelocityError
            case .turn: .yawRateError
            case .stand: .standDrift
            }
        }
        var axis: LocalizedStringKey {
            switch self {
            case .slow, .fast: "Planar velocity error (m/s)"
            case .turn: "Turn rate error (rad/s)"
            case .stand: "Standing drift (m)"
            }
        }
    }

    let entries: [EvaluationEntry]
    @State private var selected = Check.slow

    var body: some View {
        let available = Check.allCases.filter { check in
            entries.contains { entry in entry.report.scenarios.contains { $0.name == check.rawValue } }
        }
        if let check = available.contains(selected) ? selected : available.first {
            let values = entries.compactMap { entry -> (EvaluationEntry, EvaluationReport.ScenarioResult)? in
                guard let result = entry.report.scenarios.first(where: { $0.name == check.rawValue }),
                      result.metrics[check.metric.rawValue]?.isFinite == true else { return nil }
                return (entry, result)
            }
            if let (entry, result) = values.last, let value = result.metrics[check.metric.rawValue] {
                VStack(alignment: .leading, spacing: Theme.Space.small) {
                    HStack {
                        Text("Unassisted motion").font(.headline)
                        Spacer()
                        PassBadge(passed: result.passed, compact: true)
                    }
                    Picker("Motion", selection: Binding(get: { check }, set: { selected = $0 })) {
                        ForEach(available, id: \.self) { Text($0.title).tag($0) }
                    }
                    .labelsHidden().pickerStyle(.segmented)
                    LabeledContent(check.axis) {
                        Text(value, format: .number.precision(.fractionLength(3))).monospacedDigit()
                    }
                    .font(.callout)
                    if let survival = result.metrics["survivalFraction"] {
                        LabeledContent("Survival", value: Formatting.percent(survival)).font(.callout)
                    }
                    if let update = entry.updateIndex {
                        Text("Measured at update \(update.formatted())").font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text("Manual evaluation").font(.caption).foregroundStyle(.secondary)
                    }
                    let points = values.compactMap { entry, result -> ChartPoint? in
                        guard let index = entry.updateIndex, let y = result.metrics[check.metric.rawValue] else { return nil }
                        return ChartPoint(id: index, x: Double(index), y: y)
                    }
                    if points.count > 1 {
                        MetricChart(title: "Error by update", lines: [
                            ChartLine(name: String(localized: "Error"), color: Theme.Chart.evaluation, points: points)
                        ], height: Theme.Size.compactChartHeight, xLabel: String(localized: "Update"))
                    }
                }
            }
        }
    }
}

/// Every chart of the Training tab.
private struct ChartsSection: View {
    let charts: TrainingChartData

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.large) {
            MetricChart(title: "Mean return", lines: [
                ChartLine(name: String(localized: "Mean return"), color: Theme.Chart.meanReturn, points: charts.meanReturn),
            ])
            MetricChart(title: "Episode length", lines: [
                ChartLine(name: String(localized: "Mean episode length"), color: Theme.Chart.episodeLength, points: charts.episodeLength),
            ], height: Theme.Size.compactChartHeight)
            MetricChart(title: "Losses", lines: [
                ChartLine(name: String(localized: "Policy loss"), color: Theme.Chart.policyLoss, points: charts.policyLoss),
                ChartLine(name: String(localized: "Value loss"), color: Theme.Chart.valueLoss, points: charts.valueLoss),
            ])
            MetricChart(title: "KL divergence", lines: [
                ChartLine(name: String(localized: "Approximate KL"), color: Theme.Chart.kl, points: charts.kl),
            ], height: Theme.Size.compactChartHeight)
            MetricChart(title: "Learning rate", lines: [
                ChartLine(name: String(localized: "Learning rate"), color: Theme.Chart.learningRate, points: charts.learningRate),
            ], logScale: true, height: Theme.Size.compactChartHeight)
            RewardTermsChart(series: charts.rewardTerms)
            MetricChart(title: "Samples per second", lines: [
                ChartLine(name: String(localized: "Collection"), color: Theme.Chart.samplesPerSecond, points: charts.samplesPerSecond),
            ], height: Theme.Size.compactChartHeight)
            if charts.updateCount > 0 {
                Text("\(charts.updateCount.formatted()) updates, drawn at reduced resolution for speed; peaks are kept.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

/// Lines or files that could not be read.
private struct ProblemsSection: View {
    let problems: [String]

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.tight) {
            Label("Reading problems", systemImage: "exclamationmark.triangle").font(.subheadline.weight(.semibold))
            ForEach(problems, id: \.self) { Text(verbatim: $0).font(.caption).foregroundStyle(.secondary) }
        }
    }
}
