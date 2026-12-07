import SwiftUI

/// One run's data for the comparison, read once off the main thread.
struct ComparedRun: Identifiable, Sendable {
    var id: String { summary.id }
    var summary: RunSummary
    var snapshot: RunSnapshot
    var settings: StudioRunSettings?

    static func load(_ summary: RunSummary) async -> ComparedRun {
        let tailer = RunTailer(run: summary.url, chartBuckets: 160)
        let snapshot = await tailer.poll()
        let settings = await Task.detached { RunConfigurationMapping.read(from: summary.url) }.value
        return ComparedRun(summary: summary, snapshot: snapshot, settings: settings)
    }
}

/// Two to four runs side by side: their curves overlaid, a summary, and the settings that differ.
struct CompareView: View {
    let runs: [RunSummary]
    @State private var loaded: [ComparedRun] = []

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.large) {
                if loaded.isEmpty {
                    ProgressView().frame(maxWidth: .infinity, minHeight: 200)
                } else {
                    SummaryGrid(runs: loaded)
                    MetricChart(title: "Mean return", lines: lines(\.meanReturn), height: 200)
                    MetricChart(title: "Episode length", lines: lines(\.episodeLength))
                    MetricChart(title: "Samples per second", lines: lines(\.samplesPerSecond), height: Theme.Size.compactChartHeight)
                    SettingsDiff(runs: loaded)
                }
            }
            .padding(Theme.Space.large)
            .frame(maxWidth: Theme.Size.contentMaxWidth + 200, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle(Text("Compare \(runs.count) Runs"))
        .task(id: runs.map(\.id)) {
            var result: [ComparedRun] = []
            for run in runs { result.append(await ComparedRun.load(run)) }
            loaded = result
        }
    }

    private func lines(_ keyPath: KeyPath<TrainingChartData, [ChartPoint]>) -> [ChartLine] {
        loaded.enumerated().map { i, run in
            ChartLine(name: run.summary.name, color: Theme.Chart.run(at: i), points: run.snapshot.charts[keyPath: keyPath])
        }
    }
}

private struct SummaryGrid: View {
    let runs: [ComparedRun]

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: Theme.Space.large, verticalSpacing: Theme.Space.small) {
            GridRow {
                Text("Run").foregroundStyle(.secondary)
                ForEach(Array(runs.enumerated()), id: \.offset) { i, run in
                    Label { Text(verbatim: run.summary.name).lineLimit(1) } icon: {
                        Circle().fill(Theme.Chart.run(at: i)).frame(width: 10, height: 10)
                    }
                    .font(.headline)
                }
            }
            Divider()
            row("State") { $0.snapshot.displayState.title }
            row("Best score") { Formatting.score($0.snapshot.status?.bestEvaluationScore) }
            row("Duration") { $0.snapshot.status.map { Formatting.duration($0.elapsedSeconds) } ?? "—" }
            row("Steps") { $0.snapshot.status.map { Formatting.count($0.totalSteps) } ?? "—" }
            row("Interventions") { $0.snapshot.interventions.count.formatted() }
            row("Latest return") { $0.snapshot.latestMetrics.map { Formatting.number($0.meanReturn) } ?? "—" }
        }
        .font(.callout)
    }

    private func row(_ title: LocalizedStringKey, _ value: @escaping (ComparedRun) -> String) -> some View {
        GridRow {
            Text(title).foregroundStyle(.secondary)
            ForEach(runs) { Text(verbatim: value($0)).monospacedDigit() }
        }
    }
}

private struct SettingsDiff: View {
    let runs: [ComparedRun]

    var body: some View {
        let readable = runs.compactMap(\.settings)
        let rows = readable.count == runs.count ? RunConfigurationMapping.differences(readable) : []
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            Text("Settings that differ").font(.headline)
            if readable.count != runs.count {
                Text("Some of these runs have a configuration this version can't read.").font(.callout).foregroundStyle(.secondary)
            } else if rows.isEmpty {
                Text("These runs use the same settings.").font(.callout).foregroundStyle(.secondary)
            } else {
                Grid(alignment: .leading, horizontalSpacing: Theme.Space.large, verticalSpacing: Theme.Space.tight) {
                    ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                        GridRow {
                            Text(verbatim: row.title).foregroundStyle(.secondary)
                            ForEach(Array(row.values.enumerated()), id: \.offset) { _, value in Text(verbatim: value).monospacedDigit() }
                        }
                    }
                }
                .font(.callout)
            }
        }
    }
}
