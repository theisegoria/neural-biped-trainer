import Charts
import SwiftUI

/// One line in a chart.
struct ChartLine: Identifiable {
    var id: String { name }
    var name: String
    var color: Color
    var points: [ChartPoint]
}

/// A line chart of decimated series against environment steps, with a VoiceOver summary of the latest values.
struct MetricChart: View {
    let title: LocalizedStringKey
    let lines: [ChartLine]
    var logScale = false
    var height: CGFloat = Theme.Size.chartHeight
    var xLabel: String = String(localized: "Steps")
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.tight) {
            Text(title).font(.subheadline.weight(.semibold))
            Chart {
                ForEach(lines) { line in
                    ForEach(line.points) { point in
                        LineMark(x: .value(xLabel, point.x), y: .value(line.name, point.y), series: .value("Series", line.name))
                            .foregroundStyle(by: .value("Series", line.name))
                            .lineStyle(StrokeStyle(lineWidth: contrast == .increased ? 2.5 : 1.5))
                            .interpolationMethod(.linear)
                    }
                }
            }
            .chartForegroundStyleScale(domain: lines.map(\.name), range: lines.map(\.color))
            .chartLegend(lines.count > 1 ? .visible : .hidden)
            .chartLegend(position: .bottom, spacing: Theme.Space.tight)
            .chartXAxis { AxisMarks(values: .automatic(desiredCount: 4)) { value in
                AxisGridLine()
                AxisValueLabel { if let x = value.as(Double.self) { Text(verbatim: Formatting.count(Int(x))) } }
            } }
            .chartYAxis { AxisMarks(values: .automatic(desiredCount: 4)) { value in
                AxisGridLine()
                AxisValueLabel { if let y = value.as(Double.self) { Text(verbatim: Formatting.number(y)) } }
            } }
            .modifier(LogScale(enabled: logScale))
            .frame(height: height)
            .overlay {
                if lines.allSatisfy(\.points.isEmpty) {
                    Text("No updates yet").font(.callout).foregroundStyle(.secondary)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(title))
        .accessibilityValue(Text(verbatim: summary))
    }

    private var summary: String {
        let parts = lines.compactMap { line -> String? in
            guard let last = line.points.last, let first = line.points.first else { return nil }
            let trend = last.y > first.y ? String(localized: "up from") : (last.y < first.y ? String(localized: "down from") : String(localized: "unchanged at"))
            return String(localized: "\(line.name) \(Formatting.number(last.y)), \(trend) \(Formatting.number(first.y))")
        }
        return parts.isEmpty ? String(localized: "No data yet") : parts.joined(separator: "; ")
    }
}

private struct LogScale: ViewModifier {
    let enabled: Bool
    func body(content: Content) -> some View {
        if enabled { content.chartYScale(type: .log) } else { content }
    }
}

/// Mean reward terms stacked against steps, each term in its fixed colour.
struct RewardTermsChart: View {
    let series: [ChartSeries]
    var height: CGFloat = Theme.Size.chartHeight

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.tight) {
            Text("Reward terms").font(.subheadline.weight(.semibold))
            Chart {
                ForEach(series) { term in
                    ForEach(term.points) { point in
                        AreaMark(x: .value("Steps", point.x), y: .value("Mean value", point.y), stacking: .standard)
                            .foregroundStyle(by: .value("Term", Formatting.plainWords(term.name)))
                            .interpolationMethod(.linear)
                    }
                }
            }
            .chartForegroundStyleScale(domain: series.map { Formatting.plainWords($0.name) },
                                       range: series.indices.map(Theme.Chart.rewardTerm(at:)))
            .chartLegend(position: .bottom, spacing: Theme.Space.tight)
            .chartXAxis { AxisMarks(values: .automatic(desiredCount: 4)) { value in
                AxisGridLine()
                AxisValueLabel { if let x = value.as(Double.self) { Text(verbatim: Formatting.count(Int(x))) } }
            } }
            .frame(height: height + 40)
            .overlay { if series.isEmpty { Text("No reward terms yet").font(.callout).foregroundStyle(.secondary) } }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("Reward terms"))
        .accessibilityValue(Text(verbatim: series.compactMap { term in
            term.points.last.map { "\(Formatting.plainWords(term.name)) \(Formatting.number($0.y))" }
        }.joined(separator: "; ")))
    }
}
