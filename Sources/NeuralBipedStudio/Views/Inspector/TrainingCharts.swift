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
    /// Vertical lines at stage changes and saturation events, drawn behind the series.
    var markers: [ChartMarker] = []
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.tight) {
            Text(title).font(.subheadline.weight(.semibold))
            Chart {
                ForEach(markers) { marker in
                    RuleMark(x: .value(xLabel, marker.x))
                        .foregroundStyle(marker.style.color.opacity(contrast == .increased ? 1 : 0.75))
                        .lineStyle(marker.style.stroke(increasedContrast: contrast == .increased))
                }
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
        var parts = lines.compactMap { line -> String? in
            guard let last = line.points.last, let first = line.points.first else { return nil }
            let trend = last.y > first.y ? String(localized: "up from") : (last.y < first.y ? String(localized: "down from") : String(localized: "unchanged at"))
            return String(localized: "\(line.name) \(Formatting.number(last.y)), \(trend) \(Formatting.number(first.y))")
        }
        if parts.isEmpty { return String(localized: "No data yet") }
        let stageChanges = markers.filter { $0.style != .saturation }.count
        if stageChanges > 0 { parts.append(String(localized: "\(stageChanges) stage changes marked")) }
        return parts.joined(separator: "; ")
    }
}

/// A vertical line on a training chart: a stage change, or actions pinned at their limits. Each kind has its own dash
/// pattern as well as its own colour.
struct ChartMarker: Identifiable, Equatable {
    enum Style: Equatable, CaseIterable {
        /// Promoted to the next curriculum stage.
        case promotion
        /// Stepped back, or rolled back into an earlier stage.
        case stepBack
        /// The supervisor saw actions pinned at their limits.
        case saturation

        var color: Color {
            switch self {
            case .promotion: Theme.good
            case .stepBack: Theme.caution
            case .saturation: Theme.bad
            }
        }

        var title: String {
            switch self {
            case .promotion: String(localized: "Promotion")
            case .stepBack: String(localized: "Step back or rollback")
            case .saturation: String(localized: "Actions at limits")
            }
        }

        func stroke(increasedContrast: Bool = false) -> StrokeStyle {
            let width: CGFloat = increasedContrast ? 1.5 : 1
            return switch self {
            case .promotion: StrokeStyle(lineWidth: width)
            case .stepBack: StrokeStyle(lineWidth: width, dash: [4, 3])
            case .saturation: StrokeStyle(lineWidth: width, dash: [1, 3])
            }
        }
    }

    let id: String
    let x: Double
    let style: Style

    /// The chart markers for a run's retention signals: every stage change, and each action-saturation intervention.
    /// Markers whose update the metrics do not cover are left out.
    static func markers(for retention: RetentionSignals) -> [ChartMarker] {
        retention.markers.compactMap { marker in
            guard let x = marker.step else { return nil }
            let style: Style
            switch marker.kind {
            case .promoted: style = .promotion
            case .steppedBack, .rolledBack: style = .stepBack
            case .intervention:
                guard marker.isActionSaturation else { return nil }
                style = .saturation
            }
            return ChartMarker(id: marker.id, x: x, style: style)
        }
    }
}

/// The key to the marker lines on the charts above it: only the kinds present.
struct ChartMarkerLegend: View {
    let markers: [ChartMarker]

    var body: some View {
        let styles = ChartMarker.Style.allCases.filter { style in markers.contains { $0.style == style } }
        if !styles.isEmpty {
            HStack(spacing: Theme.Space.medium) {
                ForEach(styles, id: \.self) { style in
                    HStack(spacing: Theme.Space.tight) {
                        Path { path in
                            path.move(to: CGPoint(x: 0, y: 6))
                            path.addLine(to: CGPoint(x: 18, y: 6))
                        }
                        .stroke(style.color, style: style.stroke(increasedContrast: true))
                        .frame(width: 18, height: 12)
                        Text(verbatim: style.title)
                    }
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .accessibilityElement(children: .combine)
        }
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
        let names = series.map { Formatting.plainWords($0.name) }
        let colors = series.indices.map(Theme.Chart.rewardTerm(at:))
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
            .chartForegroundStyleScale(domain: names, range: colors)
            // The legend is drawn below, outside the chart: a run with twenty-odd terms gave the chart's own legend
            // the whole frame, flattened the plot and overflowed into the next chart.
            .chartLegend(.hidden)
            .chartXAxis { AxisMarks(values: .automatic(desiredCount: 4)) { value in
                AxisGridLine()
                AxisValueLabel { if let x = value.as(Double.self) { Text(verbatim: Formatting.count(Int(x))) } }
            } }
            .frame(height: height)
            .overlay { if series.isEmpty { Text("No reward terms yet").font(.callout).foregroundStyle(.secondary) } }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 140), spacing: Theme.Space.small, alignment: .leading)],
                      alignment: .leading, spacing: Theme.Space.hairline) {
                ForEach(Array(zip(names, colors).enumerated()), id: \.offset) { _, term in
                    HStack(spacing: Theme.Space.tight) {
                        Circle().fill(term.1).frame(width: 8, height: 8)
                        Text(verbatim: term.0).lineLimit(1).truncationMode(.tail)
                    }
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("Reward terms"))
        .accessibilityValue(Text(verbatim: series.compactMap { term in
            term.points.last.map { "\(Formatting.plainWords(term.name)) \(Formatting.number($0.y))" }
        }.joined(separator: "; ")))
    }
}
