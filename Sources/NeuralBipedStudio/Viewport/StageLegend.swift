import SwiftUI

/// A small key to the overlays that are on: colour plus symbol plus words, so nothing depends on colour alone.
struct StageLegend: View {
    var stage: StageModel

    var body: some View {
        let shown = StageOverlay.allCases.filter { stage.isShowing($0) }
        if !shown.isEmpty {
            VStack(alignment: .leading, spacing: 4) {
                ForEach(shown) { overlay in
                    if overlay == .velocity {
                        if let reading = stage.motionReading {
                            Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 2) {
                                GridRow {
                                    Color.clear.frame(width: 1, height: 1)
                                    Text("Target").foregroundStyle(StagePalette.color(StagePalette.commanded))
                                    Text("Actual").foregroundStyle(StagePalette.color(StagePalette.actual))
                                }
                                motionRow("Forward · m/s", reading, axis: 0)
                                motionRow("Lateral · m/s", reading, axis: 1)
                                motionRow("Turn · rad/s", reading, axis: 2)
                            }.monospacedDigit()
                        } else {
                            row(symbol: "arrow.right", color: StagePalette.commanded, text: "Commanded velocity")
                            row(symbol: "arrow.right", color: StagePalette.actual, text: "Actual velocity")
                        }
                    } else {
                        row(symbol: overlay.symbol, color: StagePalette.color(for: overlay), text: overlay.title)
                    }
                }
            }
            .font(.caption)
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .accessibilityElement(children: .contain)
        }
    }

    private func motionRow(_ label: LocalizedStringKey, _ reading: StageMotionReading, axis: Int) -> some View {
        GridRow {
            Text(label).foregroundStyle(.secondary).gridColumnAlignment(.leading)
            Text(reading.target[axis], format: .number.precision(.fractionLength(2)))
            Text(reading.observed[axis], format: .number.precision(.fractionLength(2)))
        }
    }

    private func row(symbol: String, color: SIMD3<Float>, text: String) -> some View {
        Label {
            Text(text).foregroundStyle(.secondary)
        } icon: {
            Image(systemName: symbol).foregroundStyle(StagePalette.color(color)).frame(width: 16)
        }
    }
}

/// A quiet message on the backdrop: no character yet, or waiting for the first frame. Not an error.
struct StagePlaceholder: View {
    var title: String
    var detail: String?
    var symbol: String?

    var body: some View {
        VStack(spacing: 10) {
            if let symbol {
                Image(systemName: symbol)
                    .font(.system(size: 40, weight: .light))
                    .foregroundStyle(.tertiary)
            } else {
                ProgressView().controlSize(.small)
            }
            Text(title).font(.headline).foregroundStyle(.secondary)
            if let detail {
                Text(detail).font(.callout).foregroundStyle(.tertiary).multilineTextAlignment(.center)
            }
        }
        .padding(24)
        .accessibilityElement(children: .combine)
    }
}
