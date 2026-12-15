import SwiftUI

/// A run in the sidebar: a state glyph (never colour alone), its name, best score and duration.
struct RunRow: View {
    let run: RunSummary

    var body: some View {
        HStack(spacing: Theme.Space.small) {
            RunStateGlyph(state: run.state, progress: run.progress)
                .frame(width: Theme.Size.rowIcon)
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                Text(verbatim: run.name).lineLimit(1).truncationMode(.middle)
                HStack(spacing: Theme.Space.tight) {
                    Text(run.state.title)
                    if let duration = run.duration, duration > 0 {
                        Text(verbatim: "·")
                        Text(verbatim: Formatting.duration(duration))
                    }
                }
                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer(minLength: Theme.Space.tight)
            if let best = run.bestScore {
                Text(verbatim: Formatting.score(best))
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .help(String(localized: "Best evaluation score"))
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(verbatim: run.name))
        .accessibilityValue(Text(accessibilityValue))
    }

    private var accessibilityValue: String {
        var parts = [run.state.title]
        if let best = run.bestScore { parts.append(String(localized: "best score \(Formatting.score(best))")) }
        if let duration = run.duration, duration > 0 { parts.append(Formatting.duration(duration)) }
        return parts.joined(separator: ", ")
    }
}

/// The state symbol, with a progress ring while training.
struct RunStateGlyph: View {
    let state: RunDisplayState
    var progress: Double?

    var body: some View {
        ZStack {
            if state == .training || state == .evaluating, let progress {
                Circle().stroke(Color.secondary.opacity(0.25), lineWidth: 2)
                Circle().trim(from: 0, to: min(max(progress, 0.02), 1))
                    .stroke(Theme.accent, style: StrokeStyle(lineWidth: 2, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                Image(systemName: state.symbol).font(.system(size: 10, weight: .semibold)).foregroundStyle(.tint)
            } else {
                Image(systemName: state.symbol)
                    .symbolRenderingMode(.hierarchical)
                    .foregroundStyle(tint)
            }
        }
        .frame(width: 20, height: 20)
        .accessibilityHidden(true)
    }

    private var tint: AnyShapeStyle {
        switch state {
        case .finished: AnyShapeStyle(Theme.good)
        case .failed: AnyShapeStyle(Theme.bad)
        case .interrupted: AnyShapeStyle(Theme.caution)
        case .training, .evaluating, .preparing, .paused, .reference: AnyShapeStyle(.tint)
        case .draft, .stopped: AnyShapeStyle(.secondary)
        }
    }
}
