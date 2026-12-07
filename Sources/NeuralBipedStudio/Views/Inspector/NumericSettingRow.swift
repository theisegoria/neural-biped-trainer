import SwiftUI

/// One numeric setting: typed entry, a stepper, its unit, reset-to-default when changed, and its validation message
/// underneath.
struct NumericSettingRow: View {
    let field: SettingField
    let value: Double
    let issue: SettingsIssue?
    let isEditable: Bool
    let set: (Double) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.tight) {
            LabeledContent {
                HStack(spacing: Theme.Space.tight) {
                    // The row's label names the field; in a form the field would otherwise show its title again.
                    entry
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                        .multilineTextAlignment(.trailing)
                        .frame(minWidth: 64, idealWidth: 96, maxWidth: 130)
                        .accessibilityLabel(Text(verbatim: field.title))
                    if !field.unit.isEmpty {
                        Text(verbatim: field.unit).font(.callout).foregroundStyle(.secondary).accessibilityHidden(true)
                    }
                    Stepper(field.title, value: Binding(get: { value }, set: { set(min(max($0, field.range.lowerBound), field.range.upperBound)) }),
                            in: field.range, step: field.step)
                        .labelsHidden()
                        .accessibilityLabel(Text(verbatim: field.title))
                        .accessibilityValue(Text(verbatim: valueText))
                    resetButton
                }
            } label: {
                Text(verbatim: field.title).help(field.help)
            }
            if let issue {
                Label { Text(verbatim: issue.message) } icon: {
                    Image(systemName: issue.severity == .error ? "xmark.octagon.fill" : "exclamationmark.triangle.fill")
                }
                .font(.caption)
                .foregroundStyle(issue.severity == .error ? Theme.bad : Theme.caution)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityLabel(Text("\(issue.severity == .error ? String(localized: "Error") : String(localized: "Warning")): \(issue.message)"))
            }
        }
        .disabled(!isEditable)
    }

    private var valueText: String { field.format(value) + (field.unit.isEmpty ? "" : " \(field.unit)") }

    @ViewBuilder private var entry: some View {
        let binding = Binding<Double>(get: { value }, set: { set($0) })
        if field.isPercent {
            TextField(field.title, value: binding, format: .percent.precision(.fractionLength(0...1)))
        } else if field.isInteger {
            TextField(field.title, value: binding, format: .number.precision(.fractionLength(0)))
        } else {
            TextField(field.title, value: binding, format: .number.precision(.significantDigits(1...6)))
        }
    }

    /// Shown only when the value differs from the default; keeps its space so rows don't shift.
    private var resetButton: some View {
        let changed = abs(value - field.defaultValue) > max(abs(field.defaultValue), 1e-12) * 1e-6
        return Button { set(field.defaultValue) } label: { Image(systemName: "arrow.uturn.backward.circle.fill") }
            .buttonStyle(.borderless)
            .foregroundStyle(.secondary)
            .opacity(changed ? 1 : 0)
            .disabled(!changed)
            .accessibilityHidden(!changed)
            .help(String(localized: "Reset to \(field.format(field.defaultValue))"))
            .accessibilityLabel(Text("Reset \(field.title) to its default"))
    }
}
