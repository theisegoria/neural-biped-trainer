import SwiftUI

/// The checks before a long run: each passes, warns or fails with its reason. A failure blocks the start.
struct PreflightSheet: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        let report = studio.preflight?.report
        VStack(alignment: .leading, spacing: Theme.Space.regular) {
            HStack(spacing: Theme.Space.medium) {
                Image(systemName: "checklist").font(.system(size: Theme.Size.sheetIcon)).foregroundStyle(.tint).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                    Text("Before Training").font(.title2.weight(.semibold))
                    Text(headline(report)).font(.callout).foregroundStyle(.secondary)
                }
            }
            if let report {
                VStack(spacing: 0) {
                    ForEach(report.checks) { check in
                        PreflightRow(check: check)
                        if check.id != report.checks.last?.id { Divider() }
                    }
                }
                .padding(.horizontal, Theme.Space.medium)
                .background(.background.secondary, in: .rect(cornerRadius: Theme.Radius.small))
            } else {
                HStack(spacing: Theme.Space.small) {
                    ProgressView().controlSize(.small)
                    Text("Checking…").foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, minHeight: 120)
            }
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { studio.cancelPreflight() }
                    .keyboardShortcut(.cancelAction)
                Button("Start Training") { studio.confirmPreflight() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(report?.canStart != true)
                    .help(report?.canStart == false ? String(localized: "Fix the failed checks first") : String(localized: "Start the run"))
            }
        }
        .padding(Theme.Space.large)
        .frame(minWidth: 440, idealWidth: Theme.Size.sheetWidth, maxWidth: 680)
    }

    private func headline(_ report: PreflightReport?) -> String {
        guard let report else { return String(localized: "Checking the settings and this Mac.") }
        if report.failures > 0 { return String(localized: "\(report.failures) checks failed. Fix them before starting.") }
        if report.warnings > 0 { return String(localized: "Ready, with \(report.warnings) warnings.") }
        return String(localized: "Everything is ready.")
    }
}

private struct PreflightRow: View {
    let check: PreflightCheck

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: Theme.Space.medium) {
            Image(systemName: check.outcome.symbol)
                .foregroundStyle(check.outcome == .pass ? Theme.good : check.outcome == .warn ? Theme.caution : Theme.bad)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                Text(verbatim: check.title).font(.callout.weight(.semibold))
                Text(verbatim: check.message).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            Text(check.outcome.title).font(.caption).foregroundStyle(.secondary)
        }
        .padding(.vertical, Theme.Space.small)
        .accessibilityElement(children: .combine)
    }
}

/// Names a new project.
struct NewProjectSheet: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.dismiss) private var dismiss
    @State private var name = String(localized: "Walking")

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.regular) {
            Text("New Project").font(.title2.weight(.semibold))
            Text("A project holds related runs and the settings the next one starts from.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            TextField("Name", text: $name).textFieldStyle(.roundedBorder)
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Create") {
                    studio.newProject(named: name)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(Theme.Space.large)
        .frame(minWidth: 380, idealWidth: 440)
    }
}
