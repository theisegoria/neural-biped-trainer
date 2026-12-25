import NeuralBipedKit
import SwiftUI

/// The training queue: jobs run one after another, each a new run of a project with optional overrides. Waiting jobs
/// can be reordered, edited and cancelled.
struct QueueWindow: View {
    @Environment(StudioModel.self) private var studio
    @State private var selection: QueueJob.ID?
    @State private var editing: QueueJob?

    var body: some View {
        let queue = studio.queue
        Group {
            if queue.jobs.isEmpty {
                ContentUnavailableView {
                    Label("No Training Jobs", systemImage: "list.number")
                } description: {
                    Text("Add a project to the queue to train it after the current run, with a different seed or budget if you like. Jobs run one after another.")
                } actions: {
                    Button("Add Selected Project") { studio.enqueueCurrentProject() }
                        .disabled(!studio.canUseCurrentProject)
                }
            } else {
                List(selection: $selection) {
                    ForEach(queue.jobs) { job in
                        JobRow(job: job)
                            .tag(job.id)
                            .moveDisabled(job.state != .waiting)
                            .contextMenu {
                                Button("Edit Overrides…") { editing = job }.disabled(job.state != .waiting)
                                Button("Cancel Job", role: .destructive) { studio.cancelJob(job) }.disabled(!job.isActive)
                                Button("Remove") { queue.remove(job.id) }.disabled(job.state == .running)
                            }
                    }
                    .onMove { queue.move(fromOffsets: $0, toOffset: $1) }
                }
                .listStyle(.inset)
            }
        }
        .frame(minWidth: 520, idealWidth: 720, minHeight: 360, idealHeight: 500)
        .navigationTitle(Text("Training Queue"))
        .navigationSubtitle(subtitle)
        .sheet(item: $editing) { job in OverridesSheet(job: job) }
        .toolbar { toolbar }
    }

    private var subtitle: String {
        let waiting = studio.queue.waiting.count
        if studio.queue.isProcessing { return String(localized: "Running · \(waiting) waiting") }
        return waiting == 0 ? "" : String(localized: "\(waiting) waiting")
    }

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
        let queue = studio.queue
        ToolbarItemGroup(placement: .primaryAction) {
            if queue.isProcessing {
                Button { studio.pauseQueue() } label: { Label("Pause Queue", systemImage: "pause.fill") }
                    .help(String(localized: "Finish the current job, then stop starting new ones"))
            } else {
                Button { studio.startQueue() } label: { Label("Run Queue", systemImage: "play.fill") }
                    .disabled(queue.next == nil)
                    .help(String(localized: "Run the waiting jobs one after another"))
            }
        }
        ToolbarSpacer(.fixed, placement: .primaryAction)
        ToolbarItemGroup(placement: .primaryAction) {
            Button { studio.enqueueCurrentProject() } label: { Label("Add Job", systemImage: "plus") }
                .disabled(!studio.canUseCurrentProject)
                .keyboardShortcut("n", modifiers: [.command, .option])
                .help(String(localized: "Add the selected project as a job (⌥⌘N)"))
            let job = selection.flatMap { id in queue.jobs.first { $0.id == id } }
            Button { if let job { queue.move(job.id, by: -1) } } label: { Label("Move Up", systemImage: "arrow.up") }
                .disabled(job?.state != .waiting)
                .keyboardShortcut(.upArrow, modifiers: [.command, .option])
                .help(String(localized: "Run this job earlier (⌥⌘↑)"))
            Button { if let job { queue.move(job.id, by: 1) } } label: { Label("Move Down", systemImage: "arrow.down") }
                .disabled(job?.state != .waiting)
                .keyboardShortcut(.downArrow, modifiers: [.command, .option])
                .help(String(localized: "Run this job later (⌥⌘↓)"))
            Button { if let job { editing = job } } label: { Label("Overrides", systemImage: "slider.horizontal.3") }
                .disabled(job?.state != .waiting)
                .help(String(localized: "Change this job's seed, budget or learning rate"))
            Button { if let job { studio.cancelJob(job) } } label: { Label("Cancel Job", systemImage: "xmark.circle") }
                .disabled(job?.isActive != true)
                .keyboardShortcut(.delete, modifiers: [.command])
                .help(String(localized: "Cancel this job (⌘⌫)"))
            Button { queue.clearCompleted() } label: { Label("Clear Completed", systemImage: "trash") }
                .disabled(!queue.jobs.contains { !$0.isActive })
                .help(String(localized: "Remove finished, failed and cancelled jobs from the list"))
        }
    }
}

private struct JobRow: View {
    let job: QueueJob

    var body: some View {
        HStack(spacing: Theme.Space.medium) {
            Image(systemName: job.state.symbol)
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(job.state == .failed ? AnyShapeStyle(Theme.bad) : job.state == .finished ? AnyShapeStyle(Theme.good) : AnyShapeStyle(.tint))
                .frame(width: Theme.Size.rowIcon)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                Text(verbatim: job.projectName).font(.headline)
                Text(verbatim: job.overrides.summary).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: Theme.Space.hairline) {
                Text(job.state.title).font(.callout)
                if let run = job.run { Text(verbatim: run.lastPathComponent).font(.caption).foregroundStyle(.secondary) }
            }
        }
        .padding(.vertical, Theme.Space.tight)
        .accessibilityElement(children: .combine)
    }
}

/// Edits a waiting job's overrides: each is off (use the project's value) or a value of its own.
private struct OverridesSheet: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.dismiss) private var dismiss
    let job: QueueJob
    @State private var overrides = JobOverrides()

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.regular) {
            Text("Overrides for \(job.projectName)").font(.title3.weight(.semibold))
            Form {
                OverrideRow(title: "Seed", value: Binding(get: { overrides.seed.map(Double.init) }, set: { overrides.seed = $0.map { UInt64(max($0, 0)) } }),
                            defaultValue: 1, format: .number.grouping(.never).precision(.fractionLength(0)))
                OverrideRow(title: "Total steps", value: Binding(get: { overrides.totalSteps.map(Double.init) }, set: { overrides.totalSteps = $0.map { Int(max($0, 100_000)) } }),
                            defaultValue: 100_000_000, format: .number.precision(.fractionLength(0)))
                OverrideRow(title: "Environments", value: Binding(get: { overrides.environmentCount.map(Double.init) }, set: { overrides.environmentCount = $0.map { Int(min(max($0, 1), 4096)) } }),
                            defaultValue: Double(RunConfiguration.defaultEnvironmentCount), format: .number.precision(.fractionLength(0)))
                OverrideRow(title: "Learning rate", value: Binding(get: { overrides.learningRate }, set: { overrides.learningRate = $0.map { min(max($0, 1e-6), 1e-2) } }),
                            defaultValue: 3e-4, format: .number.precision(.significantDigits(1...4)))
            }
            .formStyle(.grouped)
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") {
                    studio.queue.update(job.id) { $0.overrides = overrides }
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(Theme.Space.large)
        .frame(minWidth: 420, idealWidth: 480)
        .onAppear { overrides = job.overrides }
    }
}

private struct OverrideRow: View {
    let title: LocalizedStringKey
    @Binding var value: Double?
    let defaultValue: Double
    let format: FloatingPointFormatStyle<Double>

    var body: some View {
        LabeledContent {
            HStack {
                if value != nil {
                    TextField(title, value: Binding(get: { value ?? defaultValue }, set: { value = $0 }), format: format)
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                        .multilineTextAlignment(.trailing)
                        .frame(minWidth: 80, idealWidth: 120, maxWidth: 160)
                }
                Toggle(title, isOn: Binding(get: { value != nil }, set: { value = $0 ? defaultValue : nil }))
                    .labelsHidden()
                    .accessibilityLabel(Text("Override \(Text(title))"))
            }
        } label: {
            Text(title)
        }
    }
}
