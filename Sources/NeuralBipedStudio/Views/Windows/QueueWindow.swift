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
            if queue.cannotLoad {
                ContentUnavailableView {
                    Label("Cannot Open Training Queue", systemImage: "exclamationmark.triangle")
                } description: {
                    Text("The saved queue is unchanged. Restore queue.json or open it in the version that saved it.")
                } actions: {
                    Button("Try Again") { Task { await queue.load() } }
                }
            } else if !queue.canEdit {
                ProgressView()
            } else if queue.jobs.isEmpty {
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
                        HStack {
                            JobRow(job: job)
                            if job.needsProjectReview { ReviewProjectButton(job: job) }
                        }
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
        let waiting = studio.queue.waiting.lazy.filter { !$0.needsProjectReview }.count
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
                .disabled(!studio.canUseCurrentProject || !queue.canEdit)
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

private struct ReviewProjectButton: View {
    @Environment(StudioModel.self) private var studio
    @State private var reviewing = false
    let job: QueueJob

    var body: some View {
        Button("Review…") { reviewing = true }
            .buttonStyle(.bordered)
            .disabled(studio.queue.isProcessing)
            .help(String(localized: "Pause the queue to review this job’s missing settings."))
            .confirmationDialog("Missing project settings", isPresented: $reviewing, titleVisibility: .visible) {
                Button("Require Restored Settings") { studio.queue.resolveProject(job.id, requireFile: true) }
                Button("Allow Defaults If Missing") { studio.queue.resolveProject(job.id, requireFile: false) }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("This older job has no project.json. Restore the file or allow the default character and settings if the file is still missing. Your job overrides will be kept.\n\n\(job.project.path)")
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
                Text(job.needsProjectReview ? String(localized: "Needs Review") : job.state.title).font(.callout)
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
                // Keep integers in their native types. Double rounds UInt64.max beyond the seed range.
                OverrideRow(title: "Seed", value: $overrides.seed, defaultValue: 1, range: 0...UInt64.max,
                            format: Formatting.seed)
                OverrideRow(title: "Total steps", value: $overrides.totalSteps, defaultValue: 100_000_000,
                            range: 100_000...Int.max, format: IntegerFormatStyle<Int>.number)
                OverrideRow(title: "Environments", value: $overrides.environmentCount, defaultValue: RunConfiguration.defaultEnvironmentCount,
                            range: 1...4096, format: IntegerFormatStyle<Int>.number)
                OverrideRow(title: "Learning rate", value: $overrides.learningRate, defaultValue: 3e-4, range: 1e-6...1e-2,
                            format: FloatingPointFormatStyle<Double>.number.precision(.significantDigits(1...4)))
            }
            .formStyle(.grouped)
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") {
                    studio.queue.update(job.id) { if $0.state == .waiting { $0.overrides = overrides } }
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

private struct OverrideRow<Value: Comparable & Sendable, Format: ParseableFormatStyle>: View
where Format.FormatInput == Value, Format.FormatOutput == String {
    let title: LocalizedStringKey
    @Binding var value: Value?
    let defaultValue: Value
    let range: ClosedRange<Value>
    let format: Format

    var body: some View {
        LabeledContent {
            HStack {
                if value != nil {
                    TextField(title, value: Binding(get: { value ?? defaultValue }, set: { input in
                        if input < range.lowerBound { value = range.lowerBound }
                        else if input > range.upperBound { value = range.upperBound }
                        else if range.contains(input) { value = input }
                    }), format: format)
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
