import AppKit
import NeuralBipedKit
import SwiftUI

/// What a run's export folder holds: the bundle's manifest and its validation report.
struct ExportInfo: Sendable, Equatable {
    var manifest: PolicyManifest?
    var validation: PolicyValidationReport?
    var evaluation: EvaluationReport?

    static func remember(_ destination: URL, for run: URL) throws {
        try FormatsJSON.write(destination.path, to: run.appendingPathComponent("studio-export-location.json"))
    }

    static func location(for run: URL) -> URL {
        if let path = try? FormatsJSON.read(String.self, from: run.appendingPathComponent("studio-export-location.json")) {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        return RunLayout.url(RunLayout.export, in: run)
    }

    static func load(from folder: URL) -> ExportInfo {
        return ExportInfo(manifest: try? FormatsJSON.read(PolicyManifest.self, from: folder.appendingPathComponent(PolicyBundle.manifestName)),
                          validation: try? FormatsJSON.read(PolicyValidationReport.self, from: folder.appendingPathComponent(PolicyBundle.validationName)),
                          evaluation: try? FormatsJSON.read(EvaluationReport.self, from: folder.appendingPathComponent(NeuralBipedCommands.bundleEvaluationName)))
    }
}

/// Bundle options, the destination, and the last export's validation.
struct ExportTab: View {
    @Environment(StudioModel.self) private var studio
    @State private var options = ExportOptions()
    @State private var hasBest = false
    @State private var destination: URL?
    @State private var lastExportLocation: URL?
    @State private var info = ExportInfo()

    var body: some View {
        if let session = studio.session {
            let export = studio.availability(.export)
            let target = destination ?? lastExportLocation ?? RunLayout.url(RunLayout.export, in: session.url)
            Form {
                Section {
                    Picker("Precision", selection: $options.precision) {
                        Text("16-bit").tag(CoreMLPolicyExporter.Precision.float16)
                        Text("32-bit").tag(CoreMLPolicyExporter.Precision.float32)
                    }
                    Picker("Batch", selection: $options.batch) {
                        ForEach(ExportOptions.Batch.allCases) { Text($0.title).tag($0) }
                    }
                    Picker("Checkpoint", selection: $options.useBestCheckpoint) {
                        Text("Best evaluated").tag(true).disabled(!hasBest)
                        Text("Latest").tag(false)
                    }
                } header: {
                    Text("Bundle")
                } footer: {
                    Text("The bundle holds the policy as Core ML and ONNX, with a manifest of its observation and action layout.")
                }
                Section("Destination") {
                    LabeledContent("Folder") {
                        Text(verbatim: target.path(percentEncoded: false).replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                            .lineLimit(1).truncationMode(.middle)
                    }
                    Button("Choose…") { chooseDestination(run: session.name) }
                }
                Section {
                    Button { studio.export(to: target, options: options) } label: {
                        Label("Export Policy", systemImage: "square.and.arrow.up").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(!export.isEnabled || lastExportLocation == nil)
                    .help(export.reason ?? String(localized: "Write the policy bundle"))
                }
                ForEach(studio.exports.filter { $0.run.path == session.url.path }) { job in
                    Section {
                        LabeledContent("Checkpoint update", value: job.update.formatted())
                        LabeledContent("Destination", value: job.destination.lastPathComponent)
                        switch job.state {
                        case .waiting:
                            Text("Queued until training and evaluation finish.")
                            Button("Cancel Export") { studio.removeExport(job) }
                        case .exporting:
                            ProgressView("Exporting and validating…")
                        case .failed:
                            Text(job.failure ?? "Export failed.").foregroundStyle(.secondary)
                            Button("Retry Export") { studio.retryExport(job) }
                            Button("Remove Request") { studio.removeExport(job) }
                        }
                    } header: { Text("Export request") }
                }
                ValidationSection(info: info, hasExport: info.manifest != nil)
            }
            .formStyle(.grouped)
            .task(id: "\(session.url.path)-\(session.snapshot.hasCheckpoint)-\(session.status?.bestEvaluationScore != nil)-\(session.snapshot.hasExport)-\(studio.exportRevision[session.url, default: 0])") {
                let run = session.url
                let (folder, latest, bestExists) = await Task.detached {
                    let folder = ExportInfo.location(for: run)
                    let store = CheckpointStore(run: run, healthyWindow: 0)
                    return (folder, ExportInfo.load(from: folder), FileManager.default.fileExists(atPath: store.bestURL.path))
                }.value
                guard !Task.isCancelled else { return }
                hasBest = bestExists
                if !bestExists { options.useBestCheckpoint = false }
                lastExportLocation = folder
                info = latest
            }
        } else {
            NeedsRunPlaceholder(title: "No Run Selected", symbol: "shippingbox", message: "Select a trained run to export its policy.")
        }
    }

    private func chooseDestination(run: String) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = String(localized: "Choose")
        panel.message = String(localized: "Choose an empty folder for \(run), or an existing policy bundle to replace.")
        if panel.runModal() == .OK { destination = panel.url }
    }
}

/// The export's validation: whether Core ML reproduces the trained network, and where it was checked.
private struct ValidationSection: View {
    let info: ExportInfo
    let hasExport: Bool

    var body: some View {
        Section("Validation") {
            if let validation = info.validation {
                LabeledContent("Numerical parity") {
                    PassBadge(passed: validation.exportsMatchPolicy && validation.coreMLMaxAbsoluteError <= validation.tolerance)
                }
                if let evaluation = info.evaluation {
                    LabeledContent("Locomotion evaluation") { PassBadge(passed: evaluation.passed) }
                }
                if let update = info.manifest?.provenance["checkpointUpdate"] {
                    LabeledContent("Checkpoint update", value: update)
                }
                LabeledContent("Checked on", value: Self.computeUnits(validation.computeUnits))
                LabeledContent("Precision", value: validation.precision == .float16 ? String(localized: "16-bit") : String(localized: "32-bit"))
                LabeledContent("Largest error") {
                    Text(verbatim: "\(Formatting.number(validation.coreMLMaxAbsoluteError)) (\(String(localized: "limit")) \(Formatting.number(validation.tolerance)))")
                        .monospacedDigit()
                }
                LabeledContent("ONNX and archive match", value: validation.exportsMatchPolicy ? String(localized: "Yes") : String(localized: "No"))
                LabeledContent("Samples", value: validation.sampleCount.formatted())
            } else {
                Text(hasExport ? "The bundle has not been validated." : "Nothing has been exported from this run yet.")
                    .foregroundStyle(.secondary)
            }
            if let manifest = info.manifest {
                LabeledContent("Character", value: manifest.characterName)
                LabeledContent("Observations", value: manifest.observationCount.formatted())
                LabeledContent("Actions", value: manifest.actionCount.formatted())
            }
        }
    }

    static func computeUnits(_ value: String) -> String {
        switch value {
        case "cpuOnly": String(localized: "CPU")
        case "cpuAndNeuralEngine": String(localized: "CPU and Neural Engine")
        case "cpuAndGPU": String(localized: "CPU and GPU")
        case "all": String(localized: "CPU, GPU and Neural Engine")
        default: value
        }
    }
}
