import AppKit
import NeuralBipedKit
import SwiftUI

/// What a run's export folder holds: the bundle's manifest and its validation report.
struct ExportInfo: Sendable, Equatable {
    var manifest: PolicyManifest?
    var validation: PolicyValidationReport?

    static func load(from run: URL) -> ExportInfo {
        let folder = RunLayout.url(RunLayout.export, in: run)
        return ExportInfo(manifest: try? FormatsJSON.read(PolicyManifest.self, from: folder.appendingPathComponent(PolicyBundle.manifestName)),
                          validation: try? FormatsJSON.read(PolicyValidationReport.self, from: folder.appendingPathComponent(PolicyBundle.validationName)))
    }
}

/// Bundle options, the destination, and the last export's validation.
struct ExportTab: View {
    @Environment(StudioModel.self) private var studio
    @State private var options = ExportOptions()
    @State private var destination: URL?
    @State private var info = ExportInfo()

    var body: some View {
        if let session = studio.session {
            let export = studio.availability(.export)
            Form {
                Section {
                    Picker("Precision", selection: $options.precision) {
                        Text("16-bit (Neural Engine)").tag(CoreMLPolicyExporter.Precision.float16)
                        Text("32-bit").tag(CoreMLPolicyExporter.Precision.float32)
                    }
                    Picker("Batch", selection: $options.batch) {
                        ForEach(ExportOptions.Batch.allCases) { Text($0.title).tag($0) }
                    }
                    Picker("Checkpoint", selection: $options.useBestCheckpoint) {
                        Text("Best evaluated").tag(true)
                        Text("Latest").tag(false)
                    }
                } header: {
                    Text("Bundle")
                } footer: {
                    Text("The bundle holds the policy as Core ML and ONNX, with a manifest of its observation and action layout. 16-bit runs on the Neural Engine, as a shipped game would run it.")
                }
                Section("Destination") {
                    LabeledContent("Folder") {
                        Text(verbatim: destination.map { $0.path(percentEncoded: false).replacingOccurrences(of: NSHomeDirectory(), with: "~") }
                             ?? String(localized: "Not chosen"))
                            .lineLimit(1).truncationMode(.middle)
                            .foregroundStyle(destination == nil ? .secondary : .primary)
                    }
                    Button("Choose…") { chooseDestination(run: session.name) }
                }
                Section {
                    Button { if let destination { studio.export(to: destination, options: options) } } label: {
                        Label("Export Policy", systemImage: "square.and.arrow.up").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(!export.isEnabled || destination == nil)
                    .help(export.reason ?? (destination == nil ? String(localized: "Choose a destination first") : String(localized: "Write the policy bundle")))
                }
                ValidationSection(info: info, hasExport: session.snapshot.hasExport)
            }
            .formStyle(.grouped)
            .task(id: "\(session.url.path)-\(session.snapshot.hasExport)") {
                let run = session.url
                info = await Task.detached { ExportInfo.load(from: run) }.value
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
        panel.message = String(localized: "Choose the folder the policy bundle for \(run) is written into")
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
                LabeledContent("Result") { PassBadge(passed: validation.passed) }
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
