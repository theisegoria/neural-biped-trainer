import AppKit
import SwiftUI

/// Settings: General, Training, Viewport, Notifications and Sounds.
struct SettingsView: View {
    var body: some View {
        TabView {
            Tab("General", systemImage: "gearshape") { GeneralSettings() }
            Tab("Training", systemImage: "cpu") { TrainingSettings() }
            Tab("Viewport", systemImage: "cube") { ViewportSettings() }
            Tab("Notifications", systemImage: "bell.badge") { NotificationSettings() }
            Tab("Sounds", systemImage: "speaker.wave.2") { SoundSettings() }
        }
        .scenePadding()
        .frame(minWidth: 480, idealWidth: 520)
    }
}

private struct GeneralSettings: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var settings = studio.settings
        Form {
            Section {
                LabeledContent("Library") {
                    Text(verbatim: studio.library.root.path(percentEncoded: false).replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                        .lineLimit(1).truncationMode(.middle).textSelection(.enabled)
                }
                HStack {
                    Button("Choose…") { chooseLibrary() }
                    Button("Use Default") {
                        settings.libraryPath = nil
                        studio.library.setRoot(RunLibrary.defaultRoot)
                    }
                    .disabled(settings.libraryPath == nil)
                    Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([studio.library.root]) }
                }
            } header: {
                Text("Runs")
            } footer: {
                Text("Each project is a folder in the library, and each run a folder in its project, holding everything the run wrote.")
            }
            Section {
                Toggle("Show the pre-flight checks before training", isOn: $settings.preflightBeforeTraining)
                Toggle("Ask before moving a run to the Trash", isOn: $settings.confirmDelete)
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func chooseLibrary() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.message = String(localized: "Choose the folder that holds your projects and runs")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        studio.settings.libraryPath = url.path
        studio.library.setRoot(url)
    }
}

private struct TrainingSettings: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var settings = studio.settings
        let helper = HelperLocator.locate(override: settings.helperPath)
        Form {
            Section {
                LabeledContent("Chip", value: Hardware.chipName)
                LabeledContent("Memory", value: Hardware.memory)
                LabeledContent("Processor cores", value: Hardware.cores)
                LabeledContent("Hardware preset") {
                    if let preset = studio.hardwarePreset.preset {
                        Text("\(preset.threadCount) threads · \(preset.measuredAt)")
                    } else { Text("No benchmark yet") }
                    if studio.hardwarePreset.running { ProgressView().controlSize(.small) }
                    Button("Run Benchmark") {
                        Task {
                            do { try await studio.hardwarePreset.measure(helper: studio.helper, runs: studio.library.runs.map(\.url)) }
                            catch { studio.report(StudioAlert(message: String(localized: "Benchmark failed."), recovery: error.localizedDescription)) }
                        }
                    }
                    .disabled(studio.hardwarePreset.running || studio.library.runs.contains { $0.state.isLive })
                }
            } header: {
                Text("This Mac")
            } footer: {
                Text("Physics runs on the performance cores, updates on the GPU. Memory is shared by the CPU, the GPU and every app, so runs are sized to leave room.")
            }
            Section {
                LabeledContent("Training helper") {
                    Text(verbatim: helper?.path(percentEncoded: false) ?? String(localized: "Not found"))
                        .lineLimit(1).truncationMode(.middle)
                        .foregroundStyle(helper == nil ? AnyShapeStyle(Theme.bad) : AnyShapeStyle(.secondary))
                }
                HStack {
                    Button("Choose…") {
                        let panel = NSOpenPanel()
                        panel.canChooseFiles = true
                        panel.message = String(localized: "Choose a neural-biped executable")
                        if panel.runModal() == .OK, let url = panel.url { settings.helperPath = url.path }
                    }
                    Button("Use Bundled") { settings.helperPath = nil }.disabled(settings.helperPath == nil)
                }
            } footer: {
                Text("Training runs in a separate helper process, so a run carries on when the window closes. Changing the helper applies to runs started after relaunching.")
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}

/// Facts about this Mac, for the Training settings.
enum Hardware {
    static var chipName: String { sysctlString("machdep.cpu.brand_string") ?? String(localized: "Unknown") }
    static var memory: String {
        ByteCountFormatter.string(fromByteCount: Int64(ProcessInfo.processInfo.physicalMemory), countStyle: .memory)
    }
    static var cores: String {
        let performance = sysctlInt("hw.perflevel0.physicalcpu"), efficiency = sysctlInt("hw.perflevel1.physicalcpu")
        if let performance, let efficiency {
            return String(localized: "\(performance) performance, \(efficiency) efficiency")
        }
        return ProcessInfo.processInfo.processorCount.formatted()
    }

    private static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        return String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    private static func sysctlInt(_ name: String) -> Int? {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        return sysctlbyname(name, &value, &size, nil, 0) == 0 ? Int(value) : nil
    }
}

private struct ViewportSettings: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var settings = studio.settings
        Form {
            Picker("Camera for a newly opened run", selection: $settings.defaultCamera) {
                ForEach(StageOptions.Camera.allCases) { Label($0.title, systemImage: $0.symbol).tag($0) }
            }
            Toggle("Show contacts", isOn: $settings.showContactsByDefault)
            Section {
                Picker("Body", selection: $settings.bodyStyle) {
                    ForEach(StageBodyStyle.allCases) { Text($0.title).tag($0) }
                }
            } footer: {
                Text("How a human-shaped character is drawn. Male and female are modelled bodies fitted to the character's skeleton; characters of other shapes always get a body generated from their collision shapes.")
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}

private struct NotificationSettings: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var settings = studio.settings
        Form {
            Section {
                Toggle("When a run finishes", isOn: $settings.notifyOnFinish)
                Toggle("When a run fails", isOn: $settings.notifyOnFailure)
                Toggle("When the supervisor rolls a run back", isOn: $settings.notifyOnIntervention)
            } footer: {
                Text("Notifications appear while the app is open, including when its window is closed. macOS asks for permission the first time.")
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}

private struct SoundSettings: View {
    @Environment(AppSounds.self) private var sounds

    var body: some View {
        @Bindable var sounds = sounds
        Form {
            Section {
                Toggle("Play sound effects", isOn: $sounds.isEnabled)
                LabeledContent("Volume") {
                    HStack(spacing: Theme.Space.small) {
                        Image(systemName: "speaker.fill").foregroundStyle(.secondary).accessibilityHidden(true)
                        Slider(value: Binding(get: { Double(sounds.volume) }, set: { sounds.volume = Float($0) }), in: 0...1)
                            .accessibilityLabel(Text("Sound effects volume"))
                            .accessibilityValue(Text(verbatim: Formatting.percent(Double(sounds.volume))))
                        Image(systemName: "speaker.wave.3.fill").foregroundStyle(.secondary).accessibilityHidden(true)
                        Button { sounds.volume = AppSounds.defaultVolume } label: { Image(systemName: "arrow.uturn.backward") }
                            .buttonStyle(.borderless)
                            .help(String(localized: "Reset to the default volume"))
                            .accessibilityLabel(Text("Reset volume"))
                    }
                }
                .disabled(!sounds.isEnabled)
            } footer: {
                Text(sounds.explicitChoice == nil
                     ? "Follows \u{201C}Play user interface sound effects\u{201D} in System Settings until you choose here. Sounds mark started, finished and failed runs, evaluations, supervisor interventions and exports."
                     : "Sounds mark started, finished and failed runs, evaluations, supervisor interventions and exports.")
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}
