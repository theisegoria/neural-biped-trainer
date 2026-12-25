import NeuralBipedKit
import SwiftUI

/// What the next run will do: task, rewards, curriculum, randomisation, optimiser and budget. Editable for a project
/// or a run that has not started; read-only, with the reason, for a run that has.
struct SetupTab: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        if let run = studio.currentRun, run.state == .reference {
            MotionReferencePane(replay: run.url).id(run.id)
        } else if let issue = studio.projectIssue {
            ContentUnavailableView {
                Label("Setup", systemImage: "lock.fill")
            } description: {
                Text(verbatim: issue)
            }
        } else if let editable = studio.editable {
            SetupForm(editable: editable)
        } else {
            ProgressView().controlSize(.small).frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

struct SetupForm: View {
    @Environment(StudioModel.self) private var studio
    let editable: EditableSettings

    var body: some View {
        let s = editable.settings
        let issues = s.validate()
        let canEdit = editable.target.isEditable
        Form {
            if let reason = editable.target.lockedReason {
                Section {
                    Label { Text(verbatim: reason).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "lock.fill") }
                        .foregroundStyle(.secondary)
                    if let run = studio.currentRun {
                        Button("Duplicate Settings") { studio.duplicateSettings(of: run) }
                            .help(String(localized: "Start a new run in this project with these settings, ready to edit"))
                    }
                }
            }
            if let character = editable.shownCharacter {
                characterSection(character, s, canEdit)
            }
            Section(SettingField.Section.task.title) {
                Picker("Command", selection: binding(\.task.command)) {
                    ForEach(StudioRunSettings.TaskSettings.Command.allCases) { Text($0.title).tag($0) }
                }
                Picker("Terrain", selection: binding(\.task.terrain)) {
                    ForEach(StudioRunSettings.TaskSettings.Terrain.allCases) { Text($0.title).tag($0) }
                }
                Toggle("Sense ground heights", isOn: Binding(
                    get: { s.task.usesSensor },
                    set: { enabled in studio.updateSettings { $0.task.senseTerrain = enabled ? true : nil } }
                ))
                .disabled(!canEdit || s.task.terrain.requiresSensor)
                if s.task.usesSensor {
                    Text("The controller samples 35 ground heights around and ahead of the feet. Changing the sensor layout requires a new policy.")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    if s.task.terrain != .flat {
                        TextField("Layout seed", value: Binding(
                            get: { s.task.layoutSeed ?? (s.task.terrain == .rough ? s.seed : 0) },
                            set: { value in studio.updateSettings { $0.task.layoutSeed = value } }
                        ), format: .number.grouping(.never))
                        .disabled(!canEdit)
                    }
                }
                rows(.task, s, issues, canEdit, hide: hiddenTaskFields(s))
                Toggle("Gait clock", isOn: Binding(
                    get: { s.gaitClock != nil },
                    set: { enabled in studio.updateSettings { $0.gaitClock = enabled ? .init() : nil } }
                ))
                .help("Give the policy two phase inputs per foot. The clock follows the commanded speed.")
            }
            .disabled(!canEdit)
            if s.referenceStride != nil {
                Section("Reference stride") {
                    Label("Hip and knee matching active", systemImage: "figure.walk.motion")
                    Text("The training reward uses 16 poses from one stride. Evaluation always runs without this guide.")
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if canEdit {
                        Button("Remove stride matching") { studio.updateSettings { $0.referenceStride = nil } }
                    }
                }
            }
            Section {
                rows(.rewards, s, issues, canEdit)
            } header: {
                Text(SettingField.Section.rewards.title)
            } footer: {
                Text("Weights multiply each term's value before they are summed into the reward.")
            }
            Section(SettingField.Section.curriculum.title) {
                if !s.curriculum.advanceOnCompetence {
                    Button("Enable required competence checks") {
                        studio.updateSettings { $0.curriculum.advanceOnCompetence = true }
                    }.disabled(!canEdit)
                }
                Toggle("Recover previous stage", isOn: Binding(
                    get: { s.curriculum.restoreStageBest == true },
                    set: { enabled in studio.updateSettings { $0.curriculum.restoreStageBest = enabled ? true : nil } }
                ))
                .disabled(!canEdit)
                Text("After a setback, restore the earlier stage’s best evaluated policy if available. Time and samples already spent still count.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                rows(.curriculum, s, issues, canEdit)
            }
            Section(SettingField.Section.randomization.title) { rows(.randomization, s, issues, canEdit) }
            Section(SettingField.Section.optimizer.title) {
                Toggle("Adaptive learning rate", isOn: binding(\.optimizer.adaptiveLearningRate))
                    .disabled(!canEdit)
                    .help(String(localized: "Raise or lower the learning rate to keep KL near its target"))
                rows(.optimizer, s, issues, canEdit, hide: s.optimizer.adaptiveLearningRate ? [] : ["optimizer.targetKL"])
            }
            Section {
                rows(.budget, s, issues, canEdit)
                Toggle("Stop when the policy passes evaluation", isOn: binding(\.budget.stopOnPass)).disabled(!canEdit)
                LabeledContent("Seed") {
                    TextField("Seed", value: binding(\.seed), format: .number.grouping(.never))
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                        .multilineTextAlignment(.trailing)
                        .frame(minWidth: 64, idealWidth: 110, maxWidth: 160)
                }
                .disabled(!canEdit)
                .help(String(localized: "The same seed and settings train the same policy"))
            } header: {
                Text(SettingField.Section.budget.title)
            } footer: {
                if let samples = s.samplesPerUpdate {
                    Text("\(samples.formatted()) samples per update · about \(Formatting.count(max(s.budget.totalSteps / samples, 0))) updates")
                }
            }
            if canEdit {
                Section {
                    Button("Reset All Settings to Defaults", role: .destructive) { studio.resetAllSettings() }
                        .disabled(s == StudioRunSettings())
                }
            }
        }
        .formStyle(.grouped)
    }

    private func hiddenTaskFields(_ s: StudioRunSettings) -> Set<String> {
        var hidden: Set<String> = []
        if s.task.command == .forward { hidden.insert("task.maxTurnRate") }
        if s.task.terrain != .rough { hidden.insert("task.terrainRoughness") }
        return hidden
    }

    @ViewBuilder
    private func characterSection(_ character: String, _ s: StudioRunSettings, _ canEdit: Bool) -> some View {
        let known = CharacterRegistry.named(character)
        Section {
            Picker("Character", selection: Binding(get: { character }, set: { studio.setCharacter($0) })) {
                ForEach(CharacterRegistry.names, id: \.self) { name in
                    Text(Self.characterTitle(name))
                        .tag(name)
                        .selectionDisabled(s.referenceStride != nil && !ReferencePlayback.supports(name))
                }
                if known == nil { Text(verbatim: character).tag(character) }
            }
            .disabled(!canEdit)
            .help(String(localized: "The body the policy learns to control"))
            if let known {
                Text(verbatim: known.summary)
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        } footer: {
            if case .project = editable.target {
                Text("New runs in this project start with this character.")
            } else if s.referenceStride != nil, canEdit {
                Text("The draft uses the selected body’s joint limits. The source replay stays unchanged.")
            }
        }
    }

    /// The Setup tab's name for a built-in character; the registry name for any other.
    static func characterTitle(_ name: String) -> String {
        switch name {
        case "humanoid": String(localized: "Humanoid")
        case "humanoid-realistic": String(localized: "Realistic humanoid")
        case "humanoid-minimal": String(localized: "Minimal humanoid")
        case "humanoid-fingered": String(localized: "Humanoid with fingers")
        case "humanoid-heavy": String(localized: "Heavy humanoid")
        case "reference-humanoid": String(localized: "Reference humanoid (Python model)")
        default: name
        }
    }

    @ViewBuilder
    private func rows(_ section: SettingField.Section, _ s: StudioRunSettings, _ issues: [SettingsIssue], _ canEdit: Bool,
                      hide: Set<String> = []) -> some View {
        ForEach(SettingField.fields(in: section).filter { !hide.contains($0.id) }) { field in
            NumericSettingRow(field: field, value: field.get(s), issue: issues.first { $0.field == field.id },
                              isEditable: canEdit) { value in
                studio.updateSettings { field.apply(value, to: &$0) }
            }
        }
    }

    private func binding<V>(_ keyPath: WritableKeyPath<StudioRunSettings, V>) -> Binding<V> {
        Binding(get: { editable.settings[keyPath: keyPath] }, set: { value in studio.updateSettings { $0[keyPath: keyPath] = value } })
    }
}
