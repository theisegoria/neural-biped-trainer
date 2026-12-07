import SwiftUI

/// What the next run will do: task, rewards, curriculum, randomisation, optimiser and budget. Editable for a project
/// or a run that has not started; read-only, with the reason, for a run that has.
struct SetupTab: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        if let editable = studio.editable {
            SetupForm(editable: editable)
        } else {
            ProgressView().controlSize(.small).frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

private struct SetupForm: View {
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
            Section(SettingField.Section.task.title) {
                Picker("Command", selection: binding(\.task.command)) {
                    ForEach(StudioRunSettings.TaskSettings.Command.allCases) { Text($0.title).tag($0) }
                }
                Picker("Terrain", selection: binding(\.task.terrain)) {
                    ForEach(StudioRunSettings.TaskSettings.Terrain.allCases) { Text($0.title).tag($0) }
                }
                rows(.task, s, issues, canEdit, hide: hiddenTaskFields(s))
            }
            .disabled(!canEdit)
            Section {
                rows(.rewards, s, issues, canEdit)
            } header: {
                Text(SettingField.Section.rewards.title)
            } footer: {
                Text("Weights multiply each term's value before they are summed into the reward.")
            }
            Section(SettingField.Section.curriculum.title) {
                Toggle("Advance on competence", isOn: binding(\.curriculum.advanceOnCompetence))
                    .disabled(!canEdit)
                    .help(String(localized: "Withdraw the balance assist as evaluation shows the policy can do without it"))
                rows(.curriculum, s, issues, canEdit, hide: s.curriculum.advanceOnCompetence ? [] : ["curriculum.promotionScore"])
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
                Text("\(s.samplesPerUpdate.formatted()) samples per update · about \(Formatting.count(max(s.budget.totalSteps / max(s.samplesPerUpdate, 1), 0))) updates")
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
        if s.task.terrain == .flat { hidden.insert("task.terrainRoughness") }
        return hidden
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
