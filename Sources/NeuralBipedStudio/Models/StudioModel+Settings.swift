import Foundation
import NeuralBipedKit

/// The settings shown in the Setup tab, where they came from, and whether they can be changed.
struct EditableSettings: Equatable, Sendable {
    enum Target: Equatable, Sendable {
        /// A run that has not started: edits rewrite its `run.json`.
        case draftRun(URL)
        /// A native configuration with settings beyond this editor; Train uses it unchanged.
        case nativeDraft(URL)
        /// A project with no run selected: edits rewrite its `project.json`, the next run's starting point.
        case project(URL)
        /// A run that has started: its settings are a record, shown read-only.
        case startedRun(URL, live: Bool)
        /// A run whose `run.json` this build cannot read.
        case unreadable(URL)

        var isEditable: Bool {
            switch self {
            case .draftRun, .project: true
            case .nativeDraft, .startedRun, .unreadable: false
            }
        }

        /// Why the controls are disabled, in plain words.
        var lockedReason: String? {
            switch self {
            case .draftRun, .project: nil
            case .nativeDraft:
                String(localized: "This native draft includes advanced settings. Train uses run.json unchanged; edit that file to adjust them.")
            case .startedRun(_, let live):
                live ? String(localized: "Settings can't change while the run is training. Duplicate them to start a variant.")
                     : String(localized: "This run has started, so its settings are a record. Duplicate them to start a variant.")
            case .unreadable:
                String(localized: "This run's configuration was written by another version of the helper and can't be shown.")
            }
        }
    }

    var target: Target
    var settings: StudioRunSettings
    /// The built-in character: the run's, or the project's choice for its next runs. Nil for a project means the
    /// default character, and for a run that its `run.json` names no built-in character.
    var character: String? = nil
    /// An originally loose folder also needs its file once the user has edited it.
    var requiresProjectFile = false

    /// The character Setup shows, if there is one to show.
    var shownCharacter: String? {
        if let character { return character }
        if case .project = target { return RunConfigurationMapping.defaultCharacter }
        return nil
    }
}

/// Settings checked before a run, and what to do once confirmed.
struct PreflightRequest: Identifiable, Sendable {
    enum Plan: Sendable, Equatable {
        /// Start (or resume) this existing run folder.
        case draft(URL, revision: UUID), resume(URL)
        /// Create a run in this project with these settings, then start it.
        case newRun(project: URL, settings: StudioRunSettings, expected: ProjectDocument? = nil, requireFile: Bool = true)
    }

    let id = UUID()
    var plan: Plan
    var report: PreflightReport?
}

extension StudioModel {
    /// Re-reads what the Setup tab should show for the selection.
    func loadEditableSettings() {
        projectIssue = nil
        projectEditor = nil
        if let run = currentRun {
            let state = session?.displayState ?? run.state
            let settings = session?.settings
            if let settings, let data = session?.configurationData {
                let target: EditableSettings.Target = state == .draft
                    ? (RunConfigurationMapping.isEditableDraft(data) ? .draftRun(run.url) : .nativeDraft(run.url))
                    : .startedRun(run.url, live: state.isLive)
                editable = EditableSettings(target: target,
                                            settings: settings,
                                            character: RunConfigurationMapping.character(in: data))
            } else if session?.isLoaded == true {
                editable = EditableSettings(target: .unreadable(run.url), settings: StudioRunSettings())
            } else {
                editable = nil
            }
        } else if let project = currentProject, selection.count == 1 {
            let url = project.url
            editable = nil
            Task {
                await settingsSave?.value
                let result = await Task.detached { Result { try ProjectEditor(project: url) } }.value
                guard currentProject?.url == url, currentRun == nil, editable == nil else { return }
                switch result {
                case .success(let editor):
                    projectIssue = nil
                    projectEditor = editor
                    editable = EditableSettings(target: .project(url), settings: editor.initial.settings,
                                                character: editor.initial.character, requiresProjectFile: editor.hadFile)
                case .failure(let error):
                    projectIssue = error.localizedDescription
                }
            }
        } else {
            editable = nil
        }
    }

    /// Changes the editable settings and saves them shortly after (edits that arrive together save once).
    func updateSettings(_ change: (inout StudioRunSettings) -> Void) {
        updateEditable { change(&$0.settings) }
    }

    /// Chooses the built-in character for the selected draft run, or for the selected project's next runs, and saves
    /// it with the settings. Refused, with the reason, for a name the registry doesn't know or a combination training
    /// would refuse.
    func setCharacter(_ name: String) {
        guard let current = editable, current.target.isEditable, current.character != name else { return }
        guard CharacterRegistry.named(name) != nil else {
            report(StudioAlert(message: String(localized: "Unknown built-in character."),
                               recovery: CharacterRegistry.names.joined(separator: ", ")))
            return
        }
        if current.settings.referenceStride != nil, !ReferencePlayback.supports(name) {
            report(StudioAlert(message: String(localized: "Choose a native humanoid to match the stride."),
                               recovery: String(localized: "Remove stride matching to use the legacy comparison model.")))
            return
        }
        updateEditable { $0.character = name }
    }

    /// Changes what Setup shows and saves it shortly after (edits that arrive together save once).
    private func updateEditable(_ change: (inout EditableSettings) -> Void) {
        guard var current = editable, current.target.isEditable else { return }
        change(&current)
        guard current != editable else { return }
        if case .project = current.target { current.requiresProjectFile = true }
        editable = current
        let target = current.target, settings = current.settings, character = current.character
        let editor = projectEditor, previous = settingsSave, draft = session
        if case .draftRun = target { draft?.draftRevision = UUID() }
        // A quick edit in a different project must not cancel the first project's save.
        if settingsSaveTarget == target { previous?.cancel() }
        settingsSaveTarget = target
        settingsSave = Task {
            try? await Task.sleep(for: .milliseconds(300))
            await previous?.value
            guard !Task.isCancelled else { return }
            do {
                switch target {
                case .draftRun(let run):
                    guard let draft, draft.url == run, !(await helper.isRunning(run)) else {
                        throw RunConfigurationMapping.draftChanged
                    }
                    try await draft.saveDraft(settings, character: character)
                case .project(let project):
                    guard let editor, editor.project == project else { throw ProjectDocument.changed }
                    try await editor.save(settings, character: character)
                case .nativeDraft, .startedRun, .unreadable: break
                }
            } catch {
                if case .draftRun = target { draft?.draftSaveIssue = error.localizedDescription }
                if let editor, projectEditor === editor {
                    editable = nil
                    projectEditor = nil
                    projectIssue = error.localizedDescription
                }
                report(StudioAlert(message: String(localized: "The settings could not be saved."), recovery: error.localizedDescription))
            }
        }
    }

    /// Puts every setting back to its default.
    func resetAllSettings() { updateSettings { $0 = StudioRunSettings() } }
}
