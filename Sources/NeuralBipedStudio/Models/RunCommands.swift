import Foundation

/// The run commands of the toolbar and the Training menu.
enum RunCommand: String, CaseIterable, Sendable {
    case train, pause, resume, stop, evaluate, export, startOver
}

/// Whether a command can run now, and if not, why (shown as the control's help).
struct CommandAvailability: Equatable, Sendable {
    var isEnabled: Bool
    var reason: String?

    static let enabled = CommandAvailability(isEnabled: true, reason: nil)
    static func disabled(_ reason: String) -> CommandAvailability { CommandAvailability(isEnabled: false, reason: reason) }
}

/// What the commands depend on: what is selected and the selected run's state. A pure value, so every combination is
/// testable without a window.
struct RunCommandContext: Equatable, Sendable {
    enum Selection: Equatable, Sendable {
        case nothing
        /// A project with no run selected: Train starts a new run from the project's settings.
        case project
        case run(state: RunDisplayState, helperReachable: Bool, hasCheckpoint: Bool)
        /// Several runs (comparison): run commands act on one run, so they are off.
        case several
    }

    var selection: Selection
    /// A command for this run is already on its way.
    var isBusy = false
    /// The settings that would start a run have errors.
    var settingsHaveErrors = false

    func availability(_ command: RunCommand) -> CommandAvailability {
        if isBusy { return .disabled(String(localized: "Waiting for the training helper.")) }
        switch selection {
        case .nothing:
            return .disabled(String(localized: "Select a project or a run."))
        case .several:
            return .disabled(String(localized: "Select a single run."))
        case .project:
            guard command == .train else { return .disabled(String(localized: "Select a run.")) }
            return settingsHaveErrors ? .disabled(String(localized: "Fix the settings marked in Setup first.")) : .enabled
        case .run(let state, let reachable, let hasCheckpoint):
            return availability(command, state: state, reachable: reachable, hasCheckpoint: hasCheckpoint)
        }
    }

    private func availability(_ command: RunCommand, state: RunDisplayState, reachable: Bool, hasCheckpoint: Bool) -> CommandAvailability {
        if state == .reference {
            return .disabled(String(localized: "This motion reference is for replay only. Create a separate run for training."))
        }
        let notResponding = CommandAvailability.disabled(String(localized: "The training helper is not responding."))
        switch command {
        case .train:
            if reachable { return .disabled(String(localized: "A helper is already running for this run.")) }
            if state.isLive { return .disabled(state == .paused ? String(localized: "The run is paused; resume it instead.")
                                                                 : String(localized: "The run is already training.")) }
            if state == .finished { return .disabled(String(localized: "This run has finished. Create a new run to train again.")) }
            if state != .draft { return .disabled(hasCheckpoint ? String(localized: "Resume the saved checkpoint.") : String(localized: "Choose Start Over to recover this run.")) }
            if settingsHaveErrors { return .disabled(String(localized: "Fix the settings marked in Setup first.")) }
            return .enabled
        case .startOver:
            guard !reachable, !hasCheckpoint, [.failed, .interrupted, .stopped].contains(state) else {
                return .disabled(String(localized: "Start Over is available for an interrupted or stopped run without a checkpoint."))
            }
            return .enabled
        case .pause:
            guard state == .training || state == .evaluating || state == .preparing else {
                return .disabled(state == .paused ? String(localized: "The run is already paused.") : String(localized: "The run is not training."))
            }
            return reachable ? .enabled : notResponding
        case .resume:
            if state == .paused { return reachable ? .enabled : notResponding }
            if [.stopped, .interrupted, .failed].contains(state), hasCheckpoint {
                return reachable ? .disabled(String(localized: "A helper is already running for this run.")) : .enabled
            }
            return .disabled(String(localized: "The run has no checkpoint to resume."))
        case .stop:
            guard state.isLive else { return .disabled(String(localized: "The run is not training.")) }
            return reachable ? .enabled : notResponding
        case .evaluate:
            if state.isLive {
                guard state != .evaluating else { return .disabled(String(localized: "The run is evaluating now.")) }
                guard state != .preparing else { return .disabled(String(localized: "The run is still preparing.")) }
                return reachable ? .enabled : notResponding
            }
            return hasCheckpoint ? .enabled : .disabled(String(localized: "The run has no checkpoint to evaluate yet."))
        case .export:
            return hasCheckpoint ? .enabled : .disabled(String(localized: "The run has no checkpoint to export yet."))
        }
    }
}
