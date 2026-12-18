import Foundation
import Observation

/// The app's preferences, backed by UserDefaults. Each property reads and writes its key, so a change made in
/// Settings is seen everywhere at once. Tests pass their own `UserDefaults` suite.
@MainActor @Observable final class AppSettings {
    enum Key {
        static let libraryPath = "NBSLibraryPath"
        static let preflightBeforeTraining = "NBSPreflightBeforeTraining"
        static let confirmDelete = "NBSConfirmDelete"
        static let notifyOnFinish = "NBSNotifyOnFinish"
        static let notifyOnFailure = "NBSNotifyOnFailure"
        static let notifyOnIntervention = "NBSNotifyOnIntervention"
        static let defaultCamera = "NBSDefaultCamera"
        static let showContactsByDefault = "NBSShowContacts"
        static let sortOrder = "NBSSortOrder"
        static let helperPath = "NBSHelperPath"
        static let bodyStyle = "NBSBodyStyle"
    }

    @ObservationIgnored let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) { self.defaults = defaults }

    private func bool(_ key: String, default value: Bool) -> Bool { defaults.object(forKey: key) as? Bool ?? value }

    /// A library folder chosen by the user, or nil for the default.
    var libraryPath: String? {
        get { access(keyPath: \.libraryPath); return defaults.string(forKey: Key.libraryPath) }
        set { withMutation(keyPath: \.libraryPath) { defaults.set(newValue, forKey: Key.libraryPath) } }
    }

    /// The library folder: `NBS_LIBRARY_PATH` when set (UI tests), else the chosen folder, else the default.
    var libraryURL: URL {
        if let override = ProcessInfo.processInfo.environment["NBS_LIBRARY_PATH"], !override.isEmpty {
            return URL(fileURLWithPath: override, isDirectory: true)
        }
        return libraryPath.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? RunLibrary.defaultRoot
    }

    /// Show the pre-flight checks before a run starts.
    var preflightBeforeTraining: Bool {
        get { access(keyPath: \.preflightBeforeTraining); return bool(Key.preflightBeforeTraining, default: true) }
        set { withMutation(keyPath: \.preflightBeforeTraining) { defaults.set(newValue, forKey: Key.preflightBeforeTraining) } }
    }

    /// Ask before moving a run to the Trash.
    var confirmDelete: Bool {
        get { access(keyPath: \.confirmDelete); return bool(Key.confirmDelete, default: true) }
        set { withMutation(keyPath: \.confirmDelete) { defaults.set(newValue, forKey: Key.confirmDelete) } }
    }

    var notifyOnFinish: Bool {
        get { access(keyPath: \.notifyOnFinish); return bool(Key.notifyOnFinish, default: true) }
        set { withMutation(keyPath: \.notifyOnFinish) { defaults.set(newValue, forKey: Key.notifyOnFinish) } }
    }

    var notifyOnFailure: Bool {
        get { access(keyPath: \.notifyOnFailure); return bool(Key.notifyOnFailure, default: true) }
        set { withMutation(keyPath: \.notifyOnFailure) { defaults.set(newValue, forKey: Key.notifyOnFailure) } }
    }

    /// Notify when the supervisor rolls a run back.
    var notifyOnIntervention: Bool {
        get { access(keyPath: \.notifyOnIntervention); return bool(Key.notifyOnIntervention, default: false) }
        set { withMutation(keyPath: \.notifyOnIntervention) { defaults.set(newValue, forKey: Key.notifyOnIntervention) } }
    }

    /// The camera a newly opened run starts with.
    var defaultCamera: StageOptions.Camera {
        get { access(keyPath: \.defaultCamera); return defaults.string(forKey: Key.defaultCamera).flatMap(StageOptions.Camera.init(rawValue:)) ?? .follow }
        set { withMutation(keyPath: \.defaultCamera) { defaults.set(newValue.rawValue, forKey: Key.defaultCamera) } }
    }

    var showContactsByDefault: Bool {
        get { access(keyPath: \.showContactsByDefault); return bool(Key.showContactsByDefault, default: true) }
        set { withMutation(keyPath: \.showContactsByDefault) { defaults.set(newValue, forKey: Key.showContactsByDefault) } }
    }

    var sortOrder: RunSortOrder {
        get { access(keyPath: \.sortOrder); return defaults.string(forKey: Key.sortOrder).flatMap(RunSortOrder.init(rawValue:)) ?? .newest }
        set { withMutation(keyPath: \.sortOrder) { defaults.set(newValue.rawValue, forKey: Key.sortOrder) } }
    }

    /// The body a human-shaped character is drawn with on the stage.
    var bodyStyle: StageBodyStyle {
        get { access(keyPath: \.bodyStyle); return defaults.string(forKey: Key.bodyStyle).flatMap(StageBodyStyle.init(rawValue:)) ?? .mannequin }
        set { withMutation(keyPath: \.bodyStyle) { defaults.set(newValue.rawValue, forKey: Key.bodyStyle) } }
    }

    /// A training helper chosen by hand (development), or nil to use the bundled one.
    var helperPath: String? {
        get { access(keyPath: \.helperPath); return defaults.string(forKey: Key.helperPath) }
        set { withMutation(keyPath: \.helperPath) { defaults.set(newValue, forKey: Key.helperPath) } }
    }
}
