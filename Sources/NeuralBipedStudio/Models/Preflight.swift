import Foundation

/// One check before a long run starts.
struct PreflightCheck: Identifiable, Sendable, Equatable {
    enum Outcome: String, Sendable, Equatable, CaseIterable {
        case pass, warn, fail
        var title: String {
            switch self {
            case .pass: String(localized: "Passed")
            case .warn: String(localized: "Warning")
            case .fail: String(localized: "Failed")
            }
        }
        var symbol: String {
            switch self {
            case .pass: "checkmark.circle.fill"
            case .warn: "exclamationmark.triangle.fill"
            case .fail: "xmark.octagon.fill"
            }
        }
    }

    var id: String
    var title: String
    var outcome: Outcome
    var message: String
}

/// Every check, and whether the run may start (nothing failed).
struct PreflightReport: Sendable, Equatable {
    var checks: [PreflightCheck]
    var canStart: Bool { !checks.contains { $0.outcome == .fail } }
    var warnings: Int { checks.filter { $0.outcome == .warn }.count }
    var failures: Int { checks.filter { $0.outcome == .fail }.count }
}

/// Produces the checks shown before a run. The helper's dry run (build the model, step every environment, one tiny
/// update, export round trip) will be another source; the app's own checks run first and need nothing but the Mac.
protocol PreflightChecking: Sendable {
    func check(_ settings: StudioRunSettings, library: URL) async -> [PreflightCheck]
}

/// What the app can check by itself: the settings, the helper, disk space and memory.
struct LocalPreflight: PreflightChecking {
    var helper: @Sendable () -> URL?
    var physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory

    /// Bytes of rollout storage per sample, roughly: observation, action, reward, value and log-probability floats
    /// for a humanoid-sized character, doubled for the update's working copies.
    static let bytesPerSample: Double = 2 * 4 * (450 + 100 + 8)

    func check(_ settings: StudioRunSettings, library: URL) async -> [PreflightCheck] {
        var checks: [PreflightCheck] = []
        let issues = settings.validate()
        let errors = issues.filter { $0.severity == .error }
        let warnings = issues.filter { $0.severity == .warning }
        checks.append(PreflightCheck(
            id: "settings", title: String(localized: "Settings"),
            outcome: errors.isEmpty ? (warnings.isEmpty ? .pass : .warn) : .fail,
            message: (errors + warnings).first?.message ?? String(localized: "Every setting is in range.")))

        if let helper = helper() {
            checks.append(PreflightCheck(id: "helper", title: String(localized: "Training helper"), outcome: .pass,
                                         message: String(localized: "Found at \(helper.path).")))
        } else {
            checks.append(PreflightCheck(id: "helper", title: String(localized: "Training helper"), outcome: .fail,
                                         message: String(localized: "The neural-biped helper is missing from the app.")))
        }

        let free = (try? library.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? 0
        let freeGB = Double(free) / 1e9
        let freeText = freeGB.formatted(.number.precision(.fractionLength(1)))
        checks.append(PreflightCheck(
            id: "disk", title: String(localized: "Disk space"),
            outcome: free == 0 ? .warn : (freeGB < 1 ? .fail : (freeGB < 5 ? .warn : .pass)),
            message: free == 0 ? String(localized: "Free space could not be measured.")
                : String(localized: "\(freeText) GB free for checkpoints and recordings.")))

        guard let samples = settings.samplesPerUpdate else { return checks }
        let rolloutBytes = Double(samples) * Self.bytesPerSample
        let fraction = rolloutBytes / Double(max(physicalMemory, 1))
        let rolloutText = (rolloutBytes / 1e6).formatted(.number.precision(.fractionLength(0)))
        checks.append(PreflightCheck(
            id: "memory", title: String(localized: "Memory"),
            outcome: fraction > 0.5 ? .fail : (fraction > 0.2 ? .warn : .pass),
            message: String(localized: "Rollouts need about \(rolloutText) MB of the Mac's shared memory.")))
        return checks
    }
}
