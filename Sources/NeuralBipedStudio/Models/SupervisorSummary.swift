import Foundation
import NeuralBipedKit

/// The training supervisor's state in plain words, from the run's status and its interventions.
struct SupervisorSummary: Equatable, Sendable {
    enum Condition: Equatable, Sendable {
        /// Nothing unusual.
        case healthy
        /// A signal is outside its band and is being watched.
        case watching
        /// The supervisor made a small adjustment (learning rate, an early stop) and training goes on.
        case adjusted
        /// The supervisor rolled back to a healthy checkpoint and training goes on.
        case rolledBack
        /// The run could not be recovered and is stopping, or has stopped.
        case stopped
        /// No status yet.
        case unknown
    }

    var condition: Condition
    /// The latest intervention, if any.
    var latest: InterventionRecord?
    var interventionCount: Int

    init(status: RunStatus?, interventions: [InterventionRecord]) {
        latest = interventions.last
        interventionCount = interventions.count
        switch status?.health {
        case nil: condition = .unknown
        case .healthy?: condition = .healthy
        case .watching?: condition = interventions.last.map { $0.action == "rollback" ? .rolledBack : .adjusted } ?? .watching
        case .recovering?: condition = interventions.last?.action == "rollback" ? .rolledBack : .adjusted
        case .failing?: condition = .stopped
        }
        if status?.state == .failed { condition = .stopped }
    }

    var title: String {
        switch condition {
        case .healthy: String(localized: "Healthy")
        case .watching: String(localized: "Watching")
        case .adjusted: String(localized: "Adjusted")
        case .rolledBack: String(localized: "Rolled back")
        case .stopped: String(localized: "Stopped")
        case .unknown: String(localized: "Waiting")
        }
    }

    /// One sentence on what happened, for the pill's detail and the health section.
    var detail: String {
        switch condition {
        case .healthy:
            interventionCount == 0 ? String(localized: "No interventions so far.")
                : String(localized: "Recovered from \(interventionCount) interventions.")
        case .watching:
            String(localized: "A training signal is outside its usual range; the supervisor is watching it.")
        case .adjusted, .rolledBack, .stopped:
            latest.map { "\(Formatting.plainWords($0.signal)) — \(Formatting.plainWords($0.action).lowercasedFirst)" }
                ?? String(localized: "The supervisor intervened.")
        case .unknown:
            String(localized: "Health appears once training starts.")
        }
    }

    var symbol: String {
        switch condition {
        case .healthy: "heart.fill"
        case .watching: "eye"
        case .adjusted: "dial.medium"
        case .rolledBack: "arrow.uturn.backward.circle"
        case .stopped: "exclamationmark.octagon"
        case .unknown: "ellipsis.circle"
        }
    }
}

extension String {
    /// The string with its first letter lowercased ("Lowered the rate" → "lowered the rate").
    var lowercasedFirst: String {
        guard let first else { return self }
        return first.lowercased() + dropFirst()
    }
}
