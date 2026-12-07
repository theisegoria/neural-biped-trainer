import Foundation

/// The run states the demo data covers: one per state the app must be able to show.
public enum DemoScenario: String, CaseIterable, Sendable, Codable {
    /// Finished the budget and passed the evaluation suite.
    case passed
    /// In progress, partway through, with a recent status.
    case training
    /// Paused by the user.
    case paused
    /// Failed: repeated non-finite losses after rollbacks, with the supervisor's diagnosis.
    case failed
    /// Stopped by the user before the end of the budget.
    case stopped
    /// Just created: configuration, status and a few log lines, nothing else.
    case preparing
    /// A rollback is in progress after a non-finite loss.
    case recovering
    /// A finished run with 100,000 metrics lines, for chart decimation.
    case long
    /// A run whose helper died mid-write: the last lines of its logs are torn.
    case torn

    /// One line for help text.
    public var summary: String {
        switch self {
        case .passed: "finished and passed the locomotion suite"
        case .training: "training, partway through, status recent"
        case .paused: "paused by the user"
        case .failed: "failed after repeated rollbacks, with a diagnosis"
        case .stopped: "stopped by the user"
        case .preparing: "preparing: configuration and status only"
        case .recovering: "rolling back after a non-finite loss"
        case .long: "finished, with 100,000 metrics lines"
        case .torn: "training, with torn last lines in its logs"
        }
    }
}

/// One demo run to write: its name, the project it is grouped under, its scenario and its seed.
public struct DemoRunSpec: Sendable, Equatable {
    public var name: String
    public var project: String
    public var scenario: DemoScenario
    public var seed: UInt64

    public init(name: String, project: String, scenario: DemoScenario, seed: UInt64) {
        self.name = name
        self.project = project
        self.scenario = scenario
        self.seed = seed
    }
}

/// What happens during a demo run, update by update.
struct DemoTimeline: Sendable {
    enum Event: Sendable, Equatable {
        /// Approximate KL far above target; the supervisor halves the learning rate.
        case klSpike
        /// Non-finite losses; the supervisor rolls back this many updates and halves the learning rate.
        case nonFiniteLoss(rollback: Int)
        /// Return has stopped improving; the supervisor lowers the learning rate.
        case plateau
        /// Non-finite losses again after earlier rollbacks; the supervisor stops the run.
        case failure
    }

    var plannedUpdates: Int
    var writtenUpdates: Int
    var stepsPerUpdate: Int
    var environments: Int
    var evaluationInterval: Int
    var logInterval: Int
    /// Effective learning per update; below 1 learns more slowly.
    var pace = 1.0
    var events: [Int: Event] = [:]
    var state: RunStatus.State
    /// Updates at the end with an elevated KL, so the supervisor is watching.
    var watchingTail = 0
    /// How long ago the run last wrote, for file modification dates.
    var ageSeconds: Double
    var hasRecording = true
    var tornTail = false

    init(_ scenario: DemoScenario, seed: UInt64) {
        var generator = SeededGenerator(seed: seed ^ 0x7E57)
        func jitter(_ value: Int, _ spread: Int) -> Int { value + Int.random(in: -spread...spread, using: &generator) }
        stepsPerUpdate = 16_384
        environments = 64
        evaluationInterval = 50
        logInterval = 10
        switch scenario {
        case .passed:
            plannedUpdates = 600; writtenUpdates = 600; state = .finished; ageSeconds = 2 * 86_400
            events = [jitter(140, 10): .klSpike, jitter(260, 10): .nonFiniteLoss(rollback: 40), jitter(470, 10): .plateau]
        case .training:
            plannedUpdates = 800; writtenUpdates = jitter(340, 8); state = .training; ageSeconds = 1
            events = [jitter(210, 10): .klSpike]
            watchingTail = 3
        case .paused:
            plannedUpdates = 600; writtenUpdates = jitter(380, 8); state = .paused; ageSeconds = 1_800
            events = [jitter(120, 10): .klSpike]
        case .failed:
            plannedUpdates = 800; writtenUpdates = 406; state = .failed; ageSeconds = 5 * 3_600; pace = 0.8
            events = [jitter(180, 8): .klSpike, 300: .nonFiniteLoss(rollback: 30), 340: .nonFiniteLoss(rollback: 40),
                      372: .nonFiniteLoss(rollback: 40), 405: .failure]
        case .stopped:
            plannedUpdates = 600; writtenUpdates = jitter(190, 8); state = .stopped; ageSeconds = 26 * 3_600
            events = [jitter(90, 8): .klSpike]
        case .preparing:
            plannedUpdates = 600; writtenUpdates = 0; state = .preparing; ageSeconds = 2; hasRecording = false
        case .recovering:
            plannedUpdates = 600; writtenUpdates = 287; state = .training; ageSeconds = 1
            events = [jitter(150, 10): .klSpike, 286: .nonFiniteLoss(rollback: 20)]
        case .long:
            plannedUpdates = 100_000; writtenUpdates = 100_000; state = .finished; ageSeconds = 9 * 86_400
            stepsPerUpdate = 2_048; environments = 16; evaluationInterval = 5_000; logInterval = 1_000
            for k in stride(from: 6_000, to: 96_000, by: 9_000) { events[jitter(k, 400)] = .klSpike }
            events[31_000] = .nonFiniteLoss(rollback: 1_500)
            events[64_000] = .nonFiniteLoss(rollback: 1_000)
            events[82_000] = .plateau
        case .torn:
            plannedUpdates = 600; writtenUpdates = jitter(233, 6); state = .training; ageSeconds = 3_600; tornTail = true
            events = [jitter(150, 10): .klSpike]
        }
    }
}
