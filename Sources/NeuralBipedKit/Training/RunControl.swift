import Foundation
import Synchronization

/// The thread-safe handle a running run is controlled through, from the control socket, a signal handler or the
/// app. Requests take effect between updates (pause, stop, checkpoint, evaluate) or between steps (view, assist).
public final class RunControl: Sendable {
    /// Limit a manual perturbation to a recoverable range for the physics solver.
    static let maximumPushNewtons = 2_000.0
    struct Requests {
        var pendingPush: (environment: Int, force: SIMD3<Double>)?
        var paused = false
        var stop = false
        var checkpoint = false
        var evaluate = false
        var viewedEnvironment = 0
        var assistOverride: Double?
        var ended = false
        var faults: [InjectedFault] = []
    }

    /// What the run loop takes from the handle before each update.
    struct Pending {
        var stop: Bool
        var checkpoint: Bool
        var evaluate: Bool
    }

    public let environmentCount: Int
    public let evaluatorAvailable: Bool
    private let state = Mutex(Requests())

    init(environmentCount: Int, evaluatorAvailable: Bool) {
        self.environmentCount = environmentCount
        self.evaluatorAvailable = evaluatorAvailable
    }

    /// Applies a command from the control socket, with the reply to send back.
    public func handle(_ command: RunControlCommand) -> RunControlReply {
        state.withLock { s in
            guard !s.ended else { return RunControlReply(accepted: false, message: "The run has ended.") }
            switch command {
            case .pause:
                s.paused = true
            case .resume:
                s.paused = false
            case .stop:
                s.stop = true
            case .checkpoint:
                s.checkpoint = true
            case .evaluate:
                guard evaluatorAvailable else {
                    return RunControlReply(accepted: false, message: "This run has no evaluator.")
                }
                s.evaluate = true
            case let .view(environment):
                guard (0..<environmentCount).contains(environment) else {
                    return RunControlReply(accepted: false,
                                           message: "There is no environment \(environment); the run has \(environmentCount) (0...\(environmentCount - 1)).")
                }
                s.viewedEnvironment = environment
            case let .push(x, y, z):
                guard hypot(hypot(x, y), z) <= Self.maximumPushNewtons else {
                    return RunControlReply(accepted: false, message: "Use a finite force of at most 2,000 N.")
                }
                s.pendingPush = (s.viewedEnvironment, SIMD3(x, y, z))
            case let .assist(strength):
                if let strength {
                    guard strength.isFinite, (0...1).contains(strength) else {
                        return RunControlReply(accepted: false, message: "The assist strength must lie in 0...1.")
                    }
                }
                s.assistOverride = strength
            }
            return RunControlReply(accepted: true)
        }
    }

    public func pause() { _ = handle(.pause) }
    public func resume() { _ = handle(.resume) }
    /// Writes a checkpoint, then ends the run as stopped.
    public func stop() { _ = handle(.stop) }
    public func checkpoint() { _ = handle(.checkpoint) }
    public func evaluate() { _ = handle(.evaluate) }

    /// Whether the run is paused.
    public var isPaused: Bool { state.withLock { $0.paused } }
    /// Which environment the viewer shows.
    public var viewedEnvironment: Int { state.withLock { $0.viewedEnvironment } }
    /// The assist override, or nil when the curriculum sets it.
    public var assistOverride: Double? { state.withLock { $0.assistOverride } }
    /// Whether the run has ended; it then rejects every command.
    public var hasEnded: Bool { state.withLock { $0.ended } }

    func takePush() -> (environment: Int, force: SIMD3<Double>)? {
        state.withLock { s in
            defer { s.pendingPush = nil }
            return s.pendingPush
        }
    }

    func takePending() -> Pending {
        state.withLock { s in
            defer { s.checkpoint = false; s.evaluate = false }
            return Pending(stop: s.stop, checkpoint: s.checkpoint, evaluate: s.evaluate)
        }
    }

    var stopRequested: Bool { state.withLock { $0.stop } }

    func markEnded() { state.withLock { $0.ended = true } }

    // MARK: Fault injection (tests)

    /// Queues a fault for the run loop to apply.
    func inject(_ fault: InjectedFault) { state.withLock { $0.faults.append(fault) } }

    /// Removes and returns the faults due after the run's update `update`.
    func takeFaults(afterUpdate update: Int) -> [InjectedFault] {
        state.withLock { s in
            let due = s.faults.filter { $0.afterUpdate == update }
            s.faults.removeAll { $0.afterUpdate == update }
            return due
        }
    }
}

/// Faults the recovery tests force into a run, each applied once the run has performed a given number of updates.
enum InjectedFault: Sendable, Equatable {
    /// NaN in the actor's first weight.
    case nonFiniteParameters(afterUpdate: Int)
    /// The learning rate (and its ceiling) set to this value.
    case learningRate(Float, afterUpdate: Int)
    /// The learning-rate ceiling set to this value, as if the supervisor had lowered it; the rate is held under it.
    case learningRateCeiling(Float, afterUpdate: Int)
    /// The run thread returns at once, writing nothing more, as if the process were killed.
    case abandon(afterUpdate: Int)

    var afterUpdate: Int {
        switch self {
        case let .nonFiniteParameters(u), let .learningRate(_, u), let .learningRateCeiling(_, u), let .abandon(u): u
        }
    }
}
