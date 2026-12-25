import Darwin
import Foundation
import Synchronization

/// How a run ended.
public enum RunOutcome: Sendable, Equatable {
    /// An evaluation of the whole suite passed in the final curriculum stage.
    case passed
    /// A budget ran out.
    case finished(reason: String)
    /// Stopped on request (control socket, signal); a checkpoint was written first.
    case stopped
    /// The supervisor could not recover the run.
    case stoppedBySupervisor(diagnosis: String)
    /// An error ended the run.
    case failed(message: String)
}

/// Appends lines to a run's `log.txt` (one `write` per line, so concurrent writers never interleave within a line)
/// and optionally echoes them.
public final class RunLog: Sendable {
    private let descriptor: Int32
    private let echo: (@Sendable (String) -> Void)?

    public init(run: URL, echo: (@Sendable (String) -> Void)? = nil) throws {
        try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
        let path = RunLayout.url(RunLayout.log, in: run).path
        let fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0o644)
        guard fd >= 0 else { throw BipedError("Could not open \(path): \(String(cString: strerror(errno))).") }
        descriptor = fd
        self.echo = echo
    }

    deinit { close(descriptor) }

    /// Writes a timestamped line to the log and passes the bare message to the echo.
    public func write(_ message: String) {
        let stamp = Date().formatted(.iso8601.year().month().day().time(includingFractionalSeconds: false))
        let line = Array("\(stamp) \(message)\n".utf8)
        _ = line.withUnsafeBytes { Darwin.write(descriptor, $0.baseAddress, $0.count) }
        echo?(message)
    }
}

/// A training run in a run folder: the loop that collects and updates, writes metrics and status, supervises itself,
/// follows the curriculum, checkpoints, evaluates, and stops when an evaluation passes or a budget ends. The loop
/// runs on its own thread; this object is the thread-safe handle to it.
public final class TrainingRun: Sendable {
    public let folder: URL
    public let configuration: RunConfiguration
    /// Pause, resume, stop, checkpoint, evaluate, view, assist.
    public let control: RunControl
    let task: any TrainingTask
    let evaluator: (any PolicyEvaluating)?
    let resuming: Bool
    private let result = Mutex<RunOutcome?>(nil)
    private let done = DispatchSemaphore(value: 0)
    private let started = Atomic<Bool>(false)

    private init(folder: URL, configuration: RunConfiguration, task: (any TrainingTask)?,
                 evaluator: (any PolicyEvaluating)?, resuming: Bool) throws {
        self.folder = folder.standardizedFileURL
        self.configuration = configuration
        self.task = try task ?? BipedTrainingTask(configuration: configuration, relativeTo: folder)
        self.evaluator = evaluator
        self.resuming = resuming
        control = RunControl(environmentCount: configuration.environmentCount, evaluatorAvailable: evaluator != nil)
    }

    /// A new run in `folder` (created if needed; it must not already hold a run). Validates the configuration and
    /// writes `run.json`. With no `task`, the character in the configuration is trained on biped locomotion.
    public convenience init(creating folder: URL, configuration: RunConfiguration, task: (any TrainingTask)? = nil,
                            evaluator: (any PolicyEvaluating)? = nil) throws {
        try Self.requireTrainingFolder(folder)
        try configuration.validate(evaluatorAvailable: evaluator != nil)
        let file = RunLayout.url(RunLayout.configuration, in: folder)
        guard !FileManager.default.fileExists(atPath: file.path) else {
            throw BipedError("\(folder.path) already holds a run.", recovery: "Resume it, or choose another folder.")
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try self.init(folder: folder, configuration: configuration, task: task, evaluator: evaluator, resuming: false)
        try configuration.write(to: file)
    }

    /// Starts a saved configuration that has never produced runtime state. Keeps the draft intact on failure.
    public static func startDraft(from folder: URL, evaluator: (any PolicyEvaluating)? = nil) throws -> TrainingRun {
        try validateDraft(in: folder)
        let configuration = try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: folder))
        try configuration.validate(evaluatorAvailable: evaluator != nil)
        return try TrainingRun(folder: folder, configuration: configuration, task: nil, evaluator: evaluator, resuming: false)
    }

    /// A converted Motion take has a run.json for the stage, but its recording
    /// is an input. Never let a training evaluation replace the reference.
    public static func isReferencePlayback(in folder: URL) -> Bool {
        if FileManager.default.fileExists(atPath: RunLayout.url("reference.nbref", in: folder).path) { return true }
        // A removed or renamed source must not turn the surviving replay into
        // a trainable draft. Read only the role during library scans.
        struct Marker: Decodable {
            struct Evidence: Decodable { let role: String }
            let evidence: Evidence
        }
        let index = RunLayout.url(RunLayout.recording, in: folder).appendingPathExtension("index.json")
        guard FileManager.default.fileExists(atPath: index.path) else { return false }
        return (try? FormatsJSON.read(Marker.self, from: index))?.evidence.role == "reference"
    }

    private static func requireTrainingFolder(_ folder: URL) throws {
        guard !isReferencePlayback(in: folder) else {
            throw BipedError("This motion reference is for replay only.", recovery: "Create a separate run for training.")
        }
    }

    public static func validateDraft(in folder: URL) throws {
        try requireTrainingFolder(folder)
        let artifacts = [RunLayout.status, RunLayout.metrics, RunLayout.checkpoints]
        guard !artifacts.contains(where: { FileManager.default.fileExists(atPath: RunLayout.url($0, in: folder).path) }) else {
            throw BipedError("This run has already started.", recovery: "Resume its checkpoint, or create a new run.")
        }
    }

    /// Reopens the run in `folder` to continue from its `latest` checkpoint (or, if that is unreadable, its newest
    /// healthy one). Environments start new episodes on resume.
    public static func resume(from folder: URL, task: (any TrainingTask)? = nil,
                              evaluator: (any PolicyEvaluating)? = nil) throws -> TrainingRun {
        try requireTrainingFolder(folder)
        let configuration = try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: folder))
        try configuration.validate(evaluatorAvailable: evaluator != nil)
        return try TrainingRun(folder: folder, configuration: configuration, task: task, evaluator: evaluator, resuming: true)
    }

    /// Starts the loop on its own thread. With `serve`, the control and viewer sockets are opened first.
    /// `log` receives each line written to `log.txt`.
    public func start(serve: Bool = true, log echo: (@Sendable (String) -> Void)? = nil) throws {
        guard !started.exchange(true, ordering: .acquiringAndReleasing) else {
            throw BipedError("The run has already been started.")
        }
        let log = try RunLog(run: folder, echo: echo)
        var control: ControlServer?
        var viewer: ViewerServer?
        if serve {
            control = try ControlServer(url: RunLayout.controlSocket(for: folder)) { [self] in self.control.handle($0) }
            if let header = task.frameHeader {
                do {
                    viewer = try ViewerServer(url: RunLayout.viewerSocket(for: folder), header: header)
                } catch {
                    control?.stop()
                    throw error
                }
            }
        }
        let servers = (control, viewer)
        let thread = Thread { [self] in
            let outcome = execute(log: log, viewer: servers.1)
            self.control.markEnded()
            servers.0?.stop()
            servers.1?.stop()
            result.withLock { $0 = outcome }
            done.signal()
        }
        thread.name = "nbs.run"
        thread.stackSize = 8 << 20
        thread.start()
    }

    /// Blocks until the run ends.
    public func wait() -> RunOutcome {
        done.wait()
        done.signal()
        return result.withLock { $0 } ?? .failed(message: "The run ended without an outcome.")
    }

    /// The outcome, once the run has ended.
    public var outcome: RunOutcome? { result.withLock { $0 } }

    /// Forces a fault into the run (recovery tests).
    func inject(_ fault: InjectedFault) { control.inject(fault) }

    private func execute(log: RunLog, viewer: ViewerServer?) -> RunOutcome {
        do {
            let loop = try RunLoop(run: self, log: log, viewer: viewer)
            return loop.train()
        } catch {
            log.write("Run failed: \(error)")
            if var status = try? FormatsJSON.read(RunStatus.self, from: RunLayout.url(RunLayout.status, in: folder)) {
                status.state = .failed
                status.message = "\(error)"
                try? FormatsJSON.write(status, to: RunLayout.url(RunLayout.status, in: folder))
            } else {
                try? FormatsJSON.write(RunStatus(state: .failed, progress: 0, totalSteps: 0, updateIndex: 0, elapsedSeconds: 0,
                                                 samplesPerSecond: 0, message: "\(error)"),
                                       to: RunLayout.url(RunLayout.status, in: folder))
            }
            return .failed(message: "\(error)")
        }
    }
}
