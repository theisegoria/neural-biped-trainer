import Foundation

// What a training run looks like from outside: the folder it writes, how it is controlled, and how its policy is
// judged. The training helper (`neural-biped train`), the evaluator and the app are written against these and do not
// import each other's internals. Change this file only in the main session.

/// The files of a run folder. Everything a run produces is here, so a run can be listed, opened, resumed, compared
/// and deleted as one folder.
public enum RunLayout {
    /// The run's full configuration (character, environment, PPO, supervisor, seed), written once at the start.
    public static let configuration = "run.json"
    /// `RunStatus`, rewritten atomically about once a second.
    public static let status = "status.json"
    /// One `MetricsRecord` per update, as JSON lines.
    public static let metrics = "metrics.jsonl"
    /// One `InterventionRecord` per supervisor action, as JSON lines.
    public static let interventions = "interventions.jsonl"
    /// Checkpoints (`TensorArchive` files): `latest.nbcheckpoint`, `best.nbcheckpoint`, and a short rolling window of
    /// healthy ones named by update index.
    public static let checkpoints = "checkpoints"
    /// One `EvaluationReport` per evaluation, named by update index, plus `latest.json`.
    public static let evaluations = "evaluations"
    /// The exported `PolicyBundle`, once there is one.
    public static let export = "export"
    /// The helper's log, in plain text.
    public static let log = "log.txt"
    /// The `FrameHeader` and recorded `FramePacket`s of evaluation rollouts, as a `FrameStream` file, for replay.
    public static let recording = "recording.nbframes"

    public static func url(_ name: String, in run: URL) -> URL { run.appendingPathComponent(name) }

    /// Where a run's sockets live. Unix socket paths are limited to 104 bytes, so they cannot be in the run folder;
    /// they are in a short temporary folder named from a stable hash of the run folder's path.
    public static func socketDirectory(for run: URL) -> URL {
        var hash: UInt64 = 0xCBF2_9CE4_8422_2325
        let canonical = run.resolvingSymlinksInPath().standardizedFileURL
        for byte in canonical.path.utf8 { hash = (hash ^ UInt64(byte)) &* 0x0000_0100_0000_01B3 }
        return URL(fileURLWithPath: "/tmp", isDirectory: true)
            .appendingPathComponent("nbs-" + String(hash, radix: 16), isDirectory: true)
    }

    /// The control socket: a Unix stream socket. A client sends one `RunControlCommand` as a line of JSON and reads
    /// one `RunControlReply` as a line of JSON; it may send several commands on one connection.
    public static func controlSocket(for run: URL) -> URL { socketDirectory(for: run).appendingPathComponent("control.sock") }

    /// The viewer socket: a Unix stream socket carrying a `FrameStream`. Every client first receives the
    /// `FrameHeader`, then `FramePacket`s of the environment being viewed, at no more than 60 per second. A slow
    /// client is sent the newest frame, not a backlog.
    public static func viewerSocket(for run: URL) -> URL { socketDirectory(for: run).appendingPathComponent("viewer.sock") }
}

/// What can be asked of a running helper.
public enum RunControlCommand: Codable, Sendable, Equatable {
    /// Stop collecting and updating until `resume`; the process and its sockets stay up.
    case pause
    case resume
    /// Write a checkpoint, then exit with the run marked `stopped`.
    case stop
    /// Write a checkpoint now.
    case checkpoint
    /// Run the evaluation suite on the current policy now.
    case evaluate
    /// Which environment the viewer socket shows.
    case view(environment: Int)
    /// Push the viewed character: a force in newtons, in world coordinates, for a fifth of a second.
    case push(x: Double, y: Double, z: Double)
    /// Override the balance assist (0...1). `nil` returns it to the curriculum.
    case assist(strength: Double?)
}

public struct RunControlReply: Codable, Sendable, Equatable {
    public var accepted: Bool
    /// Why not, when `accepted` is false.
    public var message: String?

    public init(accepted: Bool, message: String? = nil) {
        self.accepted = accepted
        self.message = message
    }
}

/// Judges a policy. The training loop calls this to gate the curriculum, pick the best checkpoint and decide when
/// the run has passed; it never grades itself on training rollouts. Evaluation is deterministic for a given policy.
public protocol PolicyEvaluating: Sendable {
    /// The suite's name, written into the report.
    var suiteName: String { get }
    /// Runs every scenario of the suite. `stage` names the curriculum stage whose scenarios gate promotion, or is
    /// `nil` for the whole suite.
    func evaluate(_ policy: PolicySnapshot, stage: String?) throws -> EvaluationReport
}
