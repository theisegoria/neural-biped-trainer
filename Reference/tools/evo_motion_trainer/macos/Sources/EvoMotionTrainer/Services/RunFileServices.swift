import Foundation
import Darwin
import OSLog

enum AppTelemetry {
    static let subsystem = Bundle.main.bundleIdentifier ?? "dev.indietools.NeuralBipedTrainer"
    static let runStatus = Logger(subsystem: subsystem, category: "RunStatus")
    static let frameSource = Logger(subsystem: subsystem, category: "FrameSource")
    static let viewport = Logger(subsystem: subsystem, category: "Viewport")
    static let workerCommand = Logger(subsystem: subsystem, category: "WorkerCommand")
    static let performance = Logger(subsystem: subsystem, category: "Performance")
}

struct RunStatusFileResult: Sendable {
    let snapshot: RunStatusSnapshot
    let fileModifiedAt: Date
    let decodedAt: Date
    let ageSeconds: Double
    let durationMS: Double
    let metricDeviceFallback: String?
    let exitCodeFallback: Int32?
    let processRunning: Bool?
}

final class RunStatusFileService: Sendable {
    func load(runDirectory: URL) async throws -> RunStatusFileResult {
        let statusURL = runDirectory.appendingPathComponent("status.json")
        return try await Task.detached(priority: .utility) {
            let start = Date()
            let fileInfo = try fastFileInfo(for: statusURL)
            let modifiedAt = fileInfo.modifiedAt
            let data = try Data(contentsOf: statusURL, options: [.mappedIfSafe])
            let snapshot = try JSONDecoder().decode(RunStatusSnapshot.self, from: data)
            let metricDeviceFallback = snapshot.latestMetric?.device ??
                latestMetricDevice(runDirectory: runDirectory)
            let exitCodeFallback = workerExitCode(runDirectory: runDirectory)
            let processRunning = snapshot.pid.map(processIsRunning)
            let decodedAt = Date()
            return RunStatusFileResult(
                snapshot: snapshot,
                fileModifiedAt: modifiedAt,
                decodedAt: decodedAt,
                ageSeconds: max(0.0, decodedAt.timeIntervalSince(modifiedAt)),
                durationMS: decodedAt.timeIntervalSince(start) * 1_000.0,
                metricDeviceFallback: metricDeviceFallback,
                exitCodeFallback: exitCodeFallback,
                processRunning: processRunning
            )
        }.value
    }
}

struct LiveFrameFileResult: Sendable {
    let snapshot: LiveFrameSnapshot?
    let fileModifiedAt: Date?
    let ageSeconds: Double?
    let durationMS: Double
    let changed: Bool
    let missing: Bool
}

@MainActor
final class LiveFrameFileService {
    private var lastIdentity: String?

    func reset() {
        lastIdentity = nil
    }

    func loadLatestFrame(runDirectory: URL) async throws -> LiveFrameFileResult {
        let frameURL = runDirectory.appendingPathComponent("frames/latest_frame.json")
        let previousIdentity = lastIdentity
        let result = try await Task.detached(priority: .utility) {
            let start = Date()
            guard let fileInfo = try? fastFileInfo(for: frameURL) else {
                return LiveFrameFileResult(
                    snapshot: nil,
                    fileModifiedAt: nil,
                    ageSeconds: nil,
                    durationMS: Date().timeIntervalSince(start) * 1_000.0,
                    changed: false,
                    missing: true
                )
            }

            let modifiedAt = fileInfo.modifiedAt
            let size = fileInfo.size
            let identity = "\(modifiedAt.timeIntervalSince1970):\(size)"
            let now = Date()
            let age = max(0.0, now.timeIntervalSince(modifiedAt))
            guard identity != previousIdentity else {
                return LiveFrameFileResult(
                    snapshot: nil,
                    fileModifiedAt: modifiedAt,
                    ageSeconds: age,
                    durationMS: now.timeIntervalSince(start) * 1_000.0,
                    changed: false,
                    missing: false
                )
            }

            let data = try Data(contentsOf: frameURL, options: [.mappedIfSafe])
            let frame = try JSONDecoder().decode(LiveMotionFrame.self, from: data)
            let decodedAt = Date()
            let snapshot = LiveFrameSnapshot(
                frame: frame,
                fileURL: frameURL,
                fileModifiedAt: modifiedAt,
                decodedAt: decodedAt,
                ageSeconds: max(0.0, decodedAt.timeIntervalSince(modifiedAt)),
                identity: identity
            )
            return LiveFrameFileResult(
                snapshot: snapshot,
                fileModifiedAt: modifiedAt,
                ageSeconds: snapshot.ageSeconds,
                durationMS: decodedAt.timeIntervalSince(start) * 1_000.0,
                changed: true,
                missing: false
            )
        }.value

        if let identity = result.snapshot?.identity {
            lastIdentity = identity
        }
        return result
    }
}

private struct FastFileInfo: Sendable {
    let modifiedAt: Date
    let size: Int
}

private struct MetricDeviceProbe: Decodable {
    let device: String?
}

private func fastFileInfo(for url: URL) throws -> FastFileInfo {
    var statInfo = stat()
    let result = url.path.withCString { path in
        Darwin.lstat(path, &statInfo)
    }
    guard result == 0 else {
        let code = POSIXErrorCode(rawValue: errno) ?? .EIO
        throw POSIXError(code)
    }
    let seconds = TimeInterval(statInfo.st_mtimespec.tv_sec)
    let nanoseconds = TimeInterval(statInfo.st_mtimespec.tv_nsec) / 1_000_000_000.0
    return FastFileInfo(
        modifiedAt: Date(timeIntervalSince1970: seconds + nanoseconds),
        size: Int(statInfo.st_size)
    )
}

private func latestMetricDevice(runDirectory: URL) -> String? {
    let metricsURL = runDirectory.appendingPathComponent("training_metrics.jsonl")
    guard let line = lastNonEmptyLine(in: metricsURL),
          let data = line.data(using: .utf8),
          let probe = try? JSONDecoder().decode(MetricDeviceProbe.self, from: data)
    else {
        return nil
    }
    return probe.device
}

private func workerExitCode(runDirectory: URL) -> Int32? {
    let exitCodeURL = runDirectory.appendingPathComponent("exit_code")
    if let text = try? String(contentsOf: exitCodeURL, encoding: .utf8),
       let direct = Int32(text.trimmingCharacters(in: .whitespacesAndNewlines)) {
        return direct
    }

    let logURL = runDirectory.appendingPathComponent("worker.log")
    guard let tail = fileTail(in: logURL) else { return nil }
    for line in tail.split(whereSeparator: \.isNewline).reversed() {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let range = trimmed.range(of: "exit_code=") else { continue }
        let value = trimmed[range.upperBound...].prefix { $0.isNumber || $0 == "-" }
        if let exitCode = Int32(value) {
            return exitCode
        }
    }
    return nil
}

private func processIsRunning(pid: Int32) -> Bool {
    if Darwin.kill(pid, 0) == 0 {
        return true
    }
    return errno == EPERM
}

private func lastNonEmptyLine(in url: URL) -> String? {
    guard let tail = fileTail(in: url) else { return nil }
    return tail
        .split(whereSeparator: \.isNewline)
        .reversed()
        .first { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        .map(String.init)
}

private func fileTail(in url: URL, maxBytes: UInt64 = 64 * 1_024) -> String? {
    guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
    defer { try? handle.close() }

    let endOffset: UInt64
    do {
        endOffset = try handle.seekToEnd()
        let startOffset = endOffset > maxBytes ? endOffset - maxBytes : 0
        try handle.seek(toOffset: startOffset)
        guard let data = try handle.readToEnd(), !data.isEmpty else { return nil }
        return String(data: data, encoding: .utf8)
    } catch {
        return nil
    }
}
