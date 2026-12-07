import Foundation

/// What the benchmark recommended on one Mac, stored so new training runs can use it.
///
/// Only the thread count is applied to a run without being asked: it changes how fast samples are collected and
/// nothing else. The environment count also sets the batch size, so it changes what is learned and stays a choice.
public struct HardwarePreset: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-hardware-preset/1"

    public var schema = HardwarePreset.currentSchema
    public var kitVersion = NeuralBipedKit.version
    public var chip: String
    public var model: String
    public var operatingSystem: String
    /// When the benchmark ran, ISO 8601.
    public var measuredAt: String
    public var character: String
    public var observationCount: Int
    public var actionCount: Int
    public var environmentCount: Int
    public var threadCount: Int
    public var inferenceBackend: InferenceBackend
    /// Whole-loop samples per second of the recommended combination, with rebuild cost charged.
    public var samplesPerSecond: Double
    /// A quick benchmark measures less, for less time.
    public var quick: Bool
    /// Stages the benchmark skipped, so the preset says what it did not compare.
    public var notMeasured: [String]

    public init(report: BenchmarkReport, measuredAt: Date = Date()) {
        chip = report.machine.chip
        model = report.machine.model
        operatingSystem = report.machine.operatingSystem
        self.measuredAt = ISO8601DateFormatter().string(from: measuredAt)
        character = report.character
        observationCount = report.observationCount
        actionCount = report.actionCount
        environmentCount = report.recommended.environmentCount
        threadCount = report.recommended.threadCount
        inferenceBackend = report.recommended.inferenceBackend
        samplesPerSecond = report.recommended.samplesPerSecond
        quick = report.quick
        notMeasured = report.notMeasured
    }

    /// Where the preset is kept: `NBS_HARDWARE_PRESET` when set, else
    /// `~/Library/Application Support/Neural Biped Studio/hardware-preset.json`.
    public static var defaultURL: URL {
        if let override = ProcessInfo.processInfo.environment["NBS_HARDWARE_PRESET"], !override.isEmpty {
            return URL(fileURLWithPath: override)
        }
        return URL.applicationSupportDirectory.appending(path: "Neural Biped Studio/hardware-preset.json")
    }

    /// A preset measured on another chip or model says nothing about this one.
    public func applies(to machine: MachineInfo) -> Bool {
        schema == Self.currentSchema && chip == machine.chip && model == machine.model && threadCount >= 1
    }

    public func write(to url: URL = HardwarePreset.defaultURL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FormatsJSON.write(self, to: url)
    }

    /// The stored preset when there is one, it can be read, and it was measured on `machine`.
    public static func load(from url: URL = HardwarePreset.defaultURL, for machine: MachineInfo = .current()) -> HardwarePreset? {
        guard let data = try? Data(contentsOf: url),
              let preset = try? FormatsJSON.decoder().decode(HardwarePreset.self, from: data),
              preset.applies(to: machine) else { return nil }
        return preset
    }
}
