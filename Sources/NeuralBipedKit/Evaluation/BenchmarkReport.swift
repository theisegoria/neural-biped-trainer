import Darwin
import Foundation

/// The Mac a benchmark ran on.
public struct MachineInfo: Codable, Sendable, Equatable {
    public var chip: String
    public var model: String
    public var performanceCores: Int
    public var efficiencyCores: Int
    public var totalCores: Int
    public var memoryBytes: UInt64
    public var operatingSystem: String

    /// This Mac, from `sysctl` and `ProcessInfo`.
    public static func current() -> MachineInfo {
        func string(_ name: String) -> String? {
            var size = 0
            guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
            var buffer = [CChar](repeating: 0, count: size)
            guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
            return String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        }
        func integer(_ name: String) -> Int? {
            var value: Int64 = 0
            var size = MemoryLayout<Int64>.size
            guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
            return size == 4 ? Int(Int32(truncatingIfNeeded: value)) : Int(value)
        }
        let total = integer("hw.physicalcpu") ?? ProcessInfo.processInfo.activeProcessorCount
        let performance = integer("hw.perflevel0.physicalcpu") ?? total
        return MachineInfo(
            chip: string("machdep.cpu.brand_string") ?? "unknown", model: string("hw.model") ?? "unknown",
            performanceCores: performance, efficiencyCores: integer("hw.perflevel1.physicalcpu") ?? max(0, total - performance),
            totalCores: total, memoryBytes: ProcessInfo.processInfo.physicalMemory,
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString)
    }
}

/// Where rollout inference runs.
public enum InferenceBackend: String, Codable, Sendable, CaseIterable {
    /// `PolicyInference` (Accelerate) on the calling thread.
    case cpu
    /// Core ML restricted to the CPU, Float32.
    case coreMLCPU
    /// Core ML on the CPU and GPU, Float32.
    case coreMLGPU
    /// Core ML on the CPU and Neural Engine, Float16 with an enumerated batch shape.
    case coreMLNeuralEngine

    public var label: String {
        switch self {
        case .cpu: "CPU (Accelerate)"
        case .coreMLCPU: "Core ML, CPU only"
        case .coreMLGPU: "Core ML, CPU and GPU"
        case .coreMLNeuralEngine: "Core ML, Neural Engine (Float16)"
        }
    }
}

/// "measured" or "not measured". A stage that did not run carries the reason, never a guessed number.
public enum MeasurementStatus: String, Codable, Sendable {
    case measured
    case notMeasured = "not measured"
}

public struct PhysicsMeasurement: Codable, Sendable, Equatable {
    public var threads: Int
    public var environments: Int
    public var controlStepsPerSecond: Double
}

public struct InferenceMeasurement: Codable, Sendable, Equatable {
    public var backend: InferenceBackend
    public var environments: Int
    public var status: MeasurementStatus
    /// Seconds for one batch of `environments` rows.
    public var secondsPerBatch: Double?
    /// Seconds to make new weights usable: `load` for the CPU; write, compile and load the package for Core ML.
    public var rebuildSeconds: Double?
    /// Counts by preferred device and operator from MLComputePlan. May
    /// differ from actual runtime dispatch under load.
    public var plannedOperations: [String: Int]?
    public var maxActionError: Double?
    public var note: String?
}

public struct LoopMeasurement: Codable, Sendable, Equatable {
    public var backend: InferenceBackend
    public var environments: Int
    public var threads: Int
    public var status: MeasurementStatus
    /// Control steps (samples) collected per second, physics and inference together.
    public var samplesPerSecond: Double?
    /// The same with one rebuild per rollout of `rolloutSteps` steps charged, as training changes weights every update.
    public var samplesPerSecondWithRebuild: Double?
    public var note: String?
}

public struct UpdateMeasurement: Codable, Sendable, Equatable {
    public var status: MeasurementStatus
    public var minibatchRows: Int
    public var secondsPerMinibatch: Double?
    public var note: String?
}

/// The settings the benchmark recommends for training rollouts on this Mac, with the reasoning.
public struct RecommendedSettings: Codable, Sendable, Equatable {
    public var environmentCount: Int
    public var threadCount: Int
    public var inferenceBackend: InferenceBackend
    public var samplesPerSecond: Double
    public var reasoning: String
}

/// What `ComputeBenchmark` measured.
public struct BenchmarkReport: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-benchmark/1"

    public var schema = BenchmarkReport.currentSchema
    public var kitVersion = NeuralBipedKit.version
    public var machine: MachineInfo
    public var character: String
    public var observationCount: Int
    public var actionCount: Int
    /// Hidden layer widths of the policy network used for inference and updates.
    public var hiddenWidths: [Int]
    /// Control steps per rollout, used to charge rebuild cost.
    public var rolloutSteps: Int
    public var quick: Bool
    public var physics: [PhysicsMeasurement]
    public var inference: [InferenceMeasurement]
    public var wholeLoop: [LoopMeasurement]
    public var update: UpdateMeasurement
    public var recommended: RecommendedSettings
    /// Stages that did not run, and why.
    public var notMeasured: [String]
}
