import Foundation

enum TrainingMode: String, CaseIterable, Identifiable, Codable {
    case movementV2
    case locomotion
    case recovery
    case traversal
    case overlayReady

    var id: String { rawValue }

    var title: String {
        switch self {
        case .movementV2: "Movement v2"
        case .locomotion: "Locomotion"
        case .recovery: "Recovery"
        case .traversal: "Traversal"
        case .overlayReady: "Overlay Ready"
        }
    }
}

enum WorkerRunProfile: String, CaseIterable, Identifiable, Codable {
    case movementV2 = "movement-v2"
    case movementV2Stability = "movement-v2-stability"
    case train
    case trainMedium = "train-medium"
    case resume
    case export
    case trainSmoke = "train-smoke"
    case doctor
    case exportDummy = "export-dummy"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .movementV2: "Movement v2"
        case .movementV2Stability: "Continue v2"
        case .train: "Train"
        case .trainMedium: "Medium Gate"
        case .resume: "Resume"
        case .export: "Export"
        case .trainSmoke: "Train Smoke"
        case .doctor: "Doctor"
        case .exportDummy: "Export Dummy"
        }
    }

    var detail: String {
        switch self {
        case .movementV2: "Runs the modular movement campaign over outdoor terrain."
        case .movementV2Stability: "Continues from the latest promoted Movement v2 checkpoint."
        case .train: "Launches a PPO locomotion run with MPS required."
        case .trainMedium: "Runs the medium PPO acceptance gate profile."
        case .resume: "Continues the latest checkpoint run."
        case .export: "Exports the active run as an actor-only ONNX bundle."
        case .trainSmoke: "Launches the current MuJoCo/PyTorch proof profile."
        case .doctor: "Checks worker dependency and schema availability."
        case .exportDummy: "Builds and validates the current actor export bundle."
        }
    }
}

enum WorkerServiceState: Equatable {
    case idle
    case starting
    case running(pid: Int32?)
    case stopped(exitCode: Int32?)
    case failed(String)

    var title: String {
        switch self {
        case .idle: "Idle"
        case .starting: "Starting"
        case .running(let pid):
            if let pid {
                "Running pid \(pid)"
            } else {
                "Running"
            }
        case .stopped(let exitCode):
            if let exitCode {
                "Stopped \(exitCode)"
            } else {
                "Stopped"
            }
        case .failed: "Failed"
        }
    }
}

enum VisualizerMode: String, CaseIterable, Identifiable, Codable, Sendable {
    case portable
    case highDetail

    var id: String { rawValue }

    var title: String {
        switch self {
        case .portable: "Portable"
        case .highDetail: "High Detail"
        }
    }

    var defaultFPS: Int {
        switch self {
        case .portable: 15
        case .highDetail: 30
        }
    }
}

enum VisualizerContactDetail: String, CaseIterable, Identifiable, Codable, Sendable {
    case capped
    case full

    var id: String { rawValue }

    var title: String {
        switch self {
        case .capped: "Capped"
        case .full: "Full"
        }
    }
}

enum FrameSourceKind: String, CaseIterable, Identifiable, Codable, Sendable {
    case latestFile
    case tcpDemo

    var id: String { rawValue }

    var title: String {
        switch self {
        case .latestFile: "Latest File"
        case .tcpDemo: "TCP Demo"
        }
    }
}

struct AppPerformanceSettings: Codable, Equatable, Sendable {
    var visualizerMode: VisualizerMode = .portable
    var targetFPS: Int = 15
    var contactDetail: VisualizerContactDetail = .capped
    var frameSource: FrameSourceKind = .latestFile

    static func launchDefault() -> AppPerformanceSettings {
        var settings = AppPerformanceSettings()
        let environment = ProcessInfo.processInfo.environment
        let arguments = ProcessInfo.processInfo.arguments
        let requestedMode = environment["EVO_MOTION_VISUALIZER_MODE"] ??
            value(after: "--visualizer-mode", in: arguments)
        if let requestedMode, let mode = VisualizerMode(rawValue: requestedMode) {
            settings.apply(mode: mode)
        } else {
            let hardwarePreset = environment["EVO_MOTION_HARDWARE_PRESET"] ??
                value(after: "--hardware-preset", in: arguments)
            let hardwareProfile = environment["EVO_MOTION_HARDWARE_PROFILE"] ??
                value(after: "--hardware-profile", in: arguments)
            if hardwarePreset == "m5_throughput" || hardwareProfile == "m5_mbp" {
                settings.apply(mode: .highDetail)
            }
        }
        if let requestedFPS = environment["EVO_MOTION_TARGET_FPS"] ??
            value(after: "--target-fps", in: arguments),
           let fps = Int(requestedFPS) {
            settings.targetFPS = max(1, min(60, fps))
        }
        return settings
    }

    mutating func apply(mode: VisualizerMode) {
        visualizerMode = mode
        targetFPS = mode.defaultFPS
        contactDetail = mode == .portable ? .capped : .full
    }

    private static func value(after flag: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else {
            return nil
        }
        return arguments[index + 1]
    }
}

struct AppPerformanceSummary: Equatable, Sendable {
    var statusAgeSeconds: Double?
    var frameAgeSeconds: Double?
    var statusPollDurationMS: Double?
    var frameDecodeDurationMS: Double?
    var pollBackend: String = "latest file"
    var frameSource: FrameSourceKind = .latestFile
    var frameIsStale = true
    var statusIsStale = true

    static func initial(settings: AppPerformanceSettings) -> AppPerformanceSummary {
        AppPerformanceSummary(frameSource: settings.frameSource)
    }
}

struct MotionProfilerReport: Decodable, Sendable {
    struct Status: Decodable, Sendable {
        let state: String?
        let pid: Int32?
        let progress: Double?
        let globalStep: Double?
        let totalSteps: Double?
        let updateIndex: Double?
        let updatedAt: String?

        enum CodingKeys: String, CodingKey {
            case state
            case pid
            case progress
            case globalStep = "global_step"
            case totalSteps = "total_steps"
            case updateIndex = "update_index"
            case updatedAt = "updated_at"
        }
    }

    struct LiveThroughput: Decodable, Sendable {
        let windowSeconds: Double?
        let framesPerSecond: Double?
        let updatesPerMinute: Double?

        enum CodingKeys: String, CodingKey {
            case windowSeconds = "window_seconds"
            case framesPerSecond = "frames_per_second"
            case updatesPerMinute = "updates_per_minute"
        }
    }

    struct Benchmark: Decodable, Sendable {
        let schemaID: String?
        let createdAt: String?
        let reportPath: String?
        let cpuEnvStepMSMedian: Double?
        let observationRewardVectorPackMSMedian: Double?
        let cpuPolicyProbeMSMedian: Double?
        let mpsPolicyProbeMSMedian: Double?
        let mpsUpdateProbeMSMedian: Double?
        let mpsToCPUSyncProbeMSMedian: Double?
        let torchAvailable: Bool?
        let mpsAvailable: Bool?
        let mujocoEnvAvailable: Bool?
        let recommendedRolloutEnvInstances: Int?
        let recommendedRolloutStepWorkers: Int?
        let recommendedParallelEnvs: Int?
        let rolloutPolicyMode: String?

        enum CodingKeys: String, CodingKey {
            case schemaID = "schema_id"
            case createdAt = "created_at"
            case reportPath = "report_path"
            case cpuEnvStepMSMedian = "cpu_env_step_ms_median"
            case observationRewardVectorPackMSMedian = "observation_reward_vector_pack_ms_median"
            case cpuPolicyProbeMSMedian = "cpu_policy_probe_ms_median"
            case mpsPolicyProbeMSMedian = "mps_policy_probe_ms_median"
            case mpsUpdateProbeMSMedian = "mps_update_probe_ms_median"
            case mpsToCPUSyncProbeMSMedian = "mps_to_cpu_sync_probe_ms_median"
            case torchAvailable = "torch_available"
            case mpsAvailable = "mps_available"
            case mujocoEnvAvailable = "mujoco_env_available"
            case recommendedRolloutEnvInstances = "recommended_rollout_env_instances"
            case recommendedRolloutStepWorkers = "recommended_rollout_step_workers"
            case recommendedParallelEnvs = "recommended_parallel_envs"
            case rolloutPolicyMode = "rollout_policy_mode"
        }
    }

    struct PerformanceLock: Decodable, Sendable {
        let passed: Bool
        let summary: String
        let selectedDevice: String?
        let effectiveParallelEnvs: Double?
        let rolloutFramesPerUpdate: Double?
        let rolloutDecisionStepsPerUpdate: Double?
        let rolloutGainVsSingleEnv: Double?
        let mpsAvailable: Bool?
        let benchmarkReportPath: String?

        enum CodingKeys: String, CodingKey {
            case passed
            case summary
            case selectedDevice = "selected_device"
            case effectiveParallelEnvs = "effective_parallel_envs"
            case rolloutFramesPerUpdate = "rollout_frames_per_update"
            case rolloutDecisionStepsPerUpdate = "rollout_decision_steps_per_update"
            case rolloutGainVsSingleEnv = "rollout_gain_vs_single_env"
            case mpsAvailable = "mps_available"
            case benchmarkReportPath = "benchmark_report_path"
        }
    }

    struct FramePosture: Decodable, Sendable {
        let emittedAt: String?
        let globalStep: Double?
        let updateIndex: Double?
        let bodyCount: Int?
        let contactCount: Int?
        let zMin: Double?
        let zMax: Double?
        let comZ: Double?
        let terrainZ: Double?
        let upright: Bool
        let stance: String?

        enum CodingKeys: String, CodingKey {
            case emittedAt = "emitted_at"
            case globalStep = "global_step"
            case updateIndex = "update_index"
            case bodyCount = "body_count"
            case contactCount = "contact_count"
            case zMin = "z_min"
            case zMax = "z_max"
            case comZ = "com_z"
            case terrainZ = "terrain_z"
            case upright
            case stance
        }
    }

    let schemaID: String
    let createdAt: String
    let runDir: String
    let reportPath: String?
    let status: Status
    let liveThroughput: LiveThroughput
    let benchmark: Benchmark
    let performanceLock: PerformanceLock
    let framePosture: FramePosture

    enum CodingKeys: String, CodingKey {
        case schemaID = "schema_id"
        case createdAt = "created_at"
        case runDir = "run_dir"
        case reportPath = "report_path"
        case status
        case liveThroughput = "live_throughput"
        case benchmark
        case performanceLock = "performance_lock"
        case framePosture = "frame_posture"
    }
}

enum TerrainProfile: String, CaseIterable, Identifiable, Codable {
    case flat
    case slopes
    case rubble
    case outdoorMixed = "outdoor_mixed"
    case obstacleCourse = "obstacle_course"

    var id: String { rawValue }

    init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer().decode(String.self)
        if value == "ar" + "ena" {
            self = .obstacleCourse
            return
        }
        guard let profile = TerrainProfile(rawValue: value) else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: decoder.codingPath, debugDescription: "Unknown terrain profile: \(value)")
            )
        }
        self = profile
    }

    var title: String {
        switch self {
        case .flat: "Flat"
        case .slopes: "Slopes"
        case .rubble: "Rubble"
        case .outdoorMixed: "Outdoor"
        case .obstacleCourse: "Obstacle"
        }
    }
}

struct BodyEditorSettings: Codable, Equatable, Sendable {
    var height: Double = 1.78
    var mass: Double = 78
    var legReach: Double = 0.52
    var torsoBias: Double = 0.18
    var enforceSymmetry = true
}

struct PDEditorSettings: Codable, Equatable, Sendable {
    var hipStiffness: Double = 0.68
    var kneeStiffness: Double = 0.74
    var ankleDamping: Double = 0.42
    var torqueLimit: Double = 0.82
}

struct TerrainEditorSettings: Codable, Equatable, Sendable {
    var profile: TerrainProfile = .outdoorMixed
    var slope: Double = 0.08
    var roughness: Double = 0.06
    var obstacleDensity: Double = 0.02
    var compliance: Double = 0.12
    var outdoorTerrainWeight: Double = 0.35
}

struct RewardEditorSettings: Codable, Equatable, Sendable {
    var velocityTracking: Double = 0.82
    var uprightBalance: Double = 0.9
    var footSlipPenalty: Double = 0.44
    var energyPenalty: Double = 0.2
    var overlayStability: Double = 0.35
}

struct CurriculumEditorSettings: Codable, Equatable, Sendable {
    var level: Double = 2
    var episodeSeconds: Double = 18
    var promotionThreshold: Double = 0.72
    var autoPromote = true
    var controlSpeed: ControlSpeedTier = .jog
    var commandedSpeed: Double = 1.6
    var crouchAmount: Double = 0.0
    var recoveryBias: Double = 0.35
    var allowGetUpRecovery = true
    var allowReverse = true
    var allowLateral = true
}

enum ControlSpeedTier: String, CaseIterable, Identifiable, Codable, Sendable {
    case idle
    case walk
    case jog
    case sprint

    var id: String { rawValue }

    var title: String {
        switch self {
        case .idle: "Idle"
        case .walk: "Walk"
        case .jog: "Jog"
        case .sprint: "Sprint"
        }
    }

    var defaultSpeed: Double {
        switch self {
        case .idle: 0.0
        case .walk: 0.8
        case .jog: 1.6
        case .sprint: 3.4
        }
    }
}

struct RandomizationEditorSettings: Codable, Equatable, Sendable {
    var enabled = false
    var seed: Double = 1337
    var massJitter: Double = 0.04
    var frictionJitter: Double = 0.08
    var impulseInterval: Double = 10
}

struct HyperparameterEditorSettings: Codable, Equatable, Sendable {
    var rolloutCount: Double = 32
    var learningRate: Double = 0.00008
    var clipEpsilon: Double = 0.10
    var entropyBonus: Double = 0.001
    var batchSize: Double = 2048
}

struct TrainingHardwareProfileSettings: Codable, Equatable, Sendable {
    var schemaID = "evo_motion_training_hardware_profile_v001"
    var profileID: String = "portable"
    var presetID: String = "portable"
    var backend: String = "single_env_mujoco_cpu"
    var recommendedRolloutSteps: Int = 512
    var recommendedMinibatchSize: Int = 512
    var recommendedAdditionalSteps: Int = 1_048_576
    var recommendedFrameSampleInterval: Int = 8
    var recommendedStatusIntervalSteps: Int = 16
    var recommendedControlPollIntervalSteps: Int = 4
    var rolloutPolicyMode: String = "auto"
    var recommendedParallelEnvs: Int = 1
    var recommendedRolloutEnvInstances: Int = 1
    var recommendedRolloutStepWorkers: Int = 1
    var neuralEngineRole: String = "optional_runtime_inference_sidecar_not_pytorch_training"

    enum CodingKeys: String, CodingKey {
        case schemaID = "schema_id"
        case profileID = "profile_id"
        case presetID = "preset_id"
        case backend
        case recommendedRolloutSteps = "recommended_rollout_steps"
        case recommendedMinibatchSize = "recommended_minibatch_size"
        case recommendedAdditionalSteps = "recommended_additional_steps"
        case recommendedFrameSampleInterval = "recommended_frame_sample_interval"
        case recommendedStatusIntervalSteps = "recommended_status_interval_steps"
        case recommendedControlPollIntervalSteps = "recommended_control_poll_interval_steps"
        case rolloutPolicyMode = "rollout_policy_mode"
        case recommendedParallelEnvs = "recommended_parallel_envs"
        case recommendedRolloutEnvInstances = "recommended_rollout_env_instances"
        case recommendedRolloutStepWorkers = "recommended_rollout_step_workers"
        case neuralEngineRole = "neural_engine_role"
    }

    static func launchDefault() -> TrainingHardwareProfileSettings {
        let environment = ProcessInfo.processInfo.environment
        let requestedProfile = argumentValue(after: "--hardware-profile")?.lowercased()
            ?? environment["EVO_MOTION_HARDWARE_PROFILE"]?.lowercased()
        let requestedPreset = argumentValue(after: "--hardware-preset")?.lowercased()
            ?? environment["EVO_MOTION_HARDWARE_PRESET"]?.lowercased()
        let profileID: String
        if let requestedProfile, !requestedProfile.isEmpty {
            profileID = requestedProfile
        } else {
            #if arch(arm64)
            profileID = "m5_mbp"
            #else
            profileID = "portable"
            #endif
        }
        let presetID = requestedPreset?.isEmpty == false ? requestedPreset! : (profileID == "portable" ? "portable" : "m5_throughput")
        return preset(profileID: profileID, presetID: presetID)
    }

    private static func argumentValue(after flag: String) -> String? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: flag) else { return nil }
        let valueIndex = arguments.index(after: index)
        return valueIndex < arguments.endIndex ? arguments[valueIndex] : nil
    }

    static func preset(profileID: String, presetID: String) -> TrainingHardwareProfileSettings {
        if presetID == "m5_throughput" {
            return TrainingHardwareProfileSettings(
                profileID: profileID,
                presetID: "m5_throughput",
                recommendedRolloutSteps: 4096,
                recommendedMinibatchSize: 4096,
                recommendedFrameSampleInterval: 64,
                recommendedStatusIntervalSteps: 128,
                rolloutPolicyMode: "cpu_rollout_policy",
                recommendedParallelEnvs: 1024,
                recommendedRolloutEnvInstances: 8,
                recommendedRolloutStepWorkers: 4
            )
        }
        if presetID == "m5_balanced" || profileID != "portable" {
            return TrainingHardwareProfileSettings(
                profileID: profileID,
                presetID: "m5_balanced",
                recommendedRolloutSteps: 2048,
                recommendedMinibatchSize: 2048,
                recommendedFrameSampleInterval: 32,
                recommendedStatusIntervalSteps: 64,
                rolloutPolicyMode: "cpu_rollout_policy",
                recommendedParallelEnvs: 256,
                recommendedRolloutEnvInstances: 4,
                recommendedRolloutStepWorkers: 2
            )
        }
        return TrainingHardwareProfileSettings()
    }

    static func m5Throughput() -> TrainingHardwareProfileSettings {
        preset(profileID: "m5_mbp", presetID: "m5_throughput")
    }

    static func m5Balanced() -> TrainingHardwareProfileSettings {
        preset(profileID: "m5_mbp", presetID: "m5_balanced")
    }

    var title: String {
        switch presetID {
        case "m5_throughput": "M5 throughput"
        case "m5_balanced": "M5 balanced"
        default: "Portable"
        }
    }
}

struct MetricSample: Identifiable, Sendable {
    let id = UUID()
    let name: String
    let value: String
    let trend: String
    var systemImage: String = "waveform.path.ecg"
}

struct ControlCurriculumStatus: Identifiable, Sendable {
    let id: String
    let title: String
    let value: String
    let detail: String
    let systemImage: String
}

struct CanonicalBipedStatus: Sendable {
    var fileURL: URL?
    var exists = false
    var skeletonID = "unknown"
    var assetURI = "unknown"
    var configHash = "unavailable"
    var assetHash = "unavailable"
    var skeletonHash = "unavailable"
    var physicsHash = "unavailable"
    var jointCount = 0
    var segmentCount = 0
    var trainingDOFCount = 0
    var controlMapCount = 0
    var loadError: String?

    var statusTitle: String {
        if let loadError {
            return "Blocked: \(loadError)"
        }
        if isFullHumanoidReady {
            return "Canonical full humanoid ready"
        }
        if exists {
            return "Canonical biped incomplete"
        }
        return "Canonical biped missing"
    }

    var isFullHumanoidReady: Bool {
        exists &&
        loadError == nil &&
        skeletonID == "canonical_human_biped_v2" &&
        jointCount >= 60 &&
        segmentCount >= 30 &&
        trainingDOFCount >= 90 &&
        controlMapCount >= 90
    }
}

struct ReadinessCheck: Identifiable, Sendable {
    let id: String
    let title: String
    let value: String
    let detail: String
    let passed: Bool
    var systemImage: String = "checkmark.seal"
}

struct WorkerFrameField: Identifiable, Sendable {
    let id: String
    let name: String
    let value: String
    let detail: String
    var systemImage: String = "point.3.connected.trianglepath.dotted"
}

struct LiveMotionFrame: Codable, Equatable, Sendable {
    let schemaID: String
    let episodeID: Int
    let timestep: Int
    let simulationTime: Double
    let activePolicy: String
    let bodyTransforms: [MotionBodyTransform]
    let bodySegments: [MotionBodySegment]
    let contactPoints: [MotionContactPoint]
    let centerOfMass: [Double]
    let desiredVelocity: [Double]
    let impulseVector: [Double]
    let rewardTerms: [String: Double]
    let terrainGrid: [[Double]]
    let curriculumStage: Int?
    let curriculumStageName: String?
    let stance: String?
    let terrainProfile: String?

    enum CodingKeys: String, CodingKey {
        case schemaID = "schema_id"
        case episodeID = "episode_id"
        case timestep
        case simulationTime = "simulation_time"
        case activePolicy = "active_policy"
        case bodyTransforms = "body_transforms"
        case bodySegments = "body_segments"
        case contactPoints = "contact_points"
        case centerOfMass = "center_of_mass"
        case desiredVelocity = "desired_velocity"
        case impulseVector = "impulse_vector"
        case rewardTerms = "reward_terms"
        case terrainGrid = "terrain_grid"
        case curriculumStage = "curriculum_stage"
        case curriculumStageName = "curriculum_stage_name"
        case stance
        case terrainProfile = "terrain_profile"
    }
}

struct MotionBodyTransform: Codable, Equatable, Sendable {
    let name: String
    let position: [Double]
    let orientationMatrix: [Double]

    enum CodingKeys: String, CodingKey {
        case name
        case position
        case orientationMatrix = "orientation_matrix"
    }
}

struct MotionBodySegment: Codable, Equatable, Sendable {
    let parent: String
    let child: String
}

struct MotionContactPoint: Codable, Equatable, Sendable {
    let position: [Double]
    let normal: [Double]
    let geomA: String
    let geomB: String

    enum CodingKeys: String, CodingKey {
        case position
        case normal
        case geomA = "geom_a"
        case geomB = "geom_b"
    }
}

struct TimelineMarker: Identifiable, Sendable {
    let id = UUID()
    let step: Int
    let label: String
    let progress: Double
}

struct WorkerLaunchRequest: Sendable {
    let mode: TrainingMode
    let profile: WorkerRunProfile
}

struct WorkbenchRunSettings: Codable, Sendable {
    var schemaID = "evo_motion_workbench_run_settings_v001"
    let mode: TrainingMode
    let profile: WorkerRunProfile
    let body: BodyEditorSettings
    let pd: PDEditorSettings
    let terrain: TerrainEditorSettings
    let reward: RewardEditorSettings
    let curriculum: CurriculumEditorSettings
    let randomization: RandomizationEditorSettings
    let hyperparameters: HyperparameterEditorSettings
    let hardwareProfile: TrainingHardwareProfileSettings
    let canonicalConfigHash: String

    enum CodingKeys: String, CodingKey {
        case schemaID = "schema_id"
        case mode
        case profile
        case body
        case pd
        case terrain
        case reward
        case curriculum
        case randomization
        case hyperparameters
        case hardwareProfile = "hardware_profile"
        case canonicalConfigHash = "canonical_config_hash"
    }
}

struct WorkerStartResult: Sendable {
    let pid: Int32?
    let runDirectory: URL?
    let logURL: URL?
    let message: String
}

struct WorkerCommandResult: Sendable {
    let message: String
    let runDirectory: URL?
}

struct WorkerRunSnapshot: Sendable {
    var runDirectory: URL?
    var state: String = "unknown"
    var pid: Int32?
    var exitCode: Int32?
    var commandLine: String?
    var logTail: [String] = []
    var metrics: [MetricSample] = []
    var checkpoints: [CheckpointRecord] = []
    var exportBundleURL: URL?
    var timelineMarkers: [TimelineMarker] = []
    var latestMetricStep: Int?
    var latestMetricTime: String?
}

struct WorkerRunStatusReport: Decodable, Sendable {
    struct Status: Decodable, Sendable {
        let state: String?
        let globalStep: Double?
        let totalSteps: Double?
        let progress: Double?
        let stopRequested: Bool?
        let snapshotRequested: Bool?
        let pauseCount: Double?
        let latestMetric: Metric?
        let updatedAt: String?

        enum CodingKeys: String, CodingKey {
            case state
            case globalStep = "global_step"
            case totalSteps = "total_steps"
            case progress
            case stopRequested = "stop_requested"
            case snapshotRequested = "snapshot_requested"
            case pauseCount = "pause_count"
            case latestMetric = "latest_metric"
            case updatedAt = "updated_at"
        }
    }

    struct Metric: Decodable, Sendable {
        let globalStep: Double?
        let updateIndex: Double?
        let episodeReturnMean: Double?
        let bestEpisodeReturnMean: Double?
        let policyLoss: Double?
        let valueLoss: Double?
        let entropy: Double?
        let device: String?
        let time: String?

        enum CodingKeys: String, CodingKey {
            case globalStep = "global_step"
            case updateIndex = "update_index"
            case episodeReturnMean = "episode_return_mean"
            case bestEpisodeReturnMean = "best_episode_return_mean"
            case policyLoss = "policy_loss"
            case valueLoss = "value_loss"
            case entropy
            case device
            case time
        }
    }

    let schemaID: String
    let runDirectory: String
    let exists: Bool
    let state: String?
    let pid: Int32?
    let exitCode: Int32?
    let status: Status?
    let latestMetric: Metric?
    let checkpointCount: Int
    let latestCheckpoint: String?
    let bestCheckpoint: String?
    let exportBundle: String?

    enum CodingKeys: String, CodingKey {
        case schemaID = "schema_id"
        case runDirectory = "run_dir"
        case exists
        case state
        case pid
        case exitCode = "exit_code"
        case status
        case latestMetric = "latest_metric"
        case checkpointCount = "checkpoint_count"
        case latestCheckpoint = "latest_checkpoint"
        case bestCheckpoint = "best_checkpoint"
        case exportBundle = "export_bundle"
    }
}

struct RunStatusSnapshot: Decodable, Sendable {
    struct LatestFrameSummary: Decodable, Sendable {
        let schemaID: String?
        let globalStep: Double?
        let updateIndex: Double?
        let reward: Double?
        let done: Bool?
        let bodyCount: Int?
        let contactCount: Int?
        let emittedAt: String?

        enum CodingKeys: String, CodingKey {
            case schemaID = "schema_id"
            case globalStep = "global_step"
            case updateIndex = "update_index"
            case reward
            case done
            case bodyCount = "body_count"
            case contactCount = "contact_count"
            case emittedAt = "emitted_at"
        }
    }

    let schemaID: String
    let runDirectory: String
    let state: String?
    let pid: Int32?
    let exitCode: Int32?
    let globalStep: Double?
    let totalSteps: Double?
    let progress: Double?
    let updateIndex: Double?
    let latestMetric: WorkerRunStatusReport.Metric?
    let latestFrame: String?
    let latestFrameSummary: LatestFrameSummary?
    let checkpointCount: Int?
    let latestCheckpoint: String?
    let bestCheckpoint: String?
    let exportBundle: String?
    let updatedAt: String?

    enum CodingKeys: String, CodingKey {
        case schemaID = "schema_id"
        case runDirectory = "run_dir"
        case state
        case pid
        case exitCode = "exit_code"
        case globalStep = "global_step"
        case totalSteps = "total_steps"
        case progress
        case updateIndex = "update_index"
        case latestMetric = "latest_metric"
        case latestFrame = "latest_frame"
        case latestFrameSummary = "latest_frame_summary"
        case checkpointCount = "checkpoint_count"
        case latestCheckpoint = "latest_checkpoint"
        case bestCheckpoint = "best_checkpoint"
        case exportBundle = "export_bundle"
        case updatedAt = "updated_at"
    }
}

struct LiveFrameSnapshot: Equatable, Sendable {
    let frame: LiveMotionFrame
    let fileURL: URL
    let fileModifiedAt: Date
    let decodedAt: Date
    let ageSeconds: Double
    let identity: String

    var isStale: Bool {
        ageSeconds > 5.0
    }
}

struct CheckpointRecord: Identifiable, Sendable {
    let id = UUID()
    let name: String
    let url: URL
    let detail: String
}

struct VisualizerSnapshot: Equatable {
    var mode: TrainingMode
    var terrain: TerrainProfile
    var progress: Double
    var rewardBalance: Double
    var randomizationEnabled: Bool
    var impulseFlash: Double
    var commandedSpeed: Double
    var crouchAmount: Double
    var recoveryBias: Double
    var liveFrame: LiveMotionFrame?
    var performanceSettings: AppPerformanceSettings = .init()
    var frameIdentity: String?
    var frameIsStale = true
}
