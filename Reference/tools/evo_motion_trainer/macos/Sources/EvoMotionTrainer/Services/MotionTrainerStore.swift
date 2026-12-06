import Combine
import AppKit
import Foundation

@MainActor
final class MotionTrainerStore: ObservableObject {
    @Published var selectedMode: TrainingMode = .movementV2
    @Published var selectedProfile: WorkerRunProfile = .movementV2Stability
    @Published var workerState: WorkerServiceState = .idle
    @Published var selectedTimelineProgress: Double = 0.0
    @Published var statusLine = "Ready to configure a fidelity-first humanoid pre-run."
    @Published var runSnapshot = WorkerRunSnapshot(runDirectory: nil)
    @Published var canonicalBipedStatus = CanonicalBipedStatus()
    @Published var explicitReadyForFullRun = false
    @Published var preparedTrainingSummary: String?
    @Published var liveMotionFrame: LiveMotionFrame?
    @Published var liveFrameSnapshot: LiveFrameSnapshot?
    @Published var frameStreamStatus = "Waiting for latest MuJoCo frame file..."
    @Published var performanceSettings = AppPerformanceSettings.launchDefault()
    @Published var performanceSummary: AppPerformanceSummary
    @Published var hardwareProfile = TrainingHardwareProfileSettings.launchDefault()
    @Published var profilerReport: MotionProfilerReport?
    @Published var profilerStatus = "No app profile captured yet."
    @Published var profilerIsCapturing = false

    @Published var body = BodyEditorSettings()
    @Published var pd = PDEditorSettings()
    @Published var terrain = TerrainEditorSettings()
    @Published var reward = RewardEditorSettings()
    @Published var curriculum = CurriculumEditorSettings()
    @Published var randomization = RandomizationEditorSettings()
    @Published var hyperparameters = HyperparameterEditorSettings()

    private let workerService: WorkerProcessServicing
    private let frameStreamService = FrameStreamService()
    private let runStatusFileService = RunStatusFileService()
    private let liveFrameFileService = LiveFrameFileService()
    private var latestRunWatchTask: Task<Void, Never>?
    private var statusPollingTask: Task<Void, Never>?
    private var framePollingTask: Task<Void, Never>?
    private var statusRefreshInFlight = false
    private var frameRefreshInFlight = false
    private var lastFrameStaleState = true
    private var lastFrameStatusAgeBucket: Int?
    private let activeFramePollNanoseconds: UInt64 = 1_000_000_000
    private let terminalFramePollNanoseconds: UInt64 = 30_000_000_000

    init(workerService: WorkerProcessServicing = WorkerProcessService()) {
        self.workerService = workerService
        self.performanceSummary = AppPerformanceSummary.initial(settings: AppPerformanceSettings.launchDefault())
        applyHardwareProfileToWorkbench()
        refreshCanonicalBipedStatus()
        attachLatestRun(fallbackToDemo: true)
        startLatestRunWatch()
        if Self.hasArgument("--auto-start-training") {
            explicitReadyForFullRun = true
            selectedMode = .movementV2
            selectedProfile = .movementV2Stability
            statusLine = "Auto-start requested for Movement v2 continuation."
            Task { [weak self] in
                try? await Task.sleep(nanoseconds: 800_000_000)
                guard let self else { return }
                if case .running = self.workerState { return }
                self.startWorker()
            }
        }
    }

    deinit {
        latestRunWatchTask?.cancel()
        statusPollingTask?.cancel()
        framePollingTask?.cancel()
        frameStreamService.stop()
    }

    var metrics: [MetricSample] {
        if !runSnapshot.metrics.isEmpty {
            return runSnapshot.metrics
        }
        return [
            MetricSample(name: "Reward", value: formatted(reward.velocityTracking), trend: "velocity weight", systemImage: "chart.line.uptrend.xyaxis"),
            MetricSample(name: "Curriculum", value: "L\(Int(curriculum.level))", trend: "\(Int(curriculum.episodeSeconds))s episodes", systemImage: "stairs"),
            MetricSample(name: "Device", value: "MPS", trend: "required before real run", systemImage: "cpu"),
            MetricSample(name: "Checkpoint", value: runSnapshot.bestCheckpointName, trend: runSnapshot.state, systemImage: "archivebox")
        ]
    }

    var readinessChecks: [ReadinessCheck] {
        return [
            ReadinessCheck(
                id: "canonical",
                title: "Canonical biped",
                value: canonicalBipedStatus.skeletonID,
                detail: canonicalBipedStatus.statusTitle,
                passed: canonicalBipedStatus.isFullHumanoidReady,
                systemImage: "figure.walk"
            ),
            ReadinessCheck(
                id: "manifest",
                title: "Training manifest",
                value: "\(canonicalBipedStatus.jointCount)j / \(canonicalBipedStatus.trainingDOFCount)dof",
                detail: "\(canonicalBipedStatus.segmentCount) segments, \(canonicalBipedStatus.controlMapCount) mapped controls",
                passed: canonicalBipedStatus.jointCount >= 60 && canonicalBipedStatus.trainingDOFCount >= 90,
                systemImage: "list.bullet.rectangle"
            ),
            ReadinessCheck(
                id: "rewards",
                title: "Reward shape",
                value: formatted(reward.velocityTracking + reward.uprightBalance),
                detail: "Velocity, upright, slip, energy, and overlay terms configured",
                passed: reward.velocityTracking > 0 && reward.uprightBalance > 0 && reward.energyPenalty >= 0,
                systemImage: "target"
            ),
            ReadinessCheck(
                id: "curriculum",
                title: "Curriculum",
                value: "\(curriculum.controlSpeed.title) \(formatted(curriculum.commandedSpeed))m/s",
                detail: "Crouch \(formatted(curriculum.crouchAmount)), recovery \(formatted(curriculum.recoveryBias)), stage \(Int(curriculum.level))",
                passed: curriculum.episodeSeconds >= 4 &&
                    curriculum.promotionThreshold >= 0.2 &&
                    curriculum.commandedSpeed >= 0.0 &&
                    curriculum.crouchAmount >= 0.0 &&
                    curriculum.recoveryBias >= 0.0,
                systemImage: "arrow.up.forward.circle"
            ),
            ReadinessCheck(
                id: "randomization",
                title: "Randomization",
                value: randomization.enabled ? "on" : "off",
                detail: "Seed \(Int(randomization.seed)), mass \(formatted(randomization.massJitter)), friction \(formatted(randomization.frictionJitter))",
                passed: randomization.seed >= 0 && randomization.massJitter >= 0 && randomization.frictionJitter >= 0,
                systemImage: "shuffle"
            ),
            ReadinessCheck(
                id: "hyperparameters",
                title: movementProfileSelected ? "M5 PPO budget" : "PPO budget",
                value: "\(effectiveRolloutSteps) / \(effectiveMinibatchSize)",
                detail: movementProfileSelected
                    ? "\(hardwareProfile.title), \(hardwareProfile.rolloutPolicyMode), \(hardwareProfile.recommendedRolloutEnvInstances) live envs / \(hardwareProfile.recommendedParallelEnvs) target; LR \(formatted(hyperparameters.learningRate))"
                    : "LR \(formatted(hyperparameters.learningRate)), clip \(formatted(hyperparameters.clipEpsilon)), entropy \(formatted(hyperparameters.entropyBonus))",
                passed: effectiveRolloutSteps >= 16 && effectiveMinibatchSize >= 64 && hyperparameters.learningRate > 0,
                systemImage: "slider.horizontal.3"
            )
        ]
    }

    var fullHumanoidReady: Bool {
        readinessChecks.allSatisfy(\.passed)
    }

    var canStartTraining: Bool {
        fullHumanoidReady && explicitReadyForFullRun
    }

    private var movementProfileSelected: Bool {
        selectedProfile == .movementV2 || selectedProfile == .movementV2Stability || selectedProfile == .resume
    }

    private var effectiveRolloutSteps: Int {
        movementProfileSelected ? hardwareProfile.recommendedRolloutSteps : Int(hyperparameters.rolloutCount)
    }

    private var effectiveMinibatchSize: Int {
        movementProfileSelected ? hardwareProfile.recommendedMinibatchSize : Int(hyperparameters.batchSize)
    }

    var liveFrameFields: [WorkerFrameField] {
        if let liveMotionFrame {
            let totalReward = liveMotionFrame.rewardTerms["total"] ?? 0.0
            let uprightness = liveMotionFrame.rewardTerms["uprightness"] ?? 0.0
            return [
                WorkerFrameField(
                    id: "frame",
                    name: "frame_stream",
                    value: "#\(liveMotionFrame.timestep)",
                    detail: frameStreamStatus,
                    systemImage: "dot.radiowaves.left.and.right"
                ),
                WorkerFrameField(
                    id: "bodies",
                    name: "body_transforms",
                    value: "\(liveMotionFrame.bodyTransforms.count)",
                    detail: "\(liveMotionFrame.bodySegments.count) streamed body segments",
                    systemImage: "figure.walk.motion"
                ),
                WorkerFrameField(
                    id: "contacts",
                    name: "contact_points",
                    value: "\(liveMotionFrame.contactPoints.count)",
                    detail: "COM \(formattedVector(liveMotionFrame.centerOfMass))",
                    systemImage: "point.3.connected.trianglepath.dotted"
                ),
                WorkerFrameField(
                    id: "policy",
                    name: "active_policy",
                    value: liveMotionFrame.activePolicy,
                    detail: "\(liveMotionFrame.curriculumStageName ?? "stage") \(liveMotionFrame.terrainProfile ?? "terrain"), reward \(formatted(totalReward)), upright \(formatted(uprightness))",
                    systemImage: "brain.head.profile"
                ),
                WorkerFrameField(
                    id: "impulse",
                    name: "impulse_vector",
                    value: formattedVector(liveMotionFrame.impulseVector),
                    detail: "desired velocity \(formattedVector(liveMotionFrame.desiredVelocity))",
                    systemImage: "bolt"
                )
            ]
        }
        return [
            WorkerFrameField(
                id: "root",
                name: "root_position_local",
                value: runSnapshot.state == "running" ? "streaming" : "mock-ready",
                detail: "Character-local pelvis position, normalized by 4m",
                systemImage: "location"
            ),
            WorkerFrameField(
                id: "basis",
                name: "pelvis_orientation_basis",
                value: "\(Int(canonicalBipedStatus.trainingDOFCount)) dof",
                detail: "Forward/up basis for the canonical humanoid frame",
                systemImage: "move.3d"
            ),
            WorkerFrameField(
                id: "contacts",
                name: "foot_contact_states",
                value: terrain.profile.title,
                detail: "Left/right support state with terrain profile preview",
                systemImage: "shoeprints.fill"
            ),
            WorkerFrameField(
                id: "terrain",
                name: "terrain_height_samples_local",
                value: terrain.profile.title,
                detail: "Outdoor slope \(formatted(terrain.slope)), rough \(formatted(terrain.roughness)), steps \(formatted(terrain.obstacleDensity))",
                systemImage: "mountain.2"
            ),
            WorkerFrameField(
                id: "impulse",
                name: "recent_external_impulse_local",
                value: randomization.enabled ? "\(Int(randomization.impulseInterval))s" : "off",
                detail: "Impulse conditioning for recovery and impact reactions",
                systemImage: "bolt"
            )
        ]
    }

    var controlCurriculumStatus: [ControlCurriculumStatus] {
        [
            ControlCurriculumStatus(
                id: "speed",
                title: "Velocity Input",
                value: "\(curriculum.controlSpeed.title) \(formatted(curriculum.commandedSpeed)) m/s",
                detail: "Desired velocity conditioning for locomotion rollouts.",
                systemImage: "arrow.up.forward.circle"
            ),
            ControlCurriculumStatus(
                id: "crouch",
                title: "Crouch Axis",
                value: formatted(curriculum.crouchAmount),
                detail: "Analog crouch intensity for stance and support recovery.",
                systemImage: "figure.strengthtraining.traditional"
            ),
            ControlCurriculumStatus(
                id: "recovery",
                title: "Recovery",
                value: formatted(curriculum.recoveryBias),
                detail: curriculum.allowGetUpRecovery ? "Get-up recovery enabled" : "Get-up recovery disabled",
                systemImage: "arrow.trianglehead.2.clockwise.rotate.90"
            ),
            ControlCurriculumStatus(
                id: "buttons",
                title: "Motion Flags",
                value: buttonSummary,
                detail: "Lateral/reverse command flags exposed to the curriculum surface.",
                systemImage: "switch.2"
            )
        ]
    }

    var timelineMarkers: [TimelineMarker] {
        if !runSnapshot.timelineMarkers.isEmpty {
            return runSnapshot.timelineMarkers
        }
        return [
            TimelineMarker(step: 0, label: "Balance", progress: 0.05),
            TimelineMarker(step: 8_192, label: "Terrain", progress: 0.30),
            TimelineMarker(step: 24_576, label: "Crouch", progress: 0.50),
            TimelineMarker(step: 49_152, label: "Recover", progress: 0.78),
            TimelineMarker(step: 65_536, label: "Export", progress: 0.95)
        ]
    }

    var visualizerSnapshot: VisualizerSnapshot {
        VisualizerSnapshot(
            mode: selectedMode,
            terrain: terrain.profile,
            progress: selectedTimelineProgress,
            rewardBalance: reward.uprightBalance,
            randomizationEnabled: randomization.enabled,
            impulseFlash: workerState == .starting ? 1.0 : 0.0,
            commandedSpeed: curriculum.commandedSpeed,
            crouchAmount: curriculum.crouchAmount,
            recoveryBias: curriculum.recoveryBias,
            liveFrame: liveMotionFrame,
            performanceSettings: performanceSettings,
            frameIdentity: liveFrameSnapshot?.identity,
            frameIsStale: performanceSummary.frameIsStale
        )
    }

    func startFrameStream(runDirectory: URL? = nil) {
        do {
            let repoRoot = try locateRepositoryRoot()
            frameStreamService.stop()
            if runDirectory == nil {
                stopFrameFilePolling()
                performanceSettings.frameSource = .tcpDemo
                performanceSummary.frameSource = .tcpDemo
                runSnapshot = WorkerRunSnapshot(runDirectory: nil)
                workerState = .idle
                stopStatusPolling()
            } else if let runDirectory {
                runSnapshot.runDirectory = runDirectory
                performanceSettings.frameSource = .latestFile
                performanceSummary.frameSource = .latestFile
                liveFrameFileService.reset()
                startFrameFilePolling(runDirectory: runDirectory)
                frameStreamStatus = "Reading latest_frame.json directly from the active run."
                return
            }
            try frameStreamService.start(
                repoRoot: repoRoot,
                runDirectory: runDirectory,
                onFrame: { [weak self] frame in
                    self?.liveMotionFrame = frame
                    self?.selectedTimelineProgress = Double(frame.timestep % 240) / 240.0
                    let source = runDirectory == nil ? "demo" : "run"
                    self?.frameStreamStatus = "Streaming \(source) \(frame.bodyTransforms.count) bodies at \(String(format: "%.2fs", frame.simulationTime))"
                },
                onStatus: { [weak self] status in
                    self?.frameStreamStatus = status
                }
            )
        } catch {
            frameStreamStatus = "Frame stream unavailable: \(error.localizedDescription)"
        }
    }

    func attachLatestRun(fallbackToDemo: Bool = false) {
        do {
            let repoRoot = try locateRepositoryRoot()
            let latestRun = repoRoot.appendingPathComponent("runs/neural_biped/latest")
            let latestFrame = latestRun.appendingPathComponent("frames/latest_frame.json")
            guard FileManager.default.fileExists(atPath: latestRun.path) else {
                if fallbackToDemo {
                    statusLine = "No latest training run found. Showing the local MuJoCo visualizer demo."
                    startFrameStream()
                } else {
                    statusLine = "No latest training run exists at \(latestRun.path)."
                }
                return
            }

            runSnapshot.runDirectory = latestRun
            workerState = .idle
            statusLine = "Attaching latest run status.json and latest_frame.json..."
            Task { await refreshStatusFromFile() }
            startStatusPolling()

            guard FileManager.default.fileExists(atPath: latestFrame.path) else {
                if fallbackToDemo {
                    statusLine = "Latest run has no frame yet. Showing the local MuJoCo visualizer demo."
                    startFrameStream()
                } else {
                    statusLine = "Latest run exists, but no visualizer frame has been emitted yet."
                }
                return
            }

            startFrameStream(runDirectory: latestRun)
            statusLine = "Attached workbench to latest run status.json and latest_frame.json."
        } catch {
            if fallbackToDemo {
                statusLine = "Could not attach latest run. Showing demo stream: \(error.localizedDescription)"
                startFrameStream()
            } else {
                statusLine = "Could not attach latest run: \(error.localizedDescription)"
            }
        }
    }

    func refreshCanonicalBipedStatus() {
        statusLine = "Refreshing canonical biped manifest..."
        do {
            let repoRoot = try locateRepositoryRoot()
            let url = repoRoot.appendingPathComponent("tools/evo_motion_trainer/canonical_biped/canonical_human_biped_v2.json")
            let status = try Self.loadCanonicalBipedStatus(from: url)
            canonicalBipedStatus = status
            if !canonicalBipedStatus.isFullHumanoidReady {
                explicitReadyForFullRun = false
            }
            statusLine = canonicalBipedStatus.isFullHumanoidReady
                ? "Canonical full humanoid manifest ready."
                : canonicalBipedStatus.statusTitle
            AppTelemetry.performance.debug("canonical biped manifest refreshed")
        } catch {
            canonicalBipedStatus = CanonicalBipedStatus(loadError: error.localizedDescription)
            explicitReadyForFullRun = false
            statusLine = "Canonical biped manifest failed: \(error.localizedDescription)"
            AppTelemetry.performance.error("canonical biped manifest failed: \(error.localizedDescription, privacy: .public)")
        }
    }

    func setVisualizerMode(_ mode: VisualizerMode) {
        performanceSettings.apply(mode: mode)
        performanceSummary.frameSource = performanceSettings.frameSource
        AppTelemetry.viewport.info("designer selected \(mode.rawValue, privacy: .public) mode")
    }

    func setHardwarePreset(_ presetID: String) {
        switch presetID {
        case "m5_balanced":
            hardwareProfile = .m5Balanced()
        case "portable":
            hardwareProfile = TrainingHardwareProfileSettings()
        default:
            hardwareProfile = .m5Throughput()
        }
        applyHardwareProfileToWorkbench()
        statusLine = "\(hardwareProfile.title) selected: \(hardwareProfile.recommendedRolloutSteps) rollout, \(hardwareProfile.recommendedMinibatchSize) minibatch, \(hardwareProfile.recommendedRolloutEnvInstances) live envs."
    }

    func startWorker() {
        guard fullHumanoidReady else {
            statusLine = "Full humanoid readiness is incomplete. Resolve blocked checks before preparing a run."
            explicitReadyForFullRun = false
            return
        }
        guard explicitReadyForFullRun else {
            statusLine = "Confirm the explicit full-humanoid ready state before Start Training is available."
            return
        }

        preparedTrainingSummary = [
            "mode=\(selectedMode.rawValue)",
            "profile=\(selectedProfile.rawValue)",
            "continue=\(selectedProfile == .movementV2Stability || selectedProfile == .resume ? "latest_best_stage_eval_or_survival" : "fresh")",
            "hash=\(canonicalBipedStatus.configHash)",
            "speed=\(curriculum.controlSpeed.rawValue):\(formatted(curriculum.commandedSpeed))mps",
            "terrain=\(terrain.profile.rawValue):slope\(formatted(terrain.slope)):rough\(formatted(terrain.roughness))",
            "crouch=\(formatted(curriculum.crouchAmount))",
            "recovery=\(formatted(curriculum.recoveryBias))",
            "lr=\(formatted(hyperparameters.learningRate))",
            "clip=\(formatted(hyperparameters.clipEpsilon))",
            "entropy=\(formatted(hyperparameters.entropyBonus))",
            "hardware=\(movementProfileSelected ? hardwareProfile.presetID : "manual")",
            "rollout=\(effectiveRolloutSteps)",
            "batch=\(effectiveMinibatchSize)",
            "policyMode=\(movementProfileSelected ? hardwareProfile.rolloutPolicyMode : "auto")",
            "envs=\(movementProfileSelected ? hardwareProfile.recommendedRolloutEnvInstances : 1)",
            "targetEnvs=\(movementProfileSelected ? hardwareProfile.recommendedParallelEnvs : 1)"
        ].joined(separator: " ")

        do {
            workerState = .starting
            let settings = WorkbenchRunSettings(
                mode: selectedMode,
                profile: selectedProfile,
                body: body,
                pd: pd,
                terrain: terrain,
                reward: reward,
                curriculum: curriculum,
                randomization: randomization,
                hyperparameters: hyperparameters,
                hardwareProfile: hardwareProfile,
                canonicalConfigHash: canonicalBipedStatus.configHash
            )
            let result = try workerService.start(
                request: WorkerLaunchRequest(mode: selectedMode, profile: selectedProfile),
                settings: settings
            )
            runSnapshot.runDirectory = result.runDirectory
            runSnapshot.pid = result.pid
            runSnapshot.state = "running"
            workerState = .running(pid: result.pid)
            statusLine = "Detached \(selectedProfile.title.lowercased()) run launched. \(result.message)"
            startFrameStream(runDirectory: result.runDirectory)
            refreshStatus()
            startStatusPolling()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func pauseWorker() {
        do {
            let result = try workerService.pause(runDirectory: runSnapshot.runDirectory, pid: runSnapshot.pid)
            runSnapshot.state = "paused"
            workerState = .running(pid: runSnapshot.pid)
            statusLine = result.message
            stopStatusPolling()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func resumeWorker() {
        if runSnapshot.pid != nil {
            do {
                let result = try workerService.resume(runDirectory: runSnapshot.runDirectory, pid: runSnapshot.pid)
                runSnapshot.state = "running"
                workerState = .running(pid: runSnapshot.pid)
                statusLine = result.message
                startStatusPolling()
            } catch {
                workerState = .failed(error.localizedDescription)
                statusLine = error.localizedDescription
            }
        } else {
            selectedProfile = .movementV2Stability
            startWorker()
        }
    }

    func stopWorker() {
        do {
            let result = try workerService.stop(runDirectory: runSnapshot.runDirectory, pid: runSnapshot.pid)
            workerState = .stopped(exitCode: nil)
            runSnapshot.state = "stopping"
            statusLine = result.message
            stopStatusPolling()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func refreshStatus() {
        Task {
            await refreshStatusFromFile()
        }
    }

    func runStatusDiagnostic() {
        do {
            let report = try workerService.status(runDirectory: runSnapshot.runDirectory)
            applyStatusReport(report)
            statusLine = "Manual train-status diagnostic completed."
        } catch {
            AppTelemetry.workerCommand.error("train-status diagnostic failed: \(error.localizedDescription, privacy: .public)")
            statusLine = "Manual train-status diagnostic failed: \(error.localizedDescription)"
        }
    }

    func exportPolicy() {
        do {
            let result = try workerService.run(profile: .export, runDirectory: runSnapshot.runDirectory)
            statusLine = result.message
            runSnapshot.exportBundleURL = result.runDirectory
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func validateExportBundle() {
        do {
            let result = try workerService.validateExport(
                bundleURL: runSnapshot.exportBundleURL,
                checkpointURL: runSnapshot.checkpoints.first(where: { $0.name == "best" })?.url ??
                    runSnapshot.checkpoints.first(where: { $0.name == "latest" })?.url
            )
            statusLine = result.message
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func injectImpulse() {
        guard runSnapshot.runDirectory != nil else {
            statusLine = "Start a run before sending an impulse command."
            return
        }
        do {
            let magnitude = max(1.0, randomization.impulseInterval * 4.0)
            let result = try workerService.injectImpulse(runDirectory: runSnapshot.runDirectory, magnitude: magnitude)
            statusLine = result.message
            refreshStatus()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func resetEpisode() {
        guard runSnapshot.runDirectory != nil else {
            statusLine = "Start a run before sending a reset command."
            return
        }
        do {
            let result = try workerService.resetEpisode(runDirectory: runSnapshot.runDirectory)
            selectedTimelineProgress = 0.0
            statusLine = result.message
            refreshStatus()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func saveCheckpoint() {
        guard runSnapshot.runDirectory != nil else {
            statusLine = "Start a run before requesting a checkpoint."
            return
        }
        do {
            let result = try workerService.saveCheckpoint(runDirectory: runSnapshot.runDirectory)
            statusLine = result.message
            refreshStatus()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func applyRewardSettings() {
        guard runSnapshot.runDirectory != nil else {
            statusLine = "Start a run before applying live reward edits."
            return
        }
        do {
            let result = try workerService.applyRewardSettings(runDirectory: runSnapshot.runDirectory, reward: reward)
            statusLine = result.message
            refreshStatus()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func capturePerformanceProfile() {
        guard !profilerIsCapturing else { return }
        profilerIsCapturing = true
        profilerStatus = "Capturing app profile..."
        let runDirectory = runSnapshot.runDirectory ?? latestRunDirectory()
        let hardwareProfile = hardwareProfile
        let workerService = workerService
        Task { [weak self] in
            guard let self else { return }
            do {
                let report = try await Task.detached(priority: .utility) {
                    try workerService.captureProfile(
                        runDirectory: runDirectory,
                        hardwareProfile: hardwareProfile,
                        includeBenchmark: true
                    )
                }.value
                profilerReport = report
                profilerStatus = report.performanceLock.summary
                statusLine = "Captured app profile: \(report.reportPath ?? "latest_app_profile.json")"
            } catch {
                profilerStatus = "Profile failed: \(error.localizedDescription)"
                statusLine = profilerStatus
            }
            profilerIsCapturing = false
        }
    }

    func labelEpisode(_ label: String) {
        guard runSnapshot.runDirectory != nil else {
            statusLine = "Start a run before labeling a correction case."
            return
        }
        do {
            let result = try workerService.labelRun(
                runDirectory: runSnapshot.runDirectory,
                label: label,
                note: "workbench_correction_label"
            )
            statusLine = result.message
            refreshStatus()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func promoteCheckpoint() {
        do {
            let result = try workerService.promoteLatestCheckpoint(runDirectory: runSnapshot.runDirectory)
            statusLine = result.message
            refreshStatus()
        } catch {
            workerState = .failed(error.localizedDescription)
            statusLine = error.localizedDescription
        }
    }

    func openBundleFolder() {
        guard let url = runSnapshot.exportBundleURL ?? runSnapshot.runDirectory else {
            statusLine = "No run folder is available yet."
            return
        }
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    private func formatted(_ value: Double) -> String {
        String(format: "%.3g", value)
    }

    private func formattedVector(_ values: [Double]) -> String {
        guard !values.isEmpty else { return "[]" }
        return "[" + values.prefix(3).map { formatted($0) }.joined(separator: ", ") + "]"
    }

    private var buttonSummary: String {
        let buttons = [
            curriculum.allowLateral ? "lateral" : nil,
            curriculum.allowReverse ? "reverse" : nil
        ]
        .compactMap { $0 }
        return buttons.isEmpty ? "none" : buttons.joined(separator: " / ")
    }

    private func startStatusPolling() {
        statusPollingTask?.cancel()
        statusPollingTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refreshStatusFromFile()
                try? await Task.sleep(nanoseconds: 2_500_000_000)
            }
        }
    }

    private func stopStatusPolling() {
        statusPollingTask?.cancel()
        statusPollingTask = nil
    }

    private func startFrameFilePolling(runDirectory: URL) {
        framePollingTask?.cancel()
        framePollingTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refreshLatestFrameFromFile(runDirectory: runDirectory)
                let delay = self?.nextFramePollDelayNanoseconds ?? 1_000_000_000
                try? await Task.sleep(nanoseconds: delay)
            }
        }
    }

    private func stopFrameFilePolling() {
        framePollingTask?.cancel()
        framePollingTask = nil
    }

    private func startLatestRunWatch() {
        latestRunWatchTask?.cancel()
        latestRunWatchTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.autoAttachLiveLatestRunIfNeeded()
                try? await Task.sleep(nanoseconds: 5_000_000_000)
            }
        }
    }

    private func autoAttachLiveLatestRunIfNeeded() async {
        guard let latestRun = latestRunDirectory() else { return }
        do {
            let result = try await runStatusFileService.load(runDirectory: latestRun)
            let latestState = result.snapshot.state ?? "unknown"
            guard latestState == "running" || latestState == "initializing" else { return }

            let currentPath = runSnapshot.runDirectory.map { canonicalPath($0) }
            let latestPath = canonicalPath(URL(fileURLWithPath: result.snapshot.runDirectory))
            let latestSymlinkPath = canonicalPath(latestRun)
            guard currentPath != latestPath && currentPath != latestSymlinkPath else {
                if statusPollingTask == nil {
                    startStatusPolling()
                }
                if framePollingTask == nil || !isRunActivelyProducingFrames {
                    startFrameStream(runDirectory: latestRun)
                }
                return
            }

            AppTelemetry.runStatus.info("auto-attaching live latest run \(latestPath, privacy: .public)")
            attachLatestRun()
        } catch {
            AppTelemetry.runStatus.debug("latest run watch skipped: \(error.localizedDescription, privacy: .public)")
        }
    }

    private func refreshStatusFromFile() async {
        guard !statusRefreshInFlight else { return }
        guard let runDirectory = runSnapshot.runDirectory ?? latestRunDirectory() else {
            var nextPerformance = performanceSummary
            nextPerformance.statusIsStale = true
            applyPerformanceSummary(nextPerformance)
            return
        }

        statusRefreshInFlight = true
        defer { statusRefreshInFlight = false }

        do {
            let result = try await runStatusFileService.load(runDirectory: runDirectory)
            applyStatusSnapshot(
                result.snapshot,
                metricDeviceFallback: result.metricDeviceFallback,
                exitCodeFallback: result.exitCodeFallback,
                processRunning: result.processRunning,
                statusAgeSeconds: result.ageSeconds
            )
            var nextPerformance = performanceSummary
            nextPerformance.statusAgeSeconds = displayAge(result.ageSeconds)
            nextPerformance.statusPollDurationMS = displayDuration(result.durationMS)
            nextPerformance.statusIsStale = result.ageSeconds > 10.0
            nextPerformance.pollBackend = "status.json"
            applyPerformanceSummary(nextPerformance)
            AppTelemetry.runStatus.debug("status poll \(result.durationMS, privacy: .public)ms age \(result.ageSeconds, privacy: .public)s")
        } catch {
            var nextPerformance = performanceSummary
            nextPerformance.statusIsStale = true
            applyPerformanceSummary(nextPerformance)
            setStatusLine("Run status file unavailable: \(error.localizedDescription)")
            AppTelemetry.runStatus.error("status poll failed: \(error.localizedDescription, privacy: .public)")
        }
    }

    private func refreshLatestFrameFromFile(runDirectory: URL) async {
        guard !frameRefreshInFlight else { return }
        frameRefreshInFlight = true
        defer { frameRefreshInFlight = false }

        do {
            let result = try await liveFrameFileService.loadLatestFrame(runDirectory: runDirectory)
            let frameIsStale = (result.ageSeconds ?? .infinity) > 5.0
            var nextPerformance = performanceSummary
            nextPerformance.frameDecodeDurationMS = displayDuration(result.durationMS)
            nextPerformance.frameAgeSeconds = displayAge(result.ageSeconds)
            nextPerformance.frameSource = .latestFile
            nextPerformance.frameIsStale = frameIsStale

            if result.missing {
                applyPerformanceSummary(nextPerformance)
                setFrameStreamStatus("Waiting for frames/latest_frame.json.")
                return
            }

            if let snapshot = result.snapshot {
                liveFrameSnapshot = snapshot
                liveMotionFrame = snapshot.frame
                selectedTimelineProgress = Double(snapshot.frame.timestep % 240) / 240.0
                setFrameStreamStatus("Latest file \(snapshot.frame.bodyTransforms.count) bodies at \(String(format: "%.2fs", snapshot.frame.simulationTime))")
            } else if let age = result.ageSeconds {
                let ageBucket = frameAgeStatusBucket(age, isStale: frameIsStale)
                if ageBucket != lastFrameStatusAgeBucket || frameIsStale != lastFrameStaleState {
                    lastFrameStatusAgeBucket = ageBucket
                    setFrameStreamStatus("Latest frame file unchanged, age \(formattedAge(age)).")
                }
            }

            let staleStateChanged = frameIsStale != lastFrameStaleState
            if frameIsStale != lastFrameStaleState {
                lastFrameStaleState = frameIsStale
                let state = frameIsStale ? "stale" : "recovered"
                AppTelemetry.frameSource.info("frame stream \(state, privacy: .public)")
            }
            applyPerformanceSummary(nextPerformance)
            if result.changed || staleStateChanged {
                AppTelemetry.frameSource.debug("frame poll \(result.durationMS, privacy: .public)ms age \(result.ageSeconds ?? -1, privacy: .public)s changed \(result.changed, privacy: .public)")
            }
        } catch {
            var nextPerformance = performanceSummary
            nextPerformance.frameIsStale = true
            applyPerformanceSummary(nextPerformance)
            setFrameStreamStatus("Frame file read failed: \(error.localizedDescription)")
            AppTelemetry.frameSource.error("frame file read failed: \(error.localizedDescription, privacy: .public)")
        }
    }

    private var isRunActivelyProducingFrames: Bool {
        runSnapshot.state == "running" || runSnapshot.state == "initializing"
    }

    private var isRunTerminal: Bool {
        runSnapshot.state == "completed" ||
            runSnapshot.state == "stopped" ||
            runSnapshot.state == "failed" ||
            runSnapshot.state == "missing"
    }

    private var nextFramePollDelayNanoseconds: UInt64 {
        if isRunActivelyProducingFrames {
            let fps = max(1, performanceSettings.targetFPS)
            return activeFramePollNanoseconds / UInt64(fps)
        }
        return isRunTerminal ? terminalFramePollNanoseconds : activeFramePollNanoseconds
    }

    private func applyPerformanceSummary(_ next: AppPerformanceSummary) {
        guard performanceSummary != next else { return }
        performanceSummary = next
    }

    private func setFrameStreamStatus(_ next: String) {
        guard frameStreamStatus != next else { return }
        frameStreamStatus = next
    }

    private func setStatusLine(_ next: String) {
        guard statusLine != next else { return }
        statusLine = next
    }

    private func applyHardwareProfileToWorkbench() {
        guard movementProfileSelected else { return }
        hyperparameters.rolloutCount = Double(hardwareProfile.recommendedRolloutSteps)
        hyperparameters.batchSize = Double(hardwareProfile.recommendedMinibatchSize)
    }

    private func displayAge(_ value: Double?) -> Double? {
        guard let value else { return nil }
        return value.rounded(.down)
    }

    private func displayDuration(_ value: Double?) -> Double? {
        guard let value else { return nil }
        return (value * 10.0).rounded() / 10.0
    }

    private func frameAgeStatusBucket(_ age: Double, isStale: Bool) -> Int {
        let bucketSize = isStale ? 30.0 : 1.0
        return Int((age / bucketSize).rounded(.down))
    }

    private func formattedAge(_ seconds: Double) -> String {
        let wholeSeconds = max(0, Int(seconds.rounded(.down)))
        guard wholeSeconds >= 60 else { return "\(wholeSeconds)s" }
        let minutes = wholeSeconds / 60
        let remainder = wholeSeconds % 60
        guard minutes >= 60 else { return "\(minutes)m \(remainder)s" }
        let hours = minutes / 60
        return "\(hours)h \(minutes % 60)m"
    }

    private func applyStatusSnapshot(
        _ snapshot: RunStatusSnapshot,
        metricDeviceFallback: String? = nil,
        exitCodeFallback: Int32? = nil,
        processRunning: Bool? = nil,
        statusAgeSeconds: Double? = nil
    ) {
        let runDirectory = URL(fileURLWithPath: snapshot.runDirectory)
        runSnapshot.runDirectory = runDirectory
        let reportedState = snapshot.state ?? "unknown"
        let resolvedState: String
        let fallbackExitCode = exitCodeFallback ?? snapshot.exitCode
        if let fallbackExitCode, ["running", "initializing", "importing_torch_mps", "importing_worker", "unknown"].contains(reportedState) {
            resolvedState = fallbackExitCode == 0 ? "completed" : "failed"
        } else if processRunning == false,
                  ["running", "initializing", "importing_torch_mps", "importing_worker"].contains(reportedState),
                  (statusAgeSeconds ?? 0.0) > 1.0 {
            resolvedState = "failed"
        } else {
            resolvedState = reportedState
        }
        runSnapshot.state = (runSnapshot.state == "paused" && resolvedState == "running") ? "paused" : resolvedState
        runSnapshot.pid = processRunning == false ? nil : (snapshot.pid ?? runSnapshot.pid)
        if let fallbackExitCode, runSnapshot.state == "completed" || runSnapshot.state == "failed" || runSnapshot.state == "stopped" {
            runSnapshot.exitCode = fallbackExitCode
        }
        runSnapshot.exportBundleURL = snapshot.exportBundle.map { statusURL(path: $0, runDirectory: runDirectory) }
        runSnapshot.checkpoints = makeCheckpointRecords(snapshot: snapshot)
        runSnapshot.metrics = makeMetricSamples(snapshot: snapshot, deviceFallback: metricDeviceFallback)
        runSnapshot.latestMetricStep = snapshot.latestMetric?.globalStep.map { Int($0) } ??
            snapshot.globalStep.map { Int($0) }
        runSnapshot.latestMetricTime = snapshot.latestMetric?.time ?? snapshot.updatedAt
        if let progress = snapshot.progress {
            selectedTimelineProgress = min(1.0, max(0.0, progress))
        } else if let step = runSnapshot.latestMetricStep {
            selectedTimelineProgress = min(1.0, Double(step % 16_384) / 16_384.0)
        }

        switch runSnapshot.state {
        case "running", "initializing", "paused":
            workerState = .running(pid: runSnapshot.pid)
        case "completed", "stopped":
            runSnapshot.pid = nil
            workerState = .stopped(exitCode: runSnapshot.exitCode)
            stopStatusPolling()
        case "failed":
            runSnapshot.pid = nil
            workerState = .failed("Training run failed with exit code \(runSnapshot.exitCode.map(String.init) ?? "unknown").")
            stopStatusPolling()
        default:
            break
        }

        statusLine = "Run status: \(snapshot.checkpointCount ?? runSnapshot.checkpoints.count) checkpoints, latest step \(runSnapshot.latestMetricStep.map(String.init) ?? "none")."
    }

    private func applyStatusReport(_ report: WorkerRunStatusReport) {
        let runDirectory = URL(fileURLWithPath: report.runDirectory)
        runSnapshot.runDirectory = runDirectory
        let reportedState = report.state ?? report.status?.state ?? (report.exists ? "running" : "missing")
        runSnapshot.state = (runSnapshot.state == "paused" && reportedState == "running") ? "paused" : reportedState
        runSnapshot.pid = report.pid ?? runSnapshot.pid
        runSnapshot.exitCode = report.exitCode
        runSnapshot.exportBundleURL = report.exportBundle.map { statusURL(path: $0, runDirectory: runDirectory) }
        runSnapshot.checkpoints = makeCheckpointRecords(report: report)
        runSnapshot.metrics = makeMetricSamples(report: report)
        let metric = latestMetric(from: report)
        runSnapshot.latestMetricStep = metric?.globalStep.map { Int($0) } ??
            report.status?.globalStep.map { Int($0) }
        runSnapshot.latestMetricTime = metric?.time ?? report.status?.updatedAt
        if let step = runSnapshot.latestMetricStep {
            selectedTimelineProgress = min(1.0, Double(step % 16_384) / 16_384.0)
        }
        switch runSnapshot.state {
        case "running", "initializing":
            workerState = .running(pid: runSnapshot.pid)
        case "paused":
            workerState = .running(pid: runSnapshot.pid)
        case "completed", "stopped":
            runSnapshot.pid = nil
            workerState = .stopped(exitCode: runSnapshot.exitCode)
            stopStatusPolling()
        case "failed":
            runSnapshot.pid = nil
            workerState = .failed("Training run failed with exit code \(runSnapshot.exitCode.map(String.init) ?? "unknown").")
            stopStatusPolling()
        case "missing":
            workerState = .idle
        default:
            break
        }
        statusLine = "Run status: \(report.checkpointCount) checkpoints, latest step \(runSnapshot.latestMetricStep.map(String.init) ?? "none")."
    }

    private func makeMetricSamples(snapshot: RunStatusSnapshot, deviceFallback: String? = nil) -> [MetricSample] {
        guard let metric = snapshot.latestMetric else {
            return [
                MetricSample(name: "Run State", value: snapshot.state ?? "unknown", trend: snapshot.runDirectory, systemImage: "folder")
            ]
        }
        let device = metric.device ?? deviceFallback ?? "unknown"
        return [
            MetricSample(name: "Global Step", value: metric.globalStep.map { "\(Int($0))" } ?? "n/a", trend: snapshot.updatedAt ?? "latest status", systemImage: "number"),
            MetricSample(name: "Return", value: metric.episodeReturnMean.map(formatted) ?? "n/a", trend: "best \(metric.bestEpisodeReturnMean.map(formatted) ?? "n/a")", systemImage: "chart.line.uptrend.xyaxis"),
            MetricSample(name: "Policy Loss", value: metric.policyLoss.map(formatted) ?? "n/a", trend: "value \(metric.valueLoss.map(formatted) ?? "n/a")", systemImage: "waveform.path.ecg"),
            MetricSample(name: "Device", value: device, trend: "\(snapshot.checkpointCount ?? 0) checkpoints", systemImage: "cpu")
        ]
    }

    private func makeMetricSamples(report: WorkerRunStatusReport) -> [MetricSample] {
        guard let metric = latestMetric(from: report) else {
            return [
                MetricSample(name: "Run State", value: report.state ?? report.status?.state ?? (report.exists ? "exists" : "missing"), trend: report.runDirectory, systemImage: "folder")
            ]
        }
        return [
            MetricSample(name: "Global Step", value: metric.globalStep.map { "\(Int($0))" } ?? "n/a", trend: metric.time ?? "latest metric", systemImage: "number"),
            MetricSample(name: "Return", value: metric.episodeReturnMean.map(formatted) ?? "n/a", trend: "best \(metric.bestEpisodeReturnMean.map(formatted) ?? "n/a")", systemImage: "chart.line.uptrend.xyaxis"),
            MetricSample(name: "Policy Loss", value: metric.policyLoss.map(formatted) ?? "n/a", trend: "value \(metric.valueLoss.map(formatted) ?? "n/a")", systemImage: "waveform.path.ecg"),
            MetricSample(name: "Device", value: metric.device ?? "unknown", trend: "\(report.checkpointCount) checkpoints", systemImage: "cpu")
        ]
    }

    private func latestMetric(from report: WorkerRunStatusReport) -> WorkerRunStatusReport.Metric? {
        report.latestMetric ?? report.status?.latestMetric
    }

    private func makeCheckpointRecords(report: WorkerRunStatusReport) -> [CheckpointRecord] {
        var records: [CheckpointRecord] = []
        let runDirectory = URL(fileURLWithPath: report.runDirectory)
        if let latest = report.latestCheckpoint {
            records.append(CheckpointRecord(name: "latest", url: statusURL(path: latest, runDirectory: runDirectory), detail: "latest checkpoint"))
        }
        if let best = report.bestCheckpoint {
            records.append(CheckpointRecord(name: "best", url: statusURL(path: best, runDirectory: runDirectory), detail: "export preference"))
        }
        return records
    }

    private func makeCheckpointRecords(snapshot: RunStatusSnapshot) -> [CheckpointRecord] {
        var records: [CheckpointRecord] = []
        let runDirectory = URL(fileURLWithPath: snapshot.runDirectory)
        if let latest = snapshot.latestCheckpoint {
            records.append(CheckpointRecord(name: "latest", url: statusURL(path: latest, runDirectory: runDirectory), detail: "latest checkpoint"))
        }
        if let best = snapshot.bestCheckpoint {
            records.append(CheckpointRecord(name: "best", url: statusURL(path: best, runDirectory: runDirectory), detail: "export preference"))
        }
        return records
    }

    private func statusURL(path: String, runDirectory: URL) -> URL {
        if path.hasPrefix("/") {
            return URL(fileURLWithPath: path)
        }
        if let repoRoot = try? locateRepositoryRoot() {
            return repoRoot.appendingPathComponent(path)
        }
        return runDirectory.appendingPathComponent(path)
    }

    private func latestRunDirectory() -> URL? {
        guard let repoRoot = try? locateRepositoryRoot() else { return nil }
        let url = repoRoot.appendingPathComponent("runs/neural_biped/latest")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    private func canonicalPath(_ url: URL) -> String {
        url.resolvingSymlinksInPath().standardizedFileURL.path
    }

    nonisolated private static func loadCanonicalBipedStatus(from url: URL) throws -> CanonicalBipedStatus {
        let data = try Data(contentsOf: url)
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return CanonicalBipedStatus(fileURL: url, exists: true, loadError: "invalid JSON")
        }

        let hashes = object["hashes"] as? [String: Any] ?? [:]
        let manifest = object["training_manifest"] as? [String: Any] ?? [:]
        let joints = object["joints"] as? [[String: Any]] ?? []
        let segments = object["segments"] as? [[String: Any]] ?? []
        let legacyControlMap = object["policy_control_map"] as? [[String: Any]] ?? []
        let fullControlMap = object["full_policy_control_map"] as? [[String: Any]] ?? []

        return CanonicalBipedStatus(
            fileURL: url,
            exists: true,
            skeletonID: stringValue(object["skeleton_id"]),
            assetURI: stringValue(object["asset_uri"]),
            configHash: stringValue(hashes["training_manifest_hash"]),
            assetHash: stringValue(hashes["asset_hash"]),
            skeletonHash: stringValue(hashes["skeleton_hash"]),
            physicsHash: stringValue(hashes["physics_hash"]),
            jointCount: intValue(manifest["joint_count"], fallback: joints.count),
            segmentCount: intValue(manifest["segment_count"], fallback: segments.count),
            trainingDOFCount: intValue(manifest["training_dof_count"], fallback: 0),
            controlMapCount: fullControlMap.isEmpty ? legacyControlMap.count : fullControlMap.count
        )
    }

    nonisolated private static func stringValue(_ value: Any?) -> String {
        if let string = value as? String {
            return string
        }
        return "unavailable"
    }

    nonisolated private static func intValue(_ value: Any?, fallback: Int) -> Int {
        if let int = value as? Int {
            return int
        }
        if let double = value as? Double {
            return Int(double)
        }
        return fallback
    }

    private func locateRepositoryRoot() throws -> URL {
        let fileManager = FileManager.default
        let markers = [
            "tools/evo_motion_trainer/canonical_biped/canonical_human_biped_v2.json",
            "tools/evo_motion_trainer/macos/project.yml"
        ]

        if let argRoot = Self.argumentValue(after: "--repo-root") {
            let url = URL(fileURLWithPath: argRoot)
            let matches = markers.allSatisfy { marker in
                fileManager.fileExists(atPath: url.appendingPathComponent(marker).path)
            }
            if matches { return url }
        }

        if let resourceRoot = Bundle.main.resourceURL {
            let matches = markers.allSatisfy { marker in
                fileManager.fileExists(atPath: resourceRoot.appendingPathComponent(marker).path)
            }
            if matches { return resourceRoot }
        }

        let candidates = [
            URL(fileURLWithPath: fileManager.currentDirectoryPath),
            URL(fileURLWithPath: #filePath),
            Bundle.main.resourceURL,
            Bundle.main.bundleURL,
            Bundle.main.bundleURL.deletingLastPathComponent()
        ].compactMap { $0 }

        for startURL in candidates {
            var current = startURL
            while current.path != "/" {
                let matches = markers.allSatisfy { marker in
                    fileManager.fileExists(atPath: current.appendingPathComponent(marker).path)
                }
                if matches { return current }
                current.deleteLastPathComponent()
            }
        }

        if let envRoot = ProcessInfo.processInfo.environment["EVO_MOTION_REPO_ROOT"] {
            let url = URL(fileURLWithPath: envRoot)
            let matches = markers.allSatisfy { marker in
                fileManager.fileExists(atPath: url.appendingPathComponent(marker).path)
            }
            if matches { return url }
        }

        throw WorkerProcessError.repositoryRootNotFound
    }

    nonisolated private static func argumentValue(after flag: String) -> String? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: flag) else { return nil }
        let valueIndex = arguments.index(after: index)
        return valueIndex < arguments.endIndex ? arguments[valueIndex] : nil
    }

    nonisolated private static func hasArgument(_ flag: String) -> Bool {
        ProcessInfo.processInfo.arguments.contains(flag)
    }
}

private extension WorkerRunSnapshot {
    var bestCheckpointName: String {
        checkpoints.first?.name ?? "none"
    }
}
