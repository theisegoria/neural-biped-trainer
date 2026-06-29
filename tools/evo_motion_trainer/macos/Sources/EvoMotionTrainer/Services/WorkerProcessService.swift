import Foundation
import Network

protocol WorkerProcessServicing: Sendable {
    func start(
        request: WorkerLaunchRequest,
        settings: WorkbenchRunSettings
    ) throws -> WorkerStartResult
    func run(profile: WorkerRunProfile, runDirectory: URL?) throws -> WorkerCommandResult
    func status(runDirectory: URL?) throws -> WorkerRunStatusReport
    func pause(runDirectory: URL?, pid: Int32?) throws -> WorkerCommandResult
    func resume(runDirectory: URL?, pid: Int32?) throws -> WorkerCommandResult
    func stop(runDirectory: URL?, pid: Int32?) throws -> WorkerCommandResult
    func validateExport(bundleURL: URL?, checkpointURL: URL?) throws -> WorkerCommandResult
    func promoteLatestCheckpoint(runDirectory: URL?) throws -> WorkerCommandResult
    func injectImpulse(runDirectory: URL?, magnitude: Double) throws -> WorkerCommandResult
    func resetEpisode(runDirectory: URL?) throws -> WorkerCommandResult
    func saveCheckpoint(runDirectory: URL?) throws -> WorkerCommandResult
    func applyRewardSettings(runDirectory: URL?, reward: RewardEditorSettings) throws -> WorkerCommandResult
    func labelRun(runDirectory: URL?, label: String, note: String?) throws -> WorkerCommandResult
    func captureProfile(
        runDirectory: URL?,
        hardwareProfile: TrainingHardwareProfileSettings,
        includeBenchmark: Bool
    ) throws -> MotionProfilerReport
}

final class WorkerProcessService: WorkerProcessServicing, @unchecked Sendable {
    private var launchedPID: Int32?
    private var launchedProcess: Process?
    private var launchedOutputPipe: Pipe?

    func start(
        request: WorkerLaunchRequest,
        settings: WorkbenchRunSettings
    ) throws -> WorkerStartResult {
        let repoRoot = try locateRepositoryRoot()
        if usesPythonFirstTraining(profile: request.profile) {
            let configURL = try writeWorkbenchSettings(settings)
            let movementProfile = isMovementProfile(request.profile)
            let requestedSteps = trainingStepBudget(
                hyperparameters: settings.hyperparameters,
                curriculum: settings.curriculum
            )
            let requestedRollout = max(16, Int(settings.hyperparameters.rolloutCount))
            let continuationCheckpoint = continuationCheckpoint(repoRoot: repoRoot, profile: request.profile)
            var arguments = ["--workbench-config", configURL.path]
            if !movementProfile {
                let baseTotalSteps = request.profile == .trainMedium ? max(8_192, requestedSteps) : requestedSteps
                let rolloutSteps = request.profile == .trainMedium ? max(512, requestedRollout) : requestedRollout
                arguments.append(contentsOf: [
                    "--total-steps", "\(baseTotalSteps)",
                    "--rollout-steps", "\(rolloutSteps)",
                    "--minibatch-size", "\(max(16, Int(settings.hyperparameters.batchSize)))"
                ])
            }
            arguments.append(contentsOf: [
                "--seed", "\(max(0, Int(settings.randomization.seed)))",
                "--learning-rate", cliNumber(settings.hyperparameters.learningRate),
                "--clip-epsilon", cliNumber(settings.hyperparameters.clipEpsilon),
                "--entropy-coef", cliNumber(settings.hyperparameters.entropyBonus),
                "--reward-velocity-tracking", cliNumber(settings.reward.velocityTracking),
                "--reward-upright-balance", cliNumber(settings.reward.uprightBalance),
                "--reward-foot-slip-penalty", cliNumber(settings.reward.footSlipPenalty),
                "--reward-energy-penalty", cliNumber(settings.reward.energyPenalty),
                "--reward-combat-constraint", cliNumber(settings.reward.combatConstraint),
                "--curriculum-level", "\(max(0, Int(settings.curriculum.level)))",
                "--episode-seconds", cliNumber(settings.curriculum.episodeSeconds),
                "--promotion-threshold", cliNumber(settings.curriculum.promotionThreshold),
                settings.curriculum.autoPromote ? "--auto-promote" : "--no-auto-promote",
                "--gamepad-speed", settings.curriculum.gamepadSpeed.rawValue,
                "--commanded-speed", cliNumber(settings.curriculum.commandedSpeed),
                "--crouch-amount", cliNumber(settings.curriculum.crouchAmount),
                "--recovery-bias", cliNumber(settings.curriculum.recoveryBias),
                "--terrain-profile", settings.terrain.profile.rawValue,
                "--terrain-slope", cliNumber(settings.terrain.slope),
                "--terrain-roughness", cliNumber(settings.terrain.roughness),
                "--terrain-obstacle-density", cliNumber(settings.terrain.obstacleDensity),
                "--terrain-compliance", cliNumber(settings.terrain.compliance),
                "--outdoor-terrain-weight", cliNumber(settings.terrain.outdoorTerrainWeight),
                settings.randomization.enabled ? "--randomization" : "--no-randomization",
                "--randomization-seed", "\(max(0, Int(settings.randomization.seed)))",
                "--mass-jitter", cliNumber(settings.randomization.massJitter),
                "--friction-jitter", cliNumber(settings.randomization.frictionJitter),
                "--impulse-interval", cliNumber(settings.randomization.impulseInterval),
                "--acceptance-gate",
                "--acceptance-min-updates", "2",
                "--acceptance-max-fall-rate", "1.0",
                "--eval-stages-at-end",
                "--eval-episodes-per-stage", movementProfile ? "4" : "1",
                "--frame-sample-interval", movementProfile ? "32" : "16",
                "--export-at-end"
            ])
            if let continuationCheckpoint {
                arguments.append(contentsOf: ["--resume-from", continuationCheckpoint.path])
                arguments.append(contentsOf: ["--acceptance-min-episode-length", "240"])
                arguments.append(contentsOf: ["--acceptance-max-terminal-fall-rate", "0.60"])
            }
            if !settings.curriculum.allowGetUpRecovery {
                arguments.append("--disable-get-up-recovery")
            }
            if !settings.curriculum.allowBackpedal {
                arguments.append("--disable-backpedal")
            }
            if !settings.curriculum.allowStrafe {
                arguments.append("--disable-strafe")
            }
            return try startPythonFirstTraining(
                repoRoot: repoRoot,
                profile: pythonFirstProfile(for: request.profile),
                arguments: arguments,
                hardwareProfile: settings.hardwareProfile
            )
        }

        let script = repoRoot.appendingPathComponent("tools/evo_motion_trainer/scripts/start_training_run.sh")
        let arguments = [script.path, request.profile.rawValue]
        let output = try runProcess(
            executable: "/usr/bin/env",
            arguments: arguments,
            currentDirectory: repoRoot
        )
        let runDirectory = parseURL(prefix: "run_dir:", output: output)
        let logURL = parseURL(prefix: "log:", output: output)
        let pid = parsePID(output: output)
        launchedPID = pid
        return WorkerStartResult(
            pid: pid,
            runDirectory: runDirectory,
            logURL: logURL,
            message: output.trimmingCharacters(in: .whitespacesAndNewlines)
        )
    }

    private func startPythonFirstTraining(
        repoRoot: URL,
        profile: String,
        arguments: [String],
        hardwareProfile: TrainingHardwareProfileSettings = .launchDefault()
    ) throws -> WorkerStartResult {
        let runRoot = repoRoot.appendingPathComponent("runs/neural_biped", isDirectory: true)
        try FileManager.default.createDirectory(at: runRoot, withIntermediateDirectories: true)
        let runID = "\(profile)-workbench-\(Self.utcRunStamp())"
        let runDirectory = runRoot.appendingPathComponent(runID, isDirectory: true)
        try FileManager.default.createDirectory(at: runDirectory, withIntermediateDirectories: true)
        let python = workerPythonExecutable(repoRoot: repoRoot)

        var launchArguments = arguments
        if isMovementProfile(profile), !containsFlag("--device", in: launchArguments) {
            launchArguments.append(contentsOf: ["--device", "mps"])
        }

        let process = Process()
        process.executableURL = python
        process.arguments = [
            "-c",
            Self.pythonFirstLauncherCode,
            "--run-root", runRoot.path,
            "--run-id", runID,
            "--hardware-profile", hardwareProfile.profileID,
            "--hardware-preset", hardwareProfile.presetID,
            profile
        ] + launchArguments
        process.currentDirectoryURL = repoRoot
        var environment = ProcessInfo.processInfo.environment
        environment.removeValue(forKey: "PYTORCH_ENABLE_MPS_FALLBACK")
        environment.removeValue(forKey: "SYSTEM_VERSION_COMPAT")
        environment.removeValue(forKey: "EVO_MOTION_HARDWARE_PROFILE")
        environment.removeValue(forKey: "EVO_MOTION_HARDWARE_PRESET")
        process.environment = environment

        let pipe = Pipe()
        let logURL = runDirectory.appendingPathComponent("app_launcher.log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        let logHandle = try FileHandle(forWritingTo: logURL)
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            do {
                try logHandle.seekToEnd()
                try logHandle.write(contentsOf: data)
            } catch {
                // Diagnostics are best-effort; status.json remains the app's source of truth.
            }
        }
        process.terminationHandler = { [weak pipe] _ in
            pipe?.fileHandleForReading.readabilityHandler = nil
            try? logHandle.close()
        }

        try process.run()
        try throwIfProcessExitedImmediately(process, logURL: logURL, profile: profile)
        launchedProcess = process
        launchedOutputPipe = pipe
        launchedPID = process.processIdentifier
        return WorkerStartResult(
            pid: process.processIdentifier,
            runDirectory: runDirectory,
            logURL: logURL,
            message: "Started Python-first \(profile) run at \(runDirectory.path) using \(hardwareProfile.title)."
        )
    }

    private static let pythonFirstLauncherCode =
        "from tools.evo_motion_trainer.scripts.pythonfirst_training_run import main; import sys; raise SystemExit(main(sys.argv[1:]))"

    private func containsFlag(_ flag: String, in arguments: [String]) -> Bool {
        arguments.contains(flag)
    }

    private func throwIfProcessExitedImmediately(_ process: Process, logURL: URL, profile: String) throws {
        Thread.sleep(forTimeInterval: 0.35)
        guard !process.isRunning else { return }

        process.waitUntilExit()
        let details = (try? String(contentsOf: logURL, encoding: .utf8))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            ?? ""
        let suffix = details.isEmpty ? "" : "\n\(details)"
        throw WorkerProcessError.commandFailed(
            "Python-first \(profile) launcher exited immediately with status \(process.terminationStatus).\(suffix)"
        )
    }

    private func pythonFirstProfile(for profile: WorkerRunProfile) -> String {
        switch profile {
        case .movementV2: "movement-v2"
        case .movementV2Stability, .resume: "movement-v2-stability"
        case .trainMedium: "train-medium"
        case .train: "train"
        default: profile.rawValue
        }
    }

    private func usesPythonFirstTraining(profile: WorkerRunProfile) -> Bool {
        profile == .train ||
        profile == .trainMedium ||
        profile == .movementV2 ||
        profile == .movementV2Stability ||
        profile == .resume
    }

    private func isMovementProfile(_ profile: WorkerRunProfile) -> Bool {
        profile == .movementV2 || profile == .movementV2Stability || profile == .resume
    }

    private func isMovementProfile(_ profile: String) -> Bool {
        profile == "movement-v2" || profile == "movement-v2-stability"
    }

    private func continuationCheckpoint(repoRoot: URL, profile: WorkerRunProfile) -> URL? {
        guard profile == .movementV2Stability || profile == .resume else { return nil }
        let runRoot = repoRoot.appendingPathComponent("runs/neural_biped", isDirectory: true)
        if let checkpoint = continuationCheckpoint(in: runRoot.appendingPathComponent("latest", isDirectory: true)) {
            return checkpoint
        }

        let fileManager = FileManager.default
        let runs = (try? fileManager.contentsOfDirectory(
            at: runRoot,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        )) ?? []
        let sortedRuns = runs
            .filter { $0.lastPathComponent != "latest" }
            .sorted { lhs, rhs in
                modificationDate(lhs) > modificationDate(rhs)
            }
        for run in sortedRuns {
            if let checkpoint = continuationCheckpoint(in: run) {
                return checkpoint
            }
        }
        return nil
    }

    private func continuationCheckpoint(in runDirectory: URL) -> URL? {
        let candidates = [
            runDirectory.appendingPathComponent("checkpoints/best_stage_eval.pt"),
            runDirectory.appendingPathComponent("checkpoints/best_survival.pt"),
            runDirectory.appendingPathComponent("checkpoints/best.pt"),
            runDirectory.appendingPathComponent("checkpoints/latest.pt")
        ]
        return candidates.first { FileManager.default.fileExists(atPath: $0.path) }
    }

    private func modificationDate(_ url: URL) -> Date {
        (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
    }

    private func checkpointStepFromFilename(_ checkpoint: URL) -> Int? {
        let name = checkpoint.deletingPathExtension().lastPathComponent
        if name.hasPrefix("checkpoint_step_") {
            return Int(name.replacingOccurrences(of: "checkpoint_step_", with: ""))
        }
        return nil
    }

    private static func utcRunStamp() -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        return formatter.string(from: Date())
    }

    func run(profile: WorkerRunProfile, runDirectory: URL? = nil) throws -> WorkerCommandResult {
        let repoRoot = try locateRepositoryRoot()
        if profile == .doctor {
            let output = try runProcess(
                executable: workerPythonExecutable(repoRoot: repoRoot).path,
                arguments: ["-m", "tools.evo_motion_trainer.worker.main", "doctor", "--require-mps"],
                currentDirectory: repoRoot
            )
            return WorkerCommandResult(
                message: output.trimmingCharacters(in: .whitespacesAndNewlines),
                runDirectory: nil
            )
        }

        let scriptName: String
        switch profile {
        case .export:
            scriptName = "export_latest_policy.sh"
        case .exportDummy:
            scriptName = "export_dummy_policy.sh"
        default:
            scriptName = "training_status.sh"
        }
        let script = repoRoot.appendingPathComponent("tools/evo_motion_trainer/scripts/\(scriptName)")
        var arguments = [script.path]
        if profile == .export, let runDirectory {
            arguments.append(runDirectory.path)
        }
        let output = try runProcess(
            executable: "/usr/bin/env",
            arguments: arguments,
            currentDirectory: repoRoot
        )
        return WorkerCommandResult(
            message: output.trimmingCharacters(in: .whitespacesAndNewlines),
            runDirectory: parseURL(prefix: "Exported policy bundle:", output: output) ??
                parseURL(prefix: "run_dir:", output: output)
        )
    }

    func status(runDirectory: URL?) throws -> WorkerRunStatusReport {
        let repoRoot = try locateRepositoryRoot()
        let runDirectory = runDirectory ?? repoRoot.appendingPathComponent("runs/neural_biped/latest")
        let output = try runProcess(
            executable: workerPythonExecutable(repoRoot: repoRoot).path,
            arguments: [
                "-m", "tools.evo_motion_trainer.worker.main",
                "train-status",
                "--run-dir", runDirectory.path
            ],
            currentDirectory: repoRoot
        )
        guard let data = output.data(using: .utf8) else {
            throw WorkerProcessError.commandFailed("Worker status output was not UTF-8.")
        }
        do {
            return try JSONDecoder().decode(WorkerRunStatusReport.self, from: data)
        } catch {
            throw WorkerProcessError.commandFailed("Could not decode train-status JSON: \(error.localizedDescription)\n\(output)")
        }
    }

    func pause(runDirectory: URL?, pid: Int32?) throws -> WorkerCommandResult {
        if let runDirectory {
            return try writeTrainingControl(runDirectory: runDirectory, command: "pause")
        }
        let target = try targetPID(pid)
        try signal(pid: target, name: "-STOP")
        return WorkerCommandResult(message: "Paused worker process \(target) with SIGSTOP.", runDirectory: nil)
    }

    func resume(runDirectory: URL?, pid: Int32?) throws -> WorkerCommandResult {
        if let runDirectory {
            return try writeTrainingControl(runDirectory: runDirectory, command: "resume")
        }
        let target = try targetPID(pid)
        try signal(pid: target, name: "-CONT")
        return WorkerCommandResult(message: "Resumed worker process \(target) with SIGCONT.", runDirectory: nil)
    }

    func stop(runDirectory: URL?, pid: Int32?) throws -> WorkerCommandResult {
        if let runDirectory {
            let result = try writeTrainingControl(runDirectory: runDirectory, command: "stop")
            launchedPID = nil
            return result
        }

        let target = try targetPID(pid)
        try signal(pid: target, name: "-TERM")
        launchedPID = nil
        return WorkerCommandResult(message: "Sent SIGTERM to worker process \(target).", runDirectory: nil)
    }

    func validateExport(bundleURL: URL?, checkpointURL: URL?) throws -> WorkerCommandResult {
        guard let bundleURL else {
            throw WorkerProcessError.commandFailed("No export bundle is available to validate.")
        }
        let repoRoot = try locateRepositoryRoot()
        var arguments = [
            "-m", "tools.evo_motion_trainer.worker.main",
            "validate-export",
            "--bundle-dir", bundleURL.path
        ]
        if let checkpointURL {
            arguments.append(contentsOf: ["--checkpoint", checkpointURL.path])
        }
        let output = try runProcess(
            executable: workerPythonExecutable(repoRoot: repoRoot).path,
            arguments: arguments,
            currentDirectory: repoRoot
        )
        return WorkerCommandResult(
            message: output.trimmingCharacters(in: .whitespacesAndNewlines),
            runDirectory: bundleURL
        )
    }

    func promoteLatestCheckpoint(runDirectory: URL?) throws -> WorkerCommandResult {
        let repoRoot = try locateRepositoryRoot()
        let runDirectory = runDirectory ?? repoRoot.appendingPathComponent("runs/neural_biped/latest")
        let output = try runProcess(
            executable: workerPythonExecutable(repoRoot: repoRoot).path,
            arguments: [
                "-m", "tools.evo_motion_trainer.worker.main",
                "promote-stage-checkpoint",
                "--run-dir", runDirectory.path,
                "--episodes-per-stage", "4"
            ],
            currentDirectory: repoRoot
        )
        return WorkerCommandResult(
            message: output.trimmingCharacters(in: .whitespacesAndNewlines),
            runDirectory: runDirectory
        )
    }

    func injectImpulse(runDirectory: URL?, magnitude: Double) throws -> WorkerCommandResult {
        let target = try requiredRunDirectory(runDirectory)
        return try writeTrainingControl(
            runDirectory: target,
            command: "impulse",
            extraArguments: [
                "--x", "0",
                "--y", "0",
                "--z", "1",
                "--magnitude", cliNumber(max(0.0, magnitude)),
                "--note", "Workbench impulse command"
            ]
        )
    }

    func resetEpisode(runDirectory: URL?) throws -> WorkerCommandResult {
        let target = try requiredRunDirectory(runDirectory)
        return try writeTrainingControl(
            runDirectory: target,
            command: "reset",
            extraArguments: ["--note", "Workbench reset command"]
        )
    }

    func saveCheckpoint(runDirectory: URL?) throws -> WorkerCommandResult {
        let target = try requiredRunDirectory(runDirectory)
        return try writeTrainingControl(
            runDirectory: target,
            command: "save-checkpoint",
            extraArguments: ["--note", "Workbench save checkpoint command"]
        )
    }

    func applyRewardSettings(runDirectory: URL?, reward: RewardEditorSettings) throws -> WorkerCommandResult {
        let target = try requiredRunDirectory(runDirectory)
        return try writeTrainingControl(
            runDirectory: target,
            command: "reward",
            extraArguments: [
                "--reward-velocity-tracking", cliNumber(reward.velocityTracking),
                "--reward-upright-balance", cliNumber(reward.uprightBalance),
                "--reward-foot-slip-penalty", cliNumber(reward.footSlipPenalty),
                "--reward-energy-penalty", cliNumber(reward.energyPenalty),
                "--reward-combat-constraint", cliNumber(reward.combatConstraint),
                "--note", "Workbench live reward update"
            ]
        )
    }

    func labelRun(runDirectory: URL?, label: String, note: String?) throws -> WorkerCommandResult {
        let target = try requiredRunDirectory(runDirectory)
        var arguments = ["--label", label]
        if let note, !note.isEmpty {
            arguments.append(contentsOf: ["--note", note])
        }
        return try writeTrainingControl(runDirectory: target, command: "label", extraArguments: arguments)
    }

    func captureProfile(
        runDirectory: URL?,
        hardwareProfile: TrainingHardwareProfileSettings,
        includeBenchmark: Bool
    ) throws -> MotionProfilerReport {
        let repoRoot = try locateRepositoryRoot()
        let target = runDirectory ?? repoRoot.appendingPathComponent("runs/neural_biped/latest")
        let out = repoRoot.appendingPathComponent("runs/neural_biped/profiles", isDirectory: true)
        var arguments = [
            "-m", "tools.evo_motion_trainer.worker.main",
            "app-profile",
            "--run-dir", target.path,
            "--out", out.path,
            "--iterations", "3",
            "--batch-size", "8",
            "--env-steps", "4",
            "--hardware-profile", hardwareProfile.profileID,
            "--hardware-preset", hardwareProfile.presetID,
        ]
        if includeBenchmark {
            arguments.append("--benchmark")
        }
        let output = try runProcess(
            executable: workerPythonExecutable(repoRoot: repoRoot).path,
            arguments: arguments,
            currentDirectory: repoRoot
        )
        guard let data = output.data(using: .utf8) else {
            throw WorkerProcessError.commandFailed("Profiler output was not UTF-8.")
        }
        do {
            return try JSONDecoder().decode(MotionProfilerReport.self, from: data)
        } catch {
            throw WorkerProcessError.commandFailed("Could not decode app profile JSON: \(error.localizedDescription)\n\(output)")
        }
    }

    private func runProcess(
        executable: String,
        arguments: [String],
        currentDirectory: URL,
        environmentOverrides: [String: String] = [:]
    ) throws -> String {
        let process = Process()
        let pipe = Pipe()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.currentDirectoryURL = currentDirectory
        process.standardOutput = pipe
        process.standardError = pipe
        var env = ProcessInfo.processInfo.environment
        env["EVO_MOTION_PYTHON"] = env["EVO_MOTION_PYTHON"] ?? currentDirectory
            .appendingPathComponent(".venv/evo_motion_py311/bin/python")
            .path
        for (key, value) in environmentOverrides {
            env[key] = value
        }
        process.environment = env
        try process.run()
        process.waitUntilExit()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        let output = String(data: data, encoding: .utf8) ?? ""
        guard process.terminationStatus == 0 else {
            throw WorkerProcessError.commandFailed(output)
        }
        return output
    }

    private func workerPythonExecutable(repoRoot: URL) -> URL {
        if let override = ProcessInfo.processInfo.environment["EVO_MOTION_PYTHON"] {
            let url = URL(fileURLWithPath: override)
            if FileManager.default.isExecutableFile(atPath: url.path) {
                return url
            }
        }
        let tmpPreferred = URL(fileURLWithPath: "/private/tmp/evo_motion_py311/bin/python")
        if FileManager.default.isExecutableFile(atPath: tmpPreferred.path) {
            return tmpPreferred
        }
        let preferred = repoRoot.appendingPathComponent(".venv/evo_motion_py311/bin/python")
        if FileManager.default.isExecutableFile(atPath: preferred.path) {
            return preferred
        }
        return URL(fileURLWithPath: "/usr/bin/python3")
    }

    private func trainingStepBudget(
        hyperparameters: HyperparameterEditorSettings,
        curriculum: CurriculumEditorSettings
    ) -> Int {
        let base = max(64, Int(hyperparameters.batchSize))
        let stageScale = max(1, Int(curriculum.level.rounded(.up)))
        let episodeScale = max(1, Int(curriculum.episodeSeconds / 6.0))
        return min(1_000_000, max(base, base * stageScale * episodeScale))
    }

    private func writeWorkbenchSettings(_ settings: WorkbenchRunSettings) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("evo_motion_workbench", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("workbench_\(UUID().uuidString).json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(settings).write(to: url, options: .atomic)
        return url
    }

    private func cliNumber(_ value: Double) -> String {
        String(format: "%.8g", locale: Locale(identifier: "en_US_POSIX"), value)
    }

    private func requiredRunDirectory(_ runDirectory: URL?) throws -> URL {
        if let runDirectory {
            return runDirectory
        }
        throw WorkerProcessError.commandFailed("No active run directory is available for this command.")
    }

    private func writeTrainingControl(
        runDirectory: URL,
        command: String,
        extraArguments: [String] = []
    ) throws -> WorkerCommandResult {
        let repoRoot = try locateRepositoryRoot()
        let output = try runProcess(
            executable: workerPythonExecutable(repoRoot: repoRoot).path,
            arguments: [
                "-m", "tools.evo_motion_trainer.worker.main",
                "train-control",
                "--run-dir", runDirectory.path,
                command
            ] + extraArguments,
            currentDirectory: repoRoot
        )
        return WorkerCommandResult(
            message: output.trimmingCharacters(in: .whitespacesAndNewlines),
            runDirectory: runDirectory
        )
    }

    private func targetPID(_ explicitPID: Int32?) throws -> Int32 {
        if let explicitPID {
            return explicitPID
        }
        if let launchedPID {
            return launchedPID
        }
        throw WorkerProcessError.commandFailed("No running worker PID is available.")
    }

    private func signal(pid: Int32, name: String) throws {
        _ = try runProcess(
            executable: "/bin/kill",
            arguments: [name, "\(pid)"],
            currentDirectory: URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        )
    }

    private func parseURL(prefix: String, output: String) -> URL? {
        for line in output.split(separator: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard trimmed.hasPrefix(prefix) else { continue }
            let value = trimmed.dropFirst(prefix.count).trimmingCharacters(in: .whitespaces)
            return URL(fileURLWithPath: value)
        }
        return nil
    }

    private func parsePID(output: String) -> Int32? {
        for line in output.split(separator: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard trimmed.hasPrefix("pid:") else { continue }
            let value = trimmed.dropFirst(4).trimmingCharacters(in: .whitespaces)
            return Int32(value)
        }
        return nil
    }

    private func locateRepositoryRoot() throws -> URL {
        let fileManager = FileManager.default
        let markers = [
            "tools/evo_motion_trainer/worker/main.py",
            "tools/evo_motion_trainer/macos/project.yml"
        ]

        if let argRoot = Self.argumentValue(after: "--repo-root") {
            let url = URL(fileURLWithPath: argRoot)
            let matches = markers.allSatisfy { marker in
                fileManager.fileExists(atPath: url.appendingPathComponent(marker).path)
            }
            if matches { return url }
        }

        if let envRoot = ProcessInfo.processInfo.environment["EVO_MOTION_REPO_ROOT"] {
            let url = URL(fileURLWithPath: envRoot)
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
            Bundle.main.bundleURL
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

        throw WorkerProcessError.repositoryRootNotFound
    }

    private static func argumentValue(after flag: String) -> String? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: flag) else { return nil }
        let valueIndex = arguments.index(after: index)
        return valueIndex < arguments.endIndex ? arguments[valueIndex] : nil
    }
}

enum WorkerProcessError: LocalizedError {
    case repositoryRootNotFound
    case commandFailed(String)

    var errorDescription: String? {
        switch self {
        case .repositoryRootNotFound:
            "Could not locate the repository root. Launch from the repo or set EVO_MOTION_REPO_ROOT."
        case .commandFailed(let output):
            output.isEmpty ? "Worker command failed." : output
        }
    }
}

final class FrameStreamService: @unchecked Sendable {
    private let queue = DispatchQueue(label: "dev.indietools.NeuralBipedTrainer.FrameStream")
    private var process: Process?
    private var connection: NWConnection?
    private var stdoutPipe: Pipe?
    private var stderrPipe: Pipe?
    private var onFrame: ((LiveMotionFrame) -> Void)?
    private var onStatus: ((String) -> Void)?
    private var lastPipeStatus: String?
    private let port: UInt16 = 49251
    private let maxReconnectAttempts = 40
    private var reconnectAttempts = 0
    private var streamConnected = false

    func start(repoRoot: URL,
               runDirectory: URL? = nil,
               onFrame: @escaping (LiveMotionFrame) -> Void,
               onStatus: @escaping (String) -> Void) throws {
        self.onFrame = onFrame
        self.onStatus = onStatus
        lastPipeStatus = nil
        reconnectAttempts = 0
        streamConnected = false
        guard process == nil else {
            onStatus("Full-body frame stream already running.")
            return
        }

        let fileManager = FileManager.default
        let pythonURL = repoRoot.appendingPathComponent(".venv/evo_motion_py311/bin/python")
        let executable: URL
        let arguments: [String]
        let mujocoPreflightArguments: [String]
        let streamKind: String
        if fileManager.isExecutableFile(atPath: pythonURL.path) {
            executable = pythonURL
            mujocoPreflightArguments = ["-c", "import mujoco"]
            arguments = FrameStreamService.arguments(
                runDirectory: runDirectory,
                port: port,
                pythonPrefix: [
                    "-m", "tools.evo_motion_trainer.worker.main"
                ]
            )
            streamKind = runDirectory == nil ? "demo MuJoCo" : "active training run"
        } else {
            executable = URL(fileURLWithPath: "/usr/bin/env")
            mujocoPreflightArguments = ["python3", "-c", "import mujoco"]
            arguments = FrameStreamService.arguments(
                runDirectory: runDirectory,
                port: port,
                pythonPrefix: [
                    "python3",
                    "-m", "tools.evo_motion_trainer.worker.main"
                ]
            )
            streamKind = runDirectory == nil ? "demo MuJoCo" : "active training run"
        }

        if runDirectory == nil {
            let preflight = Self.runImportPreflight(
                executable: executable,
                arguments: mujocoPreflightArguments,
                currentDirectory: repoRoot
            )
            guard preflight.passed else {
                publishStatus("Demo frame stream requires the MuJoCo Python package. Install the worker environment, then press Demo again. \(preflight.detail)")
                return
            }
        }

        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = repoRoot
        var environment = ProcessInfo.processInfo.environment
        environment["PYTHONUNBUFFERED"] = "1"
        process.environment = environment

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe
        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            self?.publishPipe(handle: handle, prefix: "stream")
        }
        stderrPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            self?.publishPipe(handle: handle, prefix: "stream error")
        }
        process.terminationHandler = { [weak self] terminatedProcess in
            guard let self, self.process === terminatedProcess else { return }
            if let lastPipeStatus {
                self.publishStatus("Frame stream worker exited with \(terminatedProcess.terminationStatus): \(lastPipeStatus)")
            } else {
                self.publishStatus("Frame stream worker exited with \(terminatedProcess.terminationStatus).")
            }
            self.stopConnectionOnly()
            self.process = nil
        }

        self.process = process
        self.stdoutPipe = stdoutPipe
        self.stderrPipe = stderrPipe
        try process.run()
        publishStatus("Launching \(streamKind) full-body frame stream...")
        queue.asyncAfter(deadline: .now() + 1.0) { [weak self] in
            self?.connect()
        }
    }

    private static func arguments(runDirectory: URL?, port: UInt16, pythonPrefix: [String]) -> [String] {
        if let runDirectory {
            return pythonPrefix + [
                "stream-run-frames",
                "--run-dir", runDirectory.path,
                "--host", "127.0.0.1",
                "--port", "\(port)",
                "--poll-seconds", "0.05",
                "--tail-live"
            ]
        }
        return pythonPrefix + [
            "stream-frames",
            "--host", "127.0.0.1",
            "--port", "\(port)",
            "--hz", "30"
        ]
    }

    private static func runImportPreflight(
        executable: URL,
        arguments: [String],
        currentDirectory: URL
    ) -> (passed: Bool, detail: String) {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = currentDirectory

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        do {
            try process.run()
            process.waitUntilExit()
        } catch {
            return (false, "Python launch failed: \(error.localizedDescription)")
        }

        guard process.terminationStatus == 0 else {
            let stderr = String(data: stderrPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let stdout = String(data: stdoutPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let detail = ([stderr, stdout] as [String?])
                .compactMap { (value: String?) -> String? in
                    guard let value, !value.isEmpty else { return nil }
                    return value
                }
                .first ?? "Python exited with \(process.terminationStatus)."
            return (false, detail)
        }

        return (true, "ok")
    }

    func stop() {
        reconnectAttempts = maxReconnectAttempts
        streamConnected = false
        stopConnectionOnly()
        stdoutPipe?.fileHandleForReading.readabilityHandler = nil
        stderrPipe?.fileHandleForReading.readabilityHandler = nil
        stdoutPipe = nil
        stderrPipe = nil
        process?.terminate()
        process = nil
    }

    private func connect() {
        guard process != nil else { return }
        guard !streamConnected else { return }
        guard let endpointPort = NWEndpoint.Port(rawValue: port) else {
            publishStatus("Invalid frame stream port \(port).")
            return
        }
        stopConnectionOnly()
        let connection = NWConnection(host: "127.0.0.1", port: endpointPort, using: .tcp)
        self.connection = connection
        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready:
                self?.streamConnected = true
                self?.reconnectAttempts = 0
                self?.publishStatus("Full-body frame stream connected.")
                self?.receiveHeader()
            case .failed(let error):
                self?.scheduleReconnect(reason: error.localizedDescription)
            case .waiting(let error):
                self?.scheduleReconnect(reason: error.localizedDescription)
            case .cancelled:
                break
            default:
                break
            }
        }
        connection.start(queue: queue)
    }

    private func scheduleReconnect(reason: String) {
        guard process != nil else {
            stopConnectionOnly()
            return
        }
        streamConnected = false
        guard reconnectAttempts < maxReconnectAttempts else {
            publishStatus("Frame stream unavailable after \(maxReconnectAttempts) retries: \(reason)")
            stopConnectionOnly()
            return
        }
        reconnectAttempts += 1
        let attempt = reconnectAttempts
        stopConnectionOnly()
        publishStatus("Waiting for frame stream (\(attempt)/\(maxReconnectAttempts)): \(reason)")
        queue.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            self?.connect()
        }
    }

    private func receiveHeader() {
        connection?.receive(minimumIncompleteLength: 4, maximumLength: 4) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if let error {
                publishStatus("Frame header read failed: \(error.localizedDescription)")
                stopConnectionOnly()
                return
            }
            guard let data, data.count == 4 else {
                if isComplete { stopConnectionOnly() }
                return
            }
            let length = data.reduce(UInt32(0)) { partial, byte in
                (partial << 8) | UInt32(byte)
            }
            guard length > 0 && length < 1_048_576 else {
                publishStatus("Invalid frame payload length \(length).")
                stopConnectionOnly()
                return
            }
            receivePayload(length: Int(length))
        }
    }

    private func receivePayload(length: Int) {
        connection?.receive(minimumIncompleteLength: length, maximumLength: length) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if let error {
                publishStatus("Frame payload read failed: \(error.localizedDescription)")
                stopConnectionOnly()
                return
            }
            guard let data, data.count == length else {
                if isComplete { stopConnectionOnly() }
                return
            }
            do {
                let frame = try JSONDecoder().decode(LiveMotionFrame.self, from: data)
                DispatchQueue.main.async { [weak self] in
                    self?.onFrame?(frame)
                }
            } catch {
                publishStatus("Frame decode failed: \(error.localizedDescription)")
            }
            receiveHeader()
        }
    }

    private func publishPipe(handle: FileHandle, prefix: String) {
        let data = handle.availableData
        guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
        let line = text.split(separator: "\n").last.map(String.init) ?? text
        let status = "\(prefix): \(line)"
        lastPipeStatus = status
        publishStatus(status)
        if line.contains("evo_motion_training_frame_stream_v001") ||
            line.contains("evo_motion_visualizer_stream_v001") {
            queue.asyncAfter(deadline: .now() + 0.05) { [weak self] in
                self?.connect()
            }
        }
    }

    private func publishStatus(_ status: String) {
        DispatchQueue.main.async { [weak self] in
            self?.onStatus?(status)
        }
    }

    private func stopConnectionOnly() {
        streamConnected = false
        connection?.cancel()
        connection = nil
    }
}
