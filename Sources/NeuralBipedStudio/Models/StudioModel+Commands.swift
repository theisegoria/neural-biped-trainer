import Foundation
import NeuralBipedKit

extension StudioModel {
    // MARK: Train

    /// New Run always creates a sibling, including when the selected run has finished.
    func newRun() {
        guard let project = currentProject, !isBusy else { return }
        let settings = editable?.settings ?? session?.settings ?? ProjectDocument.read(from: project.url).settings
        requestTraining(.newRun(project: project.url, settings: settings))
    }

    /// Train starts a draft or a new project run. Resume alone reopens a checkpoint.
    func train() {
        guard availability(.train).isEnabled, let plan = trainingPlan() else { return }
        requestTraining(plan)
    }

    private func requestTraining(_ plan: PreflightRequest.Plan) {
        if settings.preflightBeforeTraining {
            var request = PreflightRequest(plan: plan)
            preflight = request
            let settingsToCheck = planSettings(plan)
            let library = library.root
            let checker = preflightChecker
            Task {
                let checks = await checker.check(settingsToCheck, library: library)
                request.report = PreflightReport(checks: checks)
                if preflight?.id == request.id { preflight = request }
            }
        } else {
            Task { await execute(plan) }
        }
    }

    /// Starts the run the pre-flight sheet was showing.
    func confirmPreflight() {
        guard let request = preflight, request.report?.canStart == true else { return }
        preflight = nil
        Task { await execute(request.plan) }
    }

    func cancelPreflight() { preflight = nil }

    private func trainingPlan() -> PreflightRequest.Plan? {
        if let run = currentRun, let session {
            switch session.displayState {
            case .draft:
                return .draft(run.url)
            default:
                return nil
            }
        }
        if let project = currentProject, case .project = editable?.target {
            return .newRun(project: project.url, settings: editable?.settings ?? StudioRunSettings())
        }
        return nil
    }

    private func planSettings(_ plan: PreflightRequest.Plan) -> StudioRunSettings {
        switch plan {
        case .draft, .resume: session?.settings ?? editable?.settings ?? StudioRunSettings()
        case .newRun(_, let settings): settings
        }
    }

    /// Creates the run folder if needed and launches the helper on it.
    @discardableResult
    func execute(_ plan: PreflightRequest.Plan) async -> URL? {
        var started: URL?
        await busy {
            let run: URL
            switch plan {
            case .draft(let url), .resume(let url):
                run = url
            case .newRun(let project, let settings):
                guard !settings.hasErrors else {
                    report(StudioAlert(message: String(localized: "Training could not start."), recovery: String(localized: "Fix the settings marked in Setup first.")))
                    return
                }
                let result = await Task.detached { Result { try RunFolders.createRun(in: project, settings: settings) } }.value
                switch result {
                case .success(let url): run = url
                case .failure(let error):
                    report(StudioAlert(message: String(localized: "The run folder could not be created."), recovery: error.localizedDescription))
                    return
                }
            }
            do {
                // Wait for debounced editor writes before reading the configuration for launch.
                await settingsSave?.value
                let resuming: Bool
                if case .resume = plan { resuming = true } else { resuming = false }
                if !resuming {
                    if let editor = editable, editor.target == .draftRun(run), editor.settings.hasErrors {
                        throw BipedError("Fix the settings marked in Setup first.")
                    }
                    try RunConfigurationMapping.prepareDraft(in: run)
                }
                try await helper.start(.train(run: run, resume: resuming))
                started = run
            } catch {
                report(StudioAlert(message: String(localized: "Training could not start."), recovery: error.localizedDescription))
            }
        }
        guard let started else { return nil }
        await library.rescan()
        if case .newRun = plan { selection = [.run(started.path)] }
        inspectorTab = .training
        return started
    }

    // MARK: Control

    func pause() { control(.pause) }
    func resume() {
        guard availability(.resume).isEnabled else { return }
        if session?.displayState == .paused { control(.resume) }
        else if let run = session?.url { requestTraining(.resume(run)) }
    }
    func startOver() {
        guard availability(.startOver).isEnabled, let session else { return }
        let url = session.url
        Task {
            await busy {
                guard await helper.computeIsIdle(checking: [url]) else { return }
                do {
                    try await Task.detached { try RunFolders.startOver(url) }.value
                    await session.refresh()
                    await library.rescan()
                    loadEditableSettings()
                } catch { report(StudioAlert(message: String(localized: "Could not start over."), recovery: error.localizedDescription)) }
            }
        }
    }
    func stop() { control(.stop) }

    /// Evaluate now: asks a live helper, or launches an evaluation of a finished run's best checkpoint.
    func evaluate() {
        guard availability(.evaluate).isEnabled, let session else { return }
        awaitingEvaluation.insert(session.url.path)
        if session.displayState.isLive {
            control(.evaluate)
        } else {
            let run = session.url
            Task {
                await busy {
                    do throws(HelperError) { try await helper.start(.evaluate(run: run)) } catch {
                        awaitingEvaluation.remove(run.path)
                        report(error)
                    }
                }
            }
        }
        inspectorTab = .evaluation
    }

    /// Sends a command to the open run's helper and re-reads the run.
    private func control(_ command: RunControlCommand) {
        guard let session else { return }
        let run = session.url
        Task {
            await busy {
                do throws(HelperError) {
                    try await helper.send(command, to: run)
                } catch {
                    if command == .evaluate { awaitingEvaluation.remove(run.path) }
                    if error == .notReachable { session.isHelperReachable = false }
                    report(error)
                }
            }
            await session.refresh()
        }
    }

    func viewTrainingCourse(_ slot: Int) {
        guard stageSource == .live, !isBusy, !stage.isPaused,
              let settings = session?.settings, settings.task.terrain == .mixed,
              BipedEnvironmentConfiguration.Terrain.trainingOrder.indices.contains(slot),
              slot < settings.budget.environmentCount else { return }
        control(.view(environment: slot))
    }

    /// Sends a push to the live character (from the stage's controls).
    func push(x: Double, y: Double, z: Double) { control(.push(x: x, y: y, z: z)) }

    // MARK: Queue

    /// Adds the selected project to the queue.
    func enqueueCurrentProject(overrides: JobOverrides = JobOverrides()) {
        guard let project = currentProject else { return }
        queue.add(project: project.url, overrides: overrides)
    }

    /// Runs the queue's waiting jobs one after another.
    func startQueue() {
        queue.isProcessing = true
        Task { await advanceQueue() }
    }

    func pauseQueue() { queue.isProcessing = false }

    /// Starts the next waiting job if nothing from the queue is running.
    func advanceQueue() async {
        guard queue.isProcessing, queue.running == nil, !exports.contains(where: { $0.state != .failed }) else { return }
        guard let job = queue.next else {
            queue.isProcessing = false
            return
        }
        let project = job.project, overrides = job.overrides
        let settings = await Task.detached { () -> StudioRunSettings in
            var settings = ProjectDocument.read(from: project).settings
            overrides.apply(to: &settings)
            return settings
        }.value
        queue.update(job.id) { $0.state = .running }
        if let run = await execute(.newRun(project: project, settings: settings)) {
            queue.update(job.id) { $0.run = run }
        } else {
            queue.update(job.id) { $0.state = .failed }
            await advanceQueue()
        }
    }

    /// Cancels a job; a running one is stopped first.
    func cancelJob(_ job: QueueJob) {
        if job.state == .running, let run = job.run {
            Task {
                do throws(HelperError) { try await helper.send(.stop, to: run) } catch { report(error) }
            }
        }
        queue.cancel(job.id)
    }
}
