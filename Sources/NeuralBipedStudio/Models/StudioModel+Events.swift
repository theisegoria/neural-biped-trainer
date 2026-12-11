import Foundation
import NeuralBipedKit

extension StudioModel {
    /// Follows helper launches and exits: refreshes what they changed, reports failures, plays the cues and moves the
    /// queue along.
    func followHelperEvents() {
        eventTask?.cancel()
        let events = helper.events
        eventTask = Task { [weak self] in
            for await event in events {
                guard let self else { return }
                await self.handle(event)
            }
        }
    }

    func handle(_ event: HelperEvent) async {
        switch event {
        case .launched(let run, let invocation, _):
            if case .export = invocation, exports.contains(where: { $0.folder(in: exportStorage).path == run.path }) { return }
            switch invocation {
            case .evaluate, .export:
                processingRuns.insert(run)
                return
            default:
                sounds.play(.trainingStarted)
            }
            if let session, session.url.path == run.path {
                // The helper creates its sockets a moment after launch; give it that moment, then connect the stage.
                try? await Task.sleep(for: .milliseconds(600))
                await session.refresh()
                if self.session === session { await connectStage(to: session) }
            }
        case .exited(let run, let invocation, let status):
            if case .export = invocation, let job = exports.first(where: { $0.folder(in: exportStorage).path == run.path }) {
                await exportExited(job, status: status)
                return
            }
            processingRuns.remove(run)
            let judged: Bool
            switch invocation {
            case .evaluate:
                judged = status == 1
                if status != 0 && !judged { awaitingEvaluation.remove(run.path) }
            case .export(_, let destination, _):
                judged = status == 1
                if status == 0 || judged {
                    do { try ExportInfo.remember(destination, for: run) }
                    catch { report(StudioAlert(message: String(localized: "Could not save the export location."), recovery: error.localizedDescription)) }
                    exportRevision[run, default: 0] += 1
                }
            default:
                judged = false
            }
            if status != 0 && !judged {
                let output = await helper.recentOutput(for: run)
                let training: Bool
                if case .train = invocation { training = true } else { training = false }
                report(HelperError.exit(status, training: training, output: output))
            }
            if case .export = invocation, status == 0 { sounds.play(.exportComplete) }
            await library.refresh(paths: [run.path])
            if let session, session.url.path == run.path {
                await session.refresh()
                if self.session === session { await connectStage(to: session) }
            }
            if case .train = invocation { await finishQueueJob(for: run) }
        }
    }

    /// Marks the queue job that trained `run` by how the run ended, then starts the next one.
    private func finishQueueJob(for run: URL) async {
        guard let job = queue.jobs.first(where: { $0.run?.path == run.path && $0.state == .running }) else { return }
        let project = run.deletingLastPathComponent().lastPathComponent
        let state = await Task.detached { LibraryScanner.summary(of: run, project: project)?.state }.value
        queue.update(job.id) { job in
            switch state {
            case .finished: job.state = .finished
            case .stopped: job.state = .cancelled
            default: job.state = .failed
            }
        }
        if queue.isProcessing && queue.next == nil {
            queue.isProcessing = false
            sounds.play(.queueComplete)
        } else {
            await advanceQueue()
        }
    }

    /// Sounds and notifications for what changed in the open run.
    func handle(_ event: RunSessionEvent, in session: RunSession) {
        switch event {
        case .stateChanged(let from, let to):
            loadEditableSettings()
            if from.isLive != to.isLive { Task { await connectStage(to: session) } }
            switch to {
            case .finished:
                sounds.play(.trainingComplete)
                if settings.notifyOnFinish {
                    notifier.post(title: String(localized: "Training finished"), body: finishedBody(session), identifier: "finished-\(session.url.path)")
                }
            case .failed:
                sounds.play(.trainingFailed)
                if settings.notifyOnFailure {
                    notifier.post(title: String(localized: "Training failed"),
                                  body: session.status?.message ?? String(localized: "\(session.name) stopped with an error."),
                                  identifier: "failed-\(session.url.path)")
                }
            default:
                break
            }
        case .intervention(let record):
            if record.action == "rollback" {
                sounds.play(.supervisorRolledBack)
                if settings.notifyOnIntervention {
                    notifier.post(title: String(localized: "Training rolled back"),
                                  body: String(localized: "\(session.name): \(Formatting.plainWords(record.signal))."),
                                  identifier: "rollback-\(session.url.path)-\(record.updateIndex)")
                }
            } else {
                sounds.play(.supervisorAdjusted)
            }
        case .evaluation(let entry):
            guard awaitingEvaluation.remove(session.url.path) != nil else { return }
            sounds.play(entry.report.passed ? .evaluationPassed : .evaluationFailed)
        }
    }

    private func finishedBody(_ session: RunSession) -> String {
        if let best = session.status?.bestEvaluationScore {
            return String(localized: "\(session.name) finished with a best score of \(Formatting.score(best)).")
        }
        return String(localized: "\(session.name) finished.")
    }
}
