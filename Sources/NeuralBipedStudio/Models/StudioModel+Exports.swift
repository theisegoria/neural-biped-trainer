import Foundation
import NeuralBipedKit

extension StudioModel {
    func loadExports() {
        do {
            exports = try QueuedExport.load(in: exportStorage)
            wakeExportQueue()
        } catch { report(StudioAlert(message: "Could not read the export queue.", recovery: error.localizedDescription)) }
    }

    func export(to destination: URL, options: ExportOptions) {
        guard availability(.export).isEnabled, let run = session?.url else { return }
        let root = exportStorage
        isBusy = true
        Task {
            defer { isBusy = false }
            do {
                let job = try await Task.detached { try QueuedExport.snapshot(run: run, destination: destination, options: options, in: root) }.value
                exports.append(job)
                wakeExportQueue()
            } catch { report(StudioAlert(message: "Could not queue the export.", recovery: error.localizedDescription)) }
        }
    }

    func removeExport(_ job: QueuedExport) {
        guard let index = exports.firstIndex(where: { $0.id == job.id }), exports[index].state != .exporting else { return }
        do {
            try FileManager.default.removeItem(at: job.folder(in: exportStorage))
            exports.remove(at: index)
        } catch { report(StudioAlert(message: "Could not remove the export request.", recovery: error.localizedDescription)) }
    }

    func retryExport(_ job: QueuedExport) {
        guard job.state == .failed else { return }
        setExport(job, state: .waiting)
        wakeExportQueue()
    }

    private func setExport(_ job: QueuedExport, state: QueuedExport.State, failure: String? = nil) {
        guard let index = exports.firstIndex(where: { $0.id == job.id }) else { return }
        exports[index].state = state
        exports[index].failure = failure
        do { try exports[index].persist(in: exportStorage) }
        catch { report(StudioAlert(message: "Could not save the export request.", recovery: error.localizedDescription)) }
    }

    /// Poll only while a request is pending. This also catches exits of helpers launched by an earlier app session.
    func wakeExportQueue() {
        guard exportTask == nil, exports.contains(where: { $0.state != .failed }) else { return }
        exportTask = Task { [weak self] in
            while let self, !Task.isCancelled, let job = self.exports.first(where: { $0.state != .failed }) {
                await self.advanceExport(job)
                if self.exports.contains(where: { $0.state != .failed }) { try? await Task.sleep(for: .seconds(1)) }
            }
            self?.exportTask = nil
            await self?.advanceQueue()
        }
    }

    private func advanceExport(_ job: QueuedExport) async {
        let folder = job.folder(in: exportStorage)
        guard library.hasScanned, dispatchedExport == nil else { return }
        if job.state == .exporting {
            guard FileManager.default.fileExists(atPath: folder.path) else {
                setExport(job, state: .failed, failure: "The saved export snapshot is missing.")
                return
            }
            guard let lock = ExportRequestLock(folder: folder) else { return }
            let location = job.publishedLocation
            withExtendedLifetime(lock) {}
            if let location { completeExport(job, at: location); return }
        }
        var options = job.options
        options.requestID = job.id
        options.checkpointSHA256 = job.digest
        let runs = library.runs.map(\.url) + [job.run]
        guard await helper.computeIsIdle(checking: runs), exports.contains(where: { $0.id == job.id && $0.state != .failed }) else { return }
        setExport(job, state: .exporting)
        dispatchedExport = job.id
        do {
            let started = try await helper.startExportIfIdle(.export(run: folder, destination: job.destination, options: options), checking: runs)
            if !started {
                dispatchedExport = nil
                setExport(job, state: .waiting)
            }
        } catch {
            dispatchedExport = nil
            setExport(job, state: .failed, failure: error.message)
        }
    }

    func exportExited(_ job: QueuedExport, status: Int32) async {
        defer { dispatchedExport = nil }
        if (status == 0 || status == 1), let location = job.publishedLocation { completeExport(job, at: location) }
        else {
            let lines = await helper.recentOutput(for: job.folder(in: exportStorage))
            let detail = lines.suffix(3).joined(separator: "\n")
            setExport(job, state: .failed, failure: detail.isEmpty ? "Export exited with status \(status)." : detail)
        }
    }

    private func completeExport(_ job: QueuedExport, at location: URL) {
        do {
            try ExportInfo.remember(location, for: job.run)
            try FileManager.default.removeItem(at: job.folder(in: exportStorage))
            exports.removeAll { $0.id == job.id }
            exportRevision[job.run, default: 0] += 1
            sounds.play(.exportComplete)
        } catch { setExport(job, state: .failed, failure: error.localizedDescription) }
    }
}
