import Foundation
import NeuralBipedKit

/// Reads a library folder into projects and runs. Pure file reading with no state, called off the main thread.
///
/// Layout: `<library>/<project>/<run>/`, where a run folder is any folder holding `run.json` or `status.json`.
/// Run folders directly in the library share one group, separate from real projects.
enum LibraryScanner {
    /// The project name for run folders placed directly in the library.
    static var looseProjectName: String { String(localized: "Unfiled") }

    /// Whether `url` is a run folder.
    static func isRunFolder(_ url: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: RunLayout.url(RunLayout.configuration, in: url).path)
            || fm.fileExists(atPath: RunLayout.url(RunLayout.status, in: url).path)
    }

    /// Every project and run in `root`. Projects with no runs are kept (a new project starts empty); hidden folders
    /// are skipped. A missing library reads as empty.
    static func scan(_ root: URL, now: Date = Date()) -> [ProjectGroup] {
        var projects: [ProjectGroup] = []
        var loose: [URL] = []
        for child in subfolders(of: root) {
            if isRunFolder(child) {
                loose.append(child)
            } else {
                let name = child.lastPathComponent
                let runs = subfolders(of: child).filter(isRunFolder).map { summarize($0, project: name, now: now) }
                projects.append(ProjectGroup(name: name, url: child, runs: runs))
            }
        }
        if !loose.isEmpty {
            // The localized label may already be a folder name. Pick it only
            // after seeing every project, independent of enumeration order.
            let names = Set(projects.map(\.name))
            let base = looseProjectName
            var name = base, suffix = 2
            while names.contains(name) {
                name = "\(base) \(suffix)"
                suffix += 1
            }
            let runs = loose.map { summarize($0, project: name, now: now) }
            projects.append(ProjectGroup(name: name, url: root, runs: runs, isLibraryRoot: true))
        }
        return projects.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// The summary of one run folder, or nil if it no longer is one.
    static func summary(of run: URL, project: String, now: Date = Date()) -> RunSummary? {
        isRunFolder(run) ? summarize(run, project: project, now: now) : nil
    }

    /// Every walk-trials pair folder (`ExperimentPair`) in `root`: directly in the library or inside a project folder.
    /// A pair directly in the library is also listed by `scan` as a project of its `seed-N` runs; one inside a project
    /// is listed only here.
    static func experiments(in root: URL) -> [ExperimentPair] {
        var found: [ExperimentPair] = []
        for child in subfolders(of: root) where !isRunFolder(child) {
            if let pair = ExperimentPair.read(from: child) {
                found.append(pair)
                continue
            }
            let project = child.lastPathComponent
            found += subfolders(of: child).filter { !isRunFolder($0) }.compactMap { ExperimentPair.read(from: $0, project: project) }
        }
        // Check the control against this same scan, including controls in other
        // project folders. Do not follow an external path from comparison.json.
        let pairs = Dictionary(found.map { ($0.url.standardizedFileURL.path, $0) }, uniquingKeysWith: { first, _ in first })
        for index in found.indices {
            guard let comparison = found[index].currentComparison else { continue }
            guard let path = comparison.controlURL?.standardizedFileURL.path, let control = pairs[path] else {
                found[index].comparisonIssue = .controlUnavailable
                continue
            }
            if !comparison.matches(control, side: .control) { found[index].comparisonIssue = .changed }
        }
        return found.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    static func hasRuntimeArtifacts(in run: URL) -> Bool {
        [RunLayout.status, RunLayout.metrics, RunLayout.checkpoints].contains {
            FileManager.default.fileExists(atPath: RunLayout.url($0, in: run).path)
        }
    }

    static func summarize(_ run: URL, project: String, now: Date) -> RunSummary {
        let fm = FileManager.default
        let statusURL = RunLayout.url(RunLayout.status, in: run)
        let configURL = RunLayout.url(RunLayout.configuration, in: run)
        let statusDate = (try? fm.attributesOfItem(atPath: statusURL.path))?[.modificationDate] as? Date
        let configDate = (try? fm.attributesOfItem(atPath: configURL.path))?[.modificationDate] as? Date
        let folderAttributes = try? fm.attributesOfItem(atPath: run.path)
        let created = (folderAttributes?[.creationDate] as? Date) ?? configDate ?? statusDate ?? now
        let status = statusDate == nil ? nil : try? FormatsJSON.read(RunStatus.self, from: statusURL)
        let age = statusDate.map { now.timeIntervalSince($0) }
        let state: RunDisplayState
        if TrainingRun.isReferencePlayback(in: run) { state = .reference }
        else if status == nil && hasRuntimeArtifacts(in: run) { state = .interrupted }
        else { state = RunDisplayState(status: status, statusAge: age) }
        return RunSummary(url: canonical(run), name: run.lastPathComponent, project: project,
                          state: state, status: status, created: created,
                          modified: [statusDate, configDate].compactMap { $0 }.max() ?? created)
    }

    static func subfolders(of url: URL) -> [URL] {
        let keys: [URLResourceKey] = [.isDirectoryKey, .isPackageKey]
        guard let children = try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: keys,
                                                                            options: [.skipsHiddenFiles]) else { return [] }
        return children.filter { child in
            let values = try? child.resourceValues(forKeys: Set(keys))
            return values?.isDirectory == true && values?.isPackage != true
        }
        .map(canonical)
    }

    /// `url` with symbolic links resolved (`/var` becomes `/private/var`), so paths compare equal to the ones FSEvents
    /// reports. Falls back to the standardized path when the item does not exist.
    static func canonical(_ url: URL) -> URL {
        guard let resolved = realpath(url.path, nil) else { return url.standardizedFileURL }
        defer { free(resolved) }
        return URL(fileURLWithPath: String(cString: resolved), isDirectory: url.hasDirectoryPath)
    }
}
