import Foundation

/// A library of demo runs covering every scenario, grouped into three projects.
///
/// `RunContracts.swift` does not define how runs are grouped into projects, so the library uses one subfolder per
/// project, each holding run folders: `<library>/<project>/<run>/`.
public enum DemoLibrary {
    /// The runs of the library. Seeds derive from `seed`, so a different seed gives different curves.
    public static func specs(seed: UInt64 = 1) -> [DemoRunSpec] {
        let runs: [(String, String, DemoScenario)] = [
            ("canonical-walk", "baseline-walk", .passed),
            ("canonical-walk", "wider-network", .training),
            ("canonical-walk", "low-learning-rate", .paused),
            ("canonical-walk", "short-horizon", .stopped),
            ("robustness", "turning-and-commands", .passed),
            ("robustness", "push-recovery", .failed),
            ("robustness", "friction-sweep", .recovering),
            ("robustness", "heavy-backpack", .preparing),
            ("stress-tests", "long-run-100k", .long),
            ("stress-tests", "helper-crash", .torn),
        ]
        return runs.enumerated().map { index, run in
            DemoRunSpec(name: run.1, project: run.0, scenario: run.2, seed: seed &* 1_000 &+ UInt64(index) &+ 1)
        }
    }

    /// Writes the library into `folder`. Returns a summary per run.
    @discardableResult
    public static func write(to folder: URL, seed: UInt64 = 1, writer: DemoRunWriter = DemoRunWriter()) throws -> [DemoRunSummary] {
        try specs(seed: seed).map { spec in
            try writer.write(spec, to: folder.appendingPathComponent(spec.project, isDirectory: true)
                .appendingPathComponent(spec.name, isDirectory: true))
        }
    }
}
