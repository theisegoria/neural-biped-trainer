import Foundation
import Testing
@testable import NeuralBipedKit

/// Demo run data: run folders in every state, the library, and the scripted-gait recording.
@Suite struct DemoTests {
    /// A fresh temporary folder, removed by the caller.
    static func temporaryFolder() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nbs-demo-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}
