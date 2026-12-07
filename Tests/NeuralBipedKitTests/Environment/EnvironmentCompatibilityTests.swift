import Foundation
import Testing
@testable import NeuralBipedKit

/// The default configuration must behave bit for bit as it did before the natural-motion options were added. The
/// checksums below were recorded on the commit before those options existed.
@Suite struct EnvironmentCompatibilityTests {
    /// FNV-1a over the bit patterns of a float trace.
    static func checksum(_ values: [Float]) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for value in values {
            var bits = value.bitPattern
            for _ in 0..<4 {
                hash ^= UInt64(bits & 0xff)
                hash = hash &* 0x0000_0100_0000_01b3
                bits >>= 8
            }
        }
        return hash
    }

    static func defaultTrace() throws -> (trace: [Float], terms: [Double]) {
        let env = try Humanoid.environment(count: 3, threads: 2)
        let trace = Humanoid.trace(env, seed: 11, steps: 40)
        var terms: [Double] = []
        for e in 0..<env.environmentCount { terms += env.episodeRewardTermSums(environment: e).prefix(10) }
        return (trace, terms)
    }

    @Test func defaultConfigurationRolloutIsUnchanged() throws {
        let (trace, terms) = try Self.defaultTrace()
        let traceSum = Self.checksum(trace)
        let termSum = Self.checksum(terms.map { Float($0) })
        print("compatibility: trace \(String(traceSum, radix: 16)) terms \(String(termSum, radix: 16)) count \(trace.count)")
        #expect(traceSum == 0x0faa_b60e_b499_63eb)
        #expect(termSum == 0x6085_23c6_0f3b_d940)
    }
}
