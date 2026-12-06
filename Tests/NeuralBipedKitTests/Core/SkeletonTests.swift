import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// Where the test fixtures are (the reference model the Python builder produced, and golden traces).
enum Fixtures {
    static func url(_ name: String) -> URL {
        Bundle.module.resourceURL!.appendingPathComponent("Fixtures").appendingPathComponent(name)
    }
}

@Suite struct SkeletonTests {
    @Test func muJoCoLoadsAndStepsTheReferenceHumanoid() throws {
        var error = [CChar](repeating: 0, count: 1024)
        let model = try #require(mj_loadXML(Fixtures.url("canonical_humanoid.reference.xml").path, nil, &error, 1024),
                                 "MuJoCo: \(String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))")
        defer { mj_deleteModel(model) }
        #expect(model.pointee.nu == 97)
        #expect(model.pointee.nq == 104)
        let data = try #require(mj_makeData(model))
        defer { mj_deleteData(data) }
        for _ in 0..<100 { mj_step(model, data) }
        #expect(data.pointee.time > 0.8)
        #expect((0..<Int(model.pointee.nq)).allSatisfy { data.pointee.qpos[$0].isFinite })
    }

    @Test func seededGeneratorIsReproducibleAndSplitsDiffer() {
        var a = SeededGenerator(seed: 7), b = SeededGenerator(seed: 7)
        #expect((0..<8).map { _ in a.next() } == (0..<8).map { _ in b.next() })
        var s0 = a.split(0), s1 = a.split(1)
        #expect(s0.next() != s1.next())
        var g = SeededGenerator(seed: 1)
        let samples = (0..<20_000).map { _ in g.nextGaussian() }
        let mean = samples.reduce(0, +) / Float(samples.count)
        let variance = samples.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Float(samples.count)
        #expect(abs(mean) < 0.03 && abs(variance - 1) < 0.05)
    }

    @Test func canonicalBipedResourceIsBundled() throws {
        let url = try #require(NeuralBipedKitResources.canonicalBipedURL)
        #expect(try Data(contentsOf: url).count > 1000)
    }
}
