import Foundation
import Testing
@testable import NeuralBipedKit

extension FormatsTests {
    @Suite struct RunRecordsTests {
        static let status = RunStatus(state: .training, progress: 0.25, totalSteps: 2_048_000, updateIndex: 125, elapsedSeconds: 612.5,
                                      samplesPerSecond: 13_950.25, curriculumStage: "assisted-walk", latestEvaluationScore: 0.5,
                                      bestEvaluationScore: 0.625, health: .recovering, message: "Rolled back to update 120.")

        static func metrics(_ update: Int) -> MetricsRecord {
            MetricsRecord(updateIndex: update, totalSteps: 16384 * (update + 1), wallTimeSeconds: Double(update) * 1.5,
                          meanReturn: 12.25, meanEpisodeLength: 480, policyLoss: -0.0125, valueLoss: 0.5, approximateKL: 0.0078125,
                          clipFraction: 0.125, entropy: 1.5, learningRate: 0.0003, gradientNorm: 0.75,
                          rewardTerms: ["upright": 0.875, "forward_velocity": 1.25, "action_rate": -0.0625],
                          collectSamplesPerSecond: 15000, updateSamplesPerSecond: 90000)
        }

        static let intervention = InterventionRecord(timeSeconds: 612.5, updateIndex: 125, signal: "kl-spike", action: "rollback",
                                                     detail: "KL 0.21 exceeded 0.05; restored update 120 with learning rate halved.")

        static let evaluation = EvaluationReport(suite: "robustness", scenarios: [
            .init(name: "push-50N", passed: true, metrics: ["survival": 1, "velocityError": 0.125]),
            .init(name: "ice", passed: false, metrics: ["survival": 0.25], note: "Falls after 3 s."),
        ])

        private func roundTrip<T: Codable & Equatable>(_ value: T) throws -> Data {
            let data = try FormatsJSON.compactEncoder().encode(value)
            #expect(try FormatsJSON.decoder().decode(T.self, from: data) == value)
            #expect(try FormatsJSON.compactEncoder().encode(value) == data)
            return data
        }

        @Test func recordsRoundTripAndMatchGoldenJSON() throws {
            var golden = Data()
            for data in [try roundTrip(Self.status), try roundTrip(Self.metrics(3)), try roundTrip(Self.intervention),
                         try roundTrip(Self.evaluation)] {
                golden.append(data)
                golden.append(0x0A)
            }
            try Goldens.check(golden, against: "formats_run_records.golden.jsonl")
        }

        @Test func keysAreSortedAndSchemaIsPresent() throws {
            let text = String(decoding: try FormatsJSON.compactEncoder().encode(Self.metrics(1)), as: UTF8.self)
            #expect(text.hasPrefix("{\"approximateKL\":"))
            #expect(text.contains("\"rewardTerms\":{\"action_rate\":-0.0625,\"forward_velocity\":1.25,\"upright\":0.875}"))
            #expect(text.contains("\"schema\":\"neural-biped-metrics/1\""))
        }

        @Test func optionalFieldsMayBeAbsentAndUnknownSchemasAreRejected() throws {
            let minimal = RunStatus(state: .preparing, progress: 0, totalSteps: 0, updateIndex: 0, elapsedSeconds: 0, samplesPerSecond: 0)
            let data = try FormatsJSON.compactEncoder().encode(minimal)
            #expect(!String(decoding: data, as: UTF8.self).contains("message"))
            #expect(try FormatsJSON.decoder().decode(RunStatus.self, from: data) == minimal)

            let future = String(decoding: data, as: UTF8.self).replacingOccurrences(of: "neural-biped-run-status/1", with: "neural-biped-run-status/2")
            #expect(throws: DecodingError.self) { try FormatsJSON.decoder().decode(RunStatus.self, from: Data(future.utf8)) }
        }

        @Test func evaluationPassesOnlyWhenEveryScenarioDoes() {
            #expect(!Self.evaluation.passed)
            #expect(EvaluationReport(suite: "nominal", scenarios: [.init(name: "flat", passed: true, metrics: [:])]).passed)
            #expect(!EvaluationReport(suite: "empty", scenarios: []).passed)
        }

        @Test func statusWritesAtomically() throws {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("status.json")
            try FormatsJSON.write(Self.status, to: url)
            try FormatsJSON.write(Self.status, to: url)
            #expect(try FormatsJSON.read(RunStatus.self, from: url) == Self.status)
            #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path) == ["status.json"])
        }

        @Test func nonFiniteValuesSurviveAsStrings() throws {
            var m = Self.metrics(0)
            m.valueLoss = .nan
            m.gradientNorm = .infinity
            let back = try FormatsJSON.decoder().decode(MetricsRecord.self, from: try FormatsJSON.compactEncoder().encode(m))
            #expect(back.valueLoss.isNaN && back.gradientNorm == .infinity)
        }
    }

    @Suite struct MetricsLogTests {
        @Test func appendsLinesAndReadsThemBack() throws {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("metrics.jsonl")
            #expect(try MetricsLog<MetricsRecord>.read(url).isEmpty)
            do {
                let log = try MetricsLog<MetricsRecord>(url: url)
                for i in 0..<5 { try log.append(RunRecordsTests.metrics(i)) }
            }
            do {
                let log = try MetricsLog<MetricsRecord>(url: url)   // reopening appends
                try log.append(RunRecordsTests.metrics(5))
            }
            #expect(try MetricsLog<MetricsRecord>.read(url) == (0..<6).map(RunRecordsTests.metrics))
            let text = try String(contentsOf: url, encoding: .utf8)
            #expect(text.split(separator: "\n").count == 6 && text.hasSuffix("\n"))
        }

        @Test func toleratesATornLastLineAndRepairsItOnReopen() throws {
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("interventions.jsonl")
            do {
                let log = try MetricsLog<InterventionRecord>(url: url)
                try log.append(RunRecordsTests.intervention)
                try log.append(RunRecordsTests.intervention)
            }
            // Simulate a crash part-way through writing a third line.
            let line = try FormatsJSON.compactEncoder().encode(RunRecordsTests.intervention)
            let handle = try FileHandle(forWritingTo: url)
            try handle.seekToEnd()
            try handle.write(contentsOf: line.prefix(line.count / 2))
            try handle.close()

            #expect(try MetricsLog<InterventionRecord>.read(url).count == 2)
            do {
                let log = try MetricsLog<InterventionRecord>(url: url)
                try log.append(RunRecordsTests.intervention)
            }
            #expect(try MetricsLog<InterventionRecord>.read(url) == .init(repeating: RunRecordsTests.intervention, count: 3))
        }

        @Test func aCorruptMiddleLineIsAnError() throws {
            let good = try FormatsJSON.compactEncoder().encode(RunRecordsTests.intervention)
            var data = good + Data("\n{garbage}\n".utf8) + good + Data("\n".utf8)
            #expect(throws: BipedError.self) { try MetricsLog<InterventionRecord>.decode(data) }
            // A complete last line without its newline still counts.
            data = good + Data("\n".utf8) + good
            #expect(try MetricsLog<InterventionRecord>.decode(data).count == 2)
        }
    }
}
