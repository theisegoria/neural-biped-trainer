import Foundation
import Testing
@testable import NeuralBipedKit

extension DemoTests {
    @Suite struct DemoRunWriterTests {
        struct Decoded {
            var status: RunStatus
            var metrics: [MetricsRecord]
            var interventions: [InterventionRecord]
            var evaluations: [String: EvaluationReport]
            var log: String
        }

        static func decode(_ run: URL) throws -> Decoded {
            let status = try FormatsJSON.read(RunStatus.self, from: RunLayout.url(RunLayout.status, in: run))
            _ = try FormatsJSON.read(DemoRunConfiguration.self, from: RunLayout.url(RunLayout.configuration, in: run))
            let metrics = try MetricsLog<MetricsRecord>.read(RunLayout.url(RunLayout.metrics, in: run))
            let interventions = try MetricsLog<InterventionRecord>.read(RunLayout.url(RunLayout.interventions, in: run))
            var evaluations: [String: EvaluationReport] = [:]
            let folder = RunLayout.url(RunLayout.evaluations, in: run)
            for name in (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [] {
                evaluations[name] = try FormatsJSON.read(EvaluationReport.self, from: folder.appendingPathComponent(name))
            }
            let log = try String(contentsOf: RunLayout.url(RunLayout.log, in: run), encoding: .utf8)
            return Decoded(status: status, metrics: metrics, interventions: interventions, evaluations: evaluations, log: log)
        }

        @Test(arguments: DemoScenario.allCases.filter { $0 != .long })
        func scenarioFilesDecode(_ scenario: DemoScenario) throws {
            let root = try DemoTests.temporaryFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            let run = root.appendingPathComponent(scenario.rawValue)
            let summary = try DemoRunWriter().write(DemoRunSpec(name: scenario.rawValue, project: "test", scenario: scenario, seed: 11), to: run)
            let d = try Self.decode(run)
            #expect(d.status.state == summary.state)
            #expect(d.metrics.count == summary.metricsLines)
            #expect(d.interventions.count == summary.interventions)
            #expect(d.log.contains("demo data"))
            #expect(d.metrics.enumerated().allSatisfy { $0.offset == $0.element.updateIndex })

            switch scenario {
            case .passed:
                #expect(d.status.state == .finished && d.status.health == .healthy)
                #expect(d.evaluations["latest.json"]?.passed == true)
                #expect(d.interventions.contains { $0.action == "rollback" })
                let returns: [Double] = d.metrics.map(\.meanReturn)
                let early: Double = returns.prefix(50).reduce(0, +) / 50
                let late: Double = returns.suffix(50).reduce(0, +) / 50
                #expect(late > early + 300)
                let finalLength: Double = d.metrics.last?.meanEpisodeLength ?? 0
                #expect(finalLength > 900)
                // Each supervisor learning-rate change shows in the next record.
                for i in d.interventions where i.action == "lower-learning-rate" || i.action == "rollback" {
                    let before = d.metrics[i.updateIndex].learningRate, after = d.metrics[i.updateIndex + 1].learningRate
                    #expect(after == before / 2)
                }
                // A rollback leaves a visible dip in return.
                let rollback = try #require(d.interventions.first { $0.action == "rollback" })
                #expect(d.metrics[rollback.updateIndex].policyLoss.isNaN)
                let k = rollback.updateIndex
                let before: Double = returns[(k - 5)..<k].reduce(0, +) / 5
                let after: Double = returns[(k + 1)...(k + 5)].reduce(0, +) / 5
                #expect(after < before - 20)
                // Evaluation scores rise.
                let scores: [Int] = d.evaluations.filter { $0.key != "latest.json" }.sorted { $0.key < $1.key }
                    .map { $0.value.scenarios.filter(\.passed).count }
                #expect(scores.count == 12 && scores.last! > scores.first!)
            case .training:
                #expect(d.status.state == .training && d.status.health == .watching && d.status.progress < 1)
            case .paused:
                #expect(d.status.state == .paused)
            case .failed:
                #expect(d.status.state == .failed && d.status.health == .failing)
                #expect(d.interventions.filter { $0.action == "rollback" }.count == 3)
                #expect(d.interventions.last?.action == "stop-run")
                #expect(d.status.message?.contains("critic") == true)
            case .stopped:
                #expect(d.status.state == .stopped && d.status.message?.contains("Stopped by the user") == true)
            case .preparing:
                #expect(d.status.state == .preparing && d.metrics.isEmpty && d.evaluations.isEmpty)
                #expect(!FileManager.default.fileExists(atPath: RunLayout.url(RunLayout.recording, in: run).path))
            case .recovering:
                #expect(d.status.health == .recovering)
                #expect(d.interventions.last?.action == "rollback")
                #expect(d.metrics.last?.policyLoss.isNaN == true)
            case .torn:
                for name in [RunLayout.metrics, RunLayout.interventions] {
                    let bytes = try Data(contentsOf: RunLayout.url(name, in: run))
                    #expect(bytes.last != 0x0A, "\(name) should end with a torn line")
                    let tail = bytes.split(separator: 0x0A).last.map { Data($0) } ?? Data()
                    #expect((try? JSONSerialization.jsonObject(with: tail)) == nil)
                }
                // Opening the log for appending repairs it, as the helper would on restart.
                let copy = root.appendingPathComponent("repaired.jsonl")
                try FileManager.default.copyItem(at: RunLayout.url(RunLayout.metrics, in: run), to: copy)
                _ = try MetricsLog<MetricsRecord>(url: copy)
                #expect(try MetricsLog<MetricsRecord>.read(copy).count == d.metrics.count)
                #expect(try Data(contentsOf: copy).last == 0x0A)
            case .long:
                break
            }

            if scenario != .preparing {
                let (header, packets) = try DemoRecording.read(RunLayout.url(RunLayout.recording, in: run))
                #expect(packets.count == summary.recordingFrames && packets.count == 600)
                #expect(packets.allSatisfy { $0.bodyCount == header.bodyNames.count })
            }
        }

        @Test func outputIsDeterministic() throws {
            let root = try DemoTests.temporaryFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            for scenario in [DemoScenario.passed, .torn, .failed] {
                let spec = DemoRunSpec(name: "same", project: "test", scenario: scenario, seed: 5)
                let a = root.appendingPathComponent("\(scenario)-a"), b = root.appendingPathComponent("\(scenario)-b")
                try DemoRunWriter().write(spec, to: a)
                try DemoRunWriter(referenceDate: Date()).write(spec, to: b)
                let names = try FileManager.default.subpathsOfDirectory(atPath: a.path).sorted()
                #expect(names == (try FileManager.default.subpathsOfDirectory(atPath: b.path).sorted()))
                for name in names {
                    var isDirectory: ObjCBool = false
                    FileManager.default.fileExists(atPath: a.appendingPathComponent(name).path, isDirectory: &isDirectory)
                    guard !isDirectory.boolValue else { continue }
                    #expect(try Data(contentsOf: a.appendingPathComponent(name)) == Data(contentsOf: b.appendingPathComponent(name)),
                            "\(scenario)/\(name) differs")
                }
            }
            let other = root.appendingPathComponent("other")
            try DemoRunWriter().write(DemoRunSpec(name: "same", project: "test", scenario: .passed, seed: 6), to: other)
            #expect(try Data(contentsOf: RunLayout.url(RunLayout.metrics, in: other))
                        != Data(contentsOf: RunLayout.url(RunLayout.metrics, in: root.appendingPathComponent("passed-a"))))
        }

        @Test func longRunIsWrittenInReasonableTime() throws {
            let root = try DemoTests.temporaryFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            let run = root.appendingPathComponent("long")
            let clock = ContinuousClock()
            let elapsed = try clock.measure {
                try DemoRunWriter().write(DemoRunSpec(name: "long", project: "test", scenario: .long, seed: 2), to: run)
            }
            print("100k-line demo run written in \(elapsed)")
            #expect(elapsed < .seconds(60))
            let d = try Self.decode(run)
            #expect(d.metrics.count == 100_000)
            #expect(d.status.state == .finished)
            #expect(d.evaluations.count == 21)
        }

        @Test func libraryCoversEveryScenarioInProjectFolders() throws {
            let specs = DemoLibrary.specs()
            #expect(Set(specs.map(\.scenario)) == Set(DemoScenario.allCases))
            #expect(Set(specs.map(\.project)).count == 3)
            #expect(Set(specs.map { "\($0.project)/\($0.name)" }).count == specs.count)
            #expect(Set(specs.map(\.seed)).count == specs.count)
        }
    }
}
