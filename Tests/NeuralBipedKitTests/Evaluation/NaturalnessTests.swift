import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct NaturalnessTests {
    static func assess(_ gait: SyntheticGait, humanReference: Bool = true) -> NaturalnessAssessment {
        let criteria = NaturalnessCriteria(scenarios: ["walk"], humanReference: humanReference, analysis: gait.options)
        let metrics = GaitAnalyzer(scales: gait.scales, options: gait.options).metrics([gait.trace()])
        return criteria.assess(scenario: "walk", metrics: metrics)
    }

    @Test func bandsInterpolateByFroudeAndFallOffSmoothly() {
        let band = NaturalnessBand(.dutyFactor, points: [.init(froude: 0.1, lower: 0.6, upper: 0.7),
                                                         .init(froude: 0.3, lower: 0.5, upper: 0.6)],
                                   tolerance: 0.05, humanSpecific: true, source: "test")
        let middle = band.range(atFroude: 0.2)
        #expect(abs(middle.lower - 0.55) < 1e-12 && abs(middle.upper - 0.65) < 1e-12)
        #expect(band.range(atFroude: 0) == (0.6, 0.7) && band.range(atFroude: 1) == (0.5, 0.6))
        #expect(band.range(atFroude: nil) == (0.6, 0.7))
        #expect(band.score(0.6, froude: 0.2) == 1)
        #expect(abs(band.score(0.7, froude: 0.2) - 0.5) < 1e-12, "halves one tolerance outside")
        #expect(abs(band.score(0.45, froude: 0.2) - 1.0 / 16) < 1e-12, "2^-4 at two tolerances")
        #expect(band.score(.nan, froude: 0.2) == 0)
    }

    @Test func everyDefaultBandIsMarkedAndCodable() throws {
        let bands = NaturalnessBand.humanWalking
        #expect(bands.allSatisfy { !$0.verified && $0.source.contains("From memory, unverified") })
        #expect(bands.allSatisfy { GaitMetric(rawValue: $0.metric) != nil && $0.tolerance > 0 })
        #expect(Set(bands.map(\.metric)).count == bands.count)
        let criteria = NaturalnessCriteria(scenarios: ["walk"])
        let decoded = try JSONDecoder().decode(NaturalnessCriteria.self, from: JSONEncoder().encode(criteria))
        #expect(decoded == criteria)
    }

    @Test func aHumanLikeGaitPassesTheGate() {
        let assessment = Self.assess(SyntheticGait())
        #expect(assessment.passed, "\(assessment.failures) \(assessment.rows.filter { $0.status != .inBand })")
        #expect(assessment.score == 1)
        #expect(assessment.rows.allSatisfy { $0.status == .inBand })
        #expect(assessment.summary.hasPrefix("Walks within the reference on every measured metric."))
    }

    @Test func runningBreaksTheFlightLimit() {
        var gait = SyntheticGait()
        gait.dutyFactor = 0.35
        let assessment = Self.assess(gait)
        #expect(!assessment.passed)
        #expect(assessment.failures.contains { $0.hasPrefix("flightFraction") })
        #expect(assessment.row(.dutyFactor)?.status == .below)
        #expect(assessment.summary.contains("flight phases, as in running or hopping"))
        #expect(assessment.summary.contains("little double support"))
    }

    @Test func nonHumanCharactersSkipHumanSpecificBands() {
        var gait = SyntheticGait()
        gait.shoulderAmplitude = 0
        gait.strideTime = 2
        let assessment = Self.assess(gait, humanReference: false)
        let skipped = Set(NaturalnessBand.humanWalking.filter(\.humanSpecific).map(\.metric))
        #expect(assessment.rows.filter { skipped.contains($0.metric) }.allSatisfy { $0.status == .notApplicable && $0.score == nil })
        #expect(assessment.rows.filter { !skipped.contains($0.metric) }.allSatisfy { $0.status == .inBand })
        #expect(assessment.passed && assessment.score == 1)
        #expect(assessment.summary.contains("Human-specific bands were not applied."))
    }

    @Test func summariesDescribeWhatIsOutOfBand() {
        var quick = SyntheticGait()
        quick.strideTime = 2
        quick.shoulderAmplitude = 0
        quick.comAmplitude = 0.011 // keeps the head's acceleration in band at the quicker cadence
        let short = Self.assess(quick)
        #expect(short.row(.strideLength)?.status == .below && short.row(.strideFrequency)?.status == .above)
        #expect(short.row(.armLegCoordination)?.status == .notApplicable, "no arm motion to correlate")
        #expect(short.summary.hasPrefix("Walks with short, quick steps and no arm swing."), "\(short.summary)")

        var limp = SyntheticGait()
        limp.rightOffset = 0.35
        let limping = Self.assess(limp)
        #expect(limping.summary.contains("a limp (uneven step lengths and timing)"))
        #expect(!limping.passed && limping.failures.contains { $0.contains("extreme step-time asymmetry") })

        var shuffle = SyntheticGait()
        shuffle.clearance = 0.002
        shuffle.dutyFactor = 0.75
        shuffle.jitterAmplitude = 0.8
        let shuffling = Self.assess(shuffle)
        #expect(shuffling.summary.contains("a long double-support phase, like a cautious shuffle"))
        #expect(shuffling.summary.contains("feet that barely clear the ground"))
        #expect(shuffling.summary.contains("jittery control"))

        var still = SyntheticGait()
        still.standing = true
        still.speed = 0
        let standing = Self.assess(still)
        #expect(standing.summary.hasPrefix("Takes no complete strides"))
    }

    @Test func gateCountsUnmeasuredMetricsOnlyWithoutStrides() {
        let criteria = NaturalnessCriteria(scenarios: ["walk"])
        let none = criteria.assess(scenario: "walk", metrics: [GaitMetric.strides.key: 0])
        #expect(!none.passed && none.score == 0)
        #expect(none.rows.allSatisfy { $0.status == .notMeasured && $0.score == 0 })
        #expect(none.failures.first == "0 complete strides, needs at least 4")

        // Enough strides and in-band values for all but the arm metrics, which the character cannot show.
        let gait = SyntheticGait()
        var metrics = GaitAnalyzer(scales: gait.scales, options: gait.options).metrics([gait.trace()])
        metrics[GaitMetric.armSwing.key] = nil
        metrics[GaitMetric.armLegCoordination.key] = nil
        let armless = criteria.assess(scenario: "walk", metrics: metrics)
        #expect(armless.passed && armless.score == 1)
        #expect(armless.row(.armSwing)?.status == .notApplicable)

        // The score threshold is a gate of its own.
        var strict = criteria
        strict.minimumScore = 1.01
        #expect(strict.assess(scenario: "walk", metrics: metrics).failures == ["naturalness 1.000, needs 1.010"])
    }

    @Test func limitsCompare() {
        let limit = NaturalnessLimit(.flightFraction, .atMost, 0.05, reason: "test")
        #expect(limit.isMet(by: 0.05) && !limit.isMet(by: 0.06) && !limit.isMet(by: .nan))
        #expect(NaturalnessLimit(.strides, .atLeast, 4, reason: "test").isMet(by: 4))
        #expect(NaturalnessSummary.list(["a"]) == "a" && NaturalnessSummary.list(["a", "b", "c"]) == "a, b and c")
    }
}
