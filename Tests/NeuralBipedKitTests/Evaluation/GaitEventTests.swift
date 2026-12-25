import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct GaitEventTests {
    /// Ten 60-frame strides, analysed from frame 60: heel strikes every 60 frames per foot, the right half a stride
    /// after the left; stance 36 frames, swing 24.
    @Test func cleanWalkingFindsEveryEvent() {
        let gait = SyntheticGait()
        let events = gait.events()
        #expect(events.heelStrikes[0] == Array(stride(from: 60, to: 600, by: 60)))
        #expect(events.heelStrikes[1] == Array(stride(from: 90, to: 600, by: 60)))
        #expect(events.toeOffs[0] == Array(stride(from: 96, to: 600, by: 60)))
        #expect(events.strideCount == 16)
        let T = gait.strideSeconds
        for foot in 0..<2 {
            #expect(events.strides[foot].allSatisfy { abs($0.duration - T) < 1e-9 })
            #expect(events.stances[foot].allSatisfy { abs($0.duration - 0.6 * T) < 1e-9 })
            #expect(events.swings[foot].allSatisfy { abs($0.duration - 0.4 * T) < 1e-9 })
        }
        #expect(events.steps.count == 17)
        #expect(events.steps.allSatisfy { abs($0.seconds - 0.5 * T) < 1e-9 && $0.foot != $0.otherFoot })
        #expect(abs(events.doubleSupportSeconds / events.windowSeconds - 0.2) < 1e-9)
        #expect(events.flightSeconds == 0)
    }

    @Test func flickerIsCleanedAway() {
        var noisy = SyntheticGait()
        noisy.flicker = true
        let clean = SyntheticGait().events(), cleaned = noisy.events()
        // The raw forces do flicker.
        let raw = noisy.trace().frames.map { $0.feet[0].normalForce > 0.04 * noisy.scales.weight }
        let rawStrikes = zip(raw, raw.dropFirst()).filter { !$0 && $1 }.count
        #expect(rawStrikes > 2 * clean.heelStrikes[0].count)
        #expect(cleaned.heelStrikes == clean.heelStrikes)
        #expect(cleaned.toeOffs == clean.toeOffs)
        #expect(cleaned.steps == clean.steps)
    }

    @Test func simultaneousLandingsKeepSupportAndStridesWithoutInventingSteps() {
        var gait = SyntheticGait()
        gait.rightOffset = 0
        let events = gait.events()
        #expect(events.heelStrikes[0] == events.heelStrikes[1])
        #expect(events.strideCount == 16)
        #expect(events.steps.isEmpty)
        #expect(abs(events.doubleSupportSeconds / events.windowSeconds - gait.dutyFactor) < 1e-9)
        let metrics = gait.analyze()
        #expect(metrics[.stepTimeAsymmetry] == nil)
        #expect(metrics[.stepLengthAsymmetry] == nil && metrics[.stepWidth] == nil)
    }

    @Test func mixedLandingsAreMirrorInvariantInSimulationAndReferenceMetrics() throws {
        // Four alternating strikes, a two-foot landing, then three alternating
        // strikes. Both walking stretches have the same ten-frame steps.
        let starts = [[5, 25, 70, 120, 140], [15, 35, 70, 130]]
        var gait = SyntheticGait()
        gait.strides = 3
        for mirror in [false, true] {
            var trace = gait.trace()
            var take = [ComparableGait.Frame]()
            for i in trace.frames.indices {
                let contacts = (0..<2).map { foot in
                    starts[mirror ? 1-foot : foot].contains { i >= $0 && i < $0 + 4 }
                }
                for foot in 0..<2 { trace.frames[i].feet[foot].normalForce = contacts[foot] ? gait.scales.weight : 0 }
                take.append(.init(pelvis: .zero, ankles: [.zero, .zero], contacts: contacts, hipFlexion: nil))
            }
            let events = GaitEventDetector().detect(trace, scales: gait.scales)
            #expect(events.steps.map(\.frame) == [15, 25, 35, 130, 140])
            #expect(events.steps.allSatisfy { abs($0.seconds - 10 * trace.timestep) < 1e-9 })
            #expect(events.strideCount == 7)
            var report = ComparableGait(length: gait.legLength)
            report.append(take, dt: trace.timestep)
            let value = try #require(report.metrics["gait.measured.stepAsymmetry"])
            #expect(abs(value) < 1e-9)
        }
    }

    @Test func runningHasFlightAndAShortStance() {
        var gait = SyntheticGait()
        gait.dutyFactor = 0.35
        let events = gait.events()
        #expect(abs(events.flightSeconds / events.analysedSeconds - 0.3) < 0.01)
        #expect(events.doubleSupportSeconds == 0)
        let m = gait.analyze()
        #expect(abs((m[.dutyFactor] ?? 0) - 0.35) < 1e-9)
        #expect(abs((m[.flightFraction] ?? 0) - 0.3) < 0.01)
        #expect(m[.doubleSupportFraction] == 0)
    }

    @Test func standingHasNoEvents() {
        var gait = SyntheticGait()
        gait.standing = true
        gait.speed = 0
        let events = gait.events()
        #expect(events.heelStrikes == [[], []] && events.toeOffs == [[], []])
        #expect(events.strideCount == 0 && events.steps.isEmpty)
        let m = gait.analyze()
        #expect(m[.strides] == 0)
        #expect(m[.flightFraction] == 0)
        #expect(m[.froude] == 0)
        #expect(m[.strideFrequency] == nil && m[.dutyFactor] == nil && m[.stepTimeAsymmetry] == nil)
        #expect(m[.costOfTransport] == nil, "no distance, no cost of transport")
    }

    /// The right foot lands 40% of a stride after the left instead of 50%: right steps take 0.4 T and left steps
    /// 0.6 T, and step lengths follow, so both asymmetry indices are |0.6 − 0.4| / 0.5 = 0.4.
    @Test func aLimpIsAsymmetric() {
        var gait = SyntheticGait()
        gait.rightOffset = 0.4
        let events = gait.events()
        let T = gait.strideSeconds
        #expect(events.steps.filter { $0.foot == 1 }.allSatisfy { abs($0.seconds - 0.4 * T) < 1e-9 })
        #expect(events.steps.filter { $0.foot == 0 }.allSatisfy { abs($0.seconds - 0.6 * T) < 1e-9 })
        let m = gait.analyze()
        #expect(abs((m[.stepTimeAsymmetry] ?? 0) - 0.4) < 1e-9)
        #expect(abs((m[.stepLengthAsymmetry] ?? 0) - 0.4) < 1e-9)
        #expect(abs((m[.strideFrequency] ?? 0) - 1 / gait.strideTime) < 1e-9, "the stride itself is unchanged")
    }

    @Test func hysteresisHoldsBetweenThresholds() {
        let scales = GaitScales(legLength: 1, mass: 1, gravity: 10)
        let detector = GaitEventDetector(onFraction: 0.4, offFraction: 0.1, minimumPhase: 0)
        // Forces in newtons; weight 10 N, so on above 4 N and off below 1 N. 2 N holds whichever state it finds.
        let forces: [Double] = [0, 2, 5, 5, 2, 2, 0.5, 0.5, 2, 2, 5, 5]
        #expect(detector.contactStates(forces: forces, scales: scales, timestep: 0.01)
                == [false, false, true, true, true, true, false, false, false, false, true, true])
        // Short runs inside the trace are flicker; those at either end are kept.
        var states = [true, false, true, true, false, false, true, true, true, false]
        GaitEventDetector.removeShortRuns(of: false, in: &states, shorterThan: 2)
        #expect(states == [true, true, true, true, false, false, true, true, true, false])
    }
}
