import Foundation

/// Finds heel-strike and toe-off events in per-step foot contact forces.
///
/// Contact is decided with hysteresis on the normal force as a fraction of body weight (on above `onFraction`, off
/// below `offFraction`), then cleaned of flicker: gaps and contacts shorter than `minimumPhase` natural times
/// (`sqrt(L / g)`, at least two control steps) inside the trace are removed, gaps first. A heel strike is a swing
/// becoming a contact; a toe-off is the reverse. Nothing here assumes a humanoid: any character with two feet works.
public struct GaitEventDetector: Codable, Sendable, Equatable {
    /// Contact starts when the normal force rises above this fraction of body weight.
    public var onFraction: Double
    /// Contact ends when the normal force falls below this fraction of body weight.
    public var offFraction: Double
    /// Contacts and gaps shorter than this many natural times `sqrt(L / g)` are flicker.
    public var minimumPhase: Double

    public init(onFraction: Double = 0.04, offFraction: Double = 0.015, minimumPhase: Double = 0.15) {
        self.onFraction = onFraction
        self.offFraction = offFraction
        self.minimumPhase = minimumPhase
    }

    /// The shortest contact or gap, in control steps, that is not flicker.
    func minimumFrames(scales: GaitScales, timestep: Double) -> Int {
        guard timestep > 0 else { return 2 }
        let frames = (minimumPhase * scales.time / timestep).rounded()
        return frames.isFinite ? max(2, Int(frames)) : 2
    }

    /// Cleaned contact states for one foot's normal-force series.
    public func contactStates(forces: [Double], scales: GaitScales, timestep: Double) -> [Bool] {
        guard !forces.isEmpty else { return [] }
        let on = onFraction * scales.weight, off = offFraction * scales.weight
        var state = forces[0] > 0.5 * (on + off)
        var states = [Bool](repeating: false, count: forces.count)
        for (i, force) in forces.enumerated() {
            if state, force < off { state = false } else if !state, force > on { state = true }
            states[i] = state
        }
        let minimum = minimumFrames(scales: scales, timestep: timestep)
        Self.removeShortRuns(of: false, in: &states, shorterThan: minimum)
        Self.removeShortRuns(of: true, in: &states, shorterThan: minimum)
        return states
    }

    /// Flips interior runs of `value` shorter than `length` frames; runs touching either end are kept.
    static func removeShortRuns(of value: Bool, in states: inout [Bool], shorterThan length: Int) {
        var start = 0
        while start < states.count {
            var end = start
            while end < states.count, states[end] == states[start] { end += 1 }
            if states[start] == value, start > 0, end < states.count, end - start < length {
                for i in start..<end { states[i] = !value }
            }
            start = end
        }
    }

    /// Samples whose phase from toe-off to touchdown is in [1/3, 2/3].
    /// Round both edges inward. A five-frame swing contributes offsets 2 and 3.
    static func middleThird(from toeOff: Int, to touchdown: Int) -> ClosedRange<Int>? {
        let length = touchdown - toeOff
        guard length >= 3 else { return nil }
        let inset = (length + 2) / 3
        return (toeOff + inset)...(touchdown - inset)
    }

    /// A simultaneous landing has no leading foot. Keep its individual
    /// strikes for stride and support statistics, but neither adjacent
    /// interval has an unambiguous step side. Never bridge across it.
    static func alternatingSteps(_ strikes: [(foot: Int, frame: Int)],
                                 elapsed: (Int, Int) -> Double) -> [GaitEvents.Step] {
        let ordered = strikes.sorted { $0.frame < $1.frame }
        var steps: [GaitEvents.Step] = []
        var previous: (foot: Int, frame: Int)?
        for (i, current) in ordered.enumerated() {
            if (i > 0 && ordered[i-1].frame == current.frame) ||
               (i+1 < ordered.count && ordered[i+1].frame == current.frame) {
                previous = nil
                continue
            }
            if let previous, previous.foot != current.foot {
                let seconds = elapsed(previous.frame, current.frame)
                if seconds.isFinite && seconds > 0 {
                    steps.append(.init(foot: current.foot, otherFoot: previous.foot,
                                       frame: current.frame, seconds: seconds))
                }
            }
            previous = current
        }
        return steps
    }

    /// Events of `trace` from frame `startFrame` on (earlier frames still decide the contact state).
    public func detect(_ trace: GaitTrace, scales: GaitScales, startFrame: Int = 0) -> GaitEvents {
        let frames = trace.frames
        let footCount = frames.first?.feet.count ?? 0
        var events = GaitEvents(footCount: footCount)
        guard footCount > 0, !frames.isEmpty else { return events }
        let start = min(max(startFrame, 0), frames.count)
        events.contact = (0..<footCount).map { foot in
            contactStates(forces: frames.map { $0.feet.count > foot ? $0.feet[foot].normalForce : 0 }, scales: scales,
                          timestep: trace.timestep)
        }
        for foot in 0..<footCount {
            let contact = events.contact[foot]
            let lower = max(start, 1)
            guard lower < contact.count else { continue }
            for i in lower..<contact.count where contact[i] != contact[i - 1] {
                if contact[i] { events.heelStrikes[foot].append(i) } else { events.toeOffs[foot].append(i) }
            }
        }
        let time = { (i: Int) in frames[i].time }
        for foot in 0..<footCount {
            let strikes = events.heelStrikes[foot], offs = events.toeOffs[foot]
            for (a, b) in zip(strikes, strikes.dropFirst()) {
                events.strides[foot].append(.init(startFrame: a, endFrame: b, start: time(a), end: time(b)))
            }
            for strike in strikes {
                if let off = offs.first(where: { $0 > strike }) {
                    events.stances[foot].append(.init(startFrame: strike, endFrame: off, start: time(strike), end: time(off)))
                }
            }
            for off in offs {
                if let strike = strikes.first(where: { $0 > off }) {
                    events.swings[foot].append(.init(startFrame: off, endFrame: strike, start: time(off), end: time(strike)))
                }
            }
        }
        // Steps: consecutive heel strikes of different feet.
        var strikes: [(foot: Int, frame: Int)] = []
        for foot in 0..<footCount {
            for frame in events.heelStrikes[foot] { strikes.append((foot: foot, frame: frame)) }
        }
        events.steps = Self.alternatingSteps(strikes) { time($1) - time($0) }
        // Support fractions over the analysed frames (flight) and between the first and last heel strike (double support).
        let dt = trace.timestep
        if start < frames.count, footCount >= 2 {
            for i in start..<frames.count {
                let down = events.contact.reduce(0) { $0 + ($1[i] ? 1 : 0) }
                events.analysedSeconds += dt
                if down == 0 { events.flightSeconds += dt }
            }
            if let first = events.heelStrikes.compactMap(\.first).min(),
               let last = events.heelStrikes.compactMap(\.last).max(), last > first {
                for i in first..<last {
                    let down = events.contact.reduce(0) { $0 + ($1[i] ? 1 : 0) }
                    events.windowSeconds += dt
                    if down >= 2 { events.doubleSupportSeconds += dt }
                }
            }
        }
        return events
    }
}

/// The gait events of one episode and the intervals between them.
public struct GaitEvents: Sendable, Equatable {
    /// A time interval between two frames.
    public struct Interval: Sendable, Equatable {
        public var startFrame: Int
        public var endFrame: Int
        public var start: Double
        public var end: Double
        public var duration: Double { end - start }
    }

    /// Consecutive single-foot landings on opposite sides, separated by positive time.
    public struct Step: Sendable, Equatable {
        public var foot: Int
        public var otherFoot: Int
        public var frame: Int
        public var seconds: Double
    }

    /// Cleaned contact state per foot per frame.
    public var contact: [[Bool]]
    /// Heel-strike frames per foot.
    public var heelStrikes: [[Int]]
    /// Toe-off frames per foot.
    public var toeOffs: [[Int]]
    /// Heel strike to the next heel strike of the same foot.
    public var strides: [[Interval]]
    /// Heel strike to the following toe-off.
    public var stances: [[Interval]]
    /// Toe-off to the following heel strike.
    public var swings: [[Interval]]
    public var steps: [Step]
    /// Seconds analysed (from the start frame to the end).
    public var analysedSeconds = 0.0
    /// Seconds of the analysed frames with no foot down.
    public var flightSeconds = 0.0
    /// Seconds from the first heel strike to the last one.
    public var windowSeconds = 0.0
    /// Seconds of that window with both feet down.
    public var doubleSupportSeconds = 0.0

    init(footCount: Int) {
        contact = Array(repeating: [], count: footCount)
        heelStrikes = Array(repeating: [], count: footCount)
        toeOffs = Array(repeating: [], count: footCount)
        strides = Array(repeating: [], count: footCount)
        stances = Array(repeating: [], count: footCount)
        swings = Array(repeating: [], count: footCount)
        steps = []
    }

    /// Complete strides over every foot.
    public var strideCount: Int { strides.reduce(0) { $0 + $1.count } }
}
