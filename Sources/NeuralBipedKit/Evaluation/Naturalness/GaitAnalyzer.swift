import Foundation

/// How gait traces are analysed.
public struct GaitAnalysisOptions: Codable, Sendable, Equatable {
    public var detector: GaitEventDetector
    /// Frames before this many natural times `sqrt(L / g)` are left out (the start from standing; 3.3 is about 1 s
    /// for a 0.9 m leg); they still settle the contact state.
    public var warmup: Double
    /// Jitter cutoff in hertz per `sqrt(g / L)`: 1.9 puts it at about 6 Hz for a 0.9 m leg, above which almost
    /// none of the power of human joint motion lies (Winter, *Biomechanics and Motor Control of Human Movement*,
    /// 4th ed. 2009, ch. 2; from memory, unverified).
    public var jitterCutoff: Double

    public init(detector: GaitEventDetector = GaitEventDetector(), warmup: Double = 3.3, jitterCutoff: Double = 1.9) {
        self.detector = detector
        self.warmup = warmup
        self.jitterCutoff = jitterCutoff
    }
}

/// Computes `GaitMetric` values from the traces of a scenario's episodes. Intervals (strides, steps, stances) are
/// pooled over episodes; time fractions are pooled by time. A metric that cannot be measured (no strides, no
/// steps of one foot, no arms) is left out of the result rather than reported as zero.
public struct GaitAnalyzer: Sendable {
    public var scales: GaitScales
    public var options: GaitAnalysisOptions

    public init(scales: GaitScales, options: GaitAnalysisOptions = GaitAnalysisOptions()) {
        self.scales = scales
        self.options = options
    }

    /// Running sums over the episodes of a scenario.
    private struct Pool {
        var strides = 0
        var strideDurations: [Double] = []
        var strideLengths: [Double] = []
        var dutyRatios: [Double] = []
        var stepLengths: [[Double]] = [[], []]
        var stepTimes: [[Double]] = [[], []]
        var stepWidths: [Double] = []
        var clearances: [Double] = []
        var slips: [Double] = []
        var touchdowns: [Double] = []
        var comRanges: [Double] = []
        var pitchRanges: [Double] = []
        var rollRanges: [Double] = []
        var armRanges: [Double] = []
        var correlation = 0.0
        var correlationWeight = 0.0
        var accelerationSquares = 0.0
        var accelerationSamples = 0
        var work = 0.0
        var distance = 0.0
        var seconds = 0.0
        var flightSeconds = 0.0
        var analysedSeconds = 0.0
        var doubleSupportSeconds = 0.0
        var windowSeconds = 0.0
        var actionPower = GaitSpectrum.Power()
        var torquePower = GaitSpectrum.Power()
        var actionSpectra = 0
        var torqueSpectra = 0
    }

    /// The metric values of `traces`, by metric.
    public func analyze(_ traces: [GaitTrace]) -> [GaitMetric: Double] {
        var pool = Pool()
        for trace in traces { accumulate(trace, into: &pool) }
        return finish(pool)
    }

    /// The metric values keyed by `GaitMetric.key`, for a scenario's metrics dictionary.
    public func metrics(_ traces: [GaitTrace]) -> [String: Double] {
        Dictionary(uniqueKeysWithValues: analyze(traces).map { ($0.key.key, $0.value) })
    }

    private func accumulate(_ trace: GaitTrace, into pool: inout Pool) {
        let frames = trace.frames, dt = trace.timestep
        guard frames.count >= 2, dt > 0, frames.allSatisfy({ $0.feet.count == 2 }) else { return }
        let warmupSeconds = options.warmup * scales.time
        guard let start = frames.firstIndex(where: { $0.time >= warmupSeconds - 1e-9 }),
              start < frames.count - 1 else { return }
        let events = options.detector.detect(trace, scales: scales, startFrame: start)
        let last = frames.count - 1

        // Speed and transport cost use horizontal path length. A turn or
        // reversal can bring the character back to its starting point.
        pool.seconds += frames[last].time - frames[start].time
        for i in (start + 1)...last {
            let step = frames[i].centerOfMass - frames[i - 1].centerOfMass
            pool.distance += hypot(step.x, step.y)
            pool.work += frames[i].positivePower * dt
        }
        pool.flightSeconds += events.flightSeconds
        pool.analysedSeconds += events.analysedSeconds
        pool.doubleSupportSeconds += events.doubleSupportSeconds
        pool.windowSeconds += events.windowSeconds

        // Strides and stances.
        pool.strides += events.strideCount
        for foot in 0..<2 {
            for stride in events.strides[foot] {
                pool.strideDurations.append(stride.duration)
                let p = frames[stride.startFrame].feet[foot].position, q = frames[stride.endFrame].feet[foot].position
                pool.strideLengths.append(((q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y)).squareRoot())
                if let stance = events.stances[foot].first(where: { $0.startFrame == stride.startFrame }),
                   stance.endFrame <= stride.endFrame, stride.duration > 0 {
                    pool.dutyRatios.append(stance.duration / stride.duration)
                }
            }
            for stance in events.stances[foot] {
                var slide = 0.0
                for i in stance.startFrame..<stance.endFrame { slide += frames[i].feet[foot].contactSlipSpeed * dt }
                pool.slips.append(slide)
            }
            // Warmup settles contact state but cannot set the stance height.
            let stanceHeights = (start...last).compactMap { i in
                events.contact[foot][i] ? frames[i].feet[foot].soleHeight : nil
            }
            if let reference = Self.median(stanceHeights) {
                for swing in events.swings[foot] {
                    guard let middle = GaitEventDetector.middleThird(from: swing.startFrame, to: swing.endFrame),
                          let lowest = middle.lazy.map({ frames[$0].feet[foot].soleHeight }).min() else { continue }
                    pool.clearances.append(lowest - reference)
                }
            }
        }

        // Steps.
        for step in events.steps {
            let frame = frames[step.frame]
            let p = frame.feet[step.foot].position, q = frame.feet[step.otherFoot].position
            let d = SIMD2(p.x - q.x, p.y - q.y), h = frame.heading
            pool.stepLengths[step.foot].append(abs((d * h).sum()))
            pool.stepTimes[step.foot].append(step.seconds)
            pool.stepWidths.append(abs(-d.x * h.y + d.y * h.x))
        }
        for foot in 0..<2 {
            // A strike on the first analysed frame has no in-window approach velocity.
            for strike in events.heelStrikes[foot] where strike > start {
                pool.touchdowns.append(max(0, -frames[strike - 1].feet[foot].velocity.z))
            }
        }

        // Within-stride ranges, over the strides of the foot with more of them.
        let reference = events.strides[0].count >= events.strides[1].count ? 0 : 1
        for stride in events.strides[reference] {
            let range = stride.startFrame...stride.endFrame
            func span(_ value: (GaitFrame) -> Double) -> Double {
                let values = range.map { value(frames[$0]) }
                return (values.max() ?? 0) - (values.min() ?? 0)
            }
            pool.comRanges.append(span { $0.centerOfMass.z })
            pool.pitchRanges.append(span { $0.trunkPitch } * 180 / .pi)
            pool.rollRanges.append(span { $0.trunkRoll } * 180 / .pi)
            if frames[range].allSatisfy({ $0.limbs != nil }) {
                let left = span { $0.limbs?.leftShoulder ?? 0 }, right = span { $0.limbs?.rightShoulder ?? 0 }
                pool.armRanges.append(0.5 * (left + right) * 180 / .pi)
            }
        }

        // Arm-leg coordination over the analysed frames.
        let analysed = Array(frames[start...])
        let limbs = analysed.compactMap(\.limbs)
        if limbs.count == analysed.count, limbs.count >= 8 {
            let pairs = [Self.correlation(limbs.map(\.leftShoulder), limbs.map(\.rightHip)),
                         Self.correlation(limbs.map(\.rightShoulder), limbs.map(\.leftHip))].compactMap { $0 }
            if !pairs.isEmpty {
                pool.correlation += pairs.reduce(0, +) / Double(pairs.count) * Double(limbs.count)
                pool.correlationWeight += Double(limbs.count)
            }
        }

        // Head acceleration.
        for i in (start + 1)...last {
            let acceleration = (frames[i].headVelocity - frames[i - 1].headVelocity) / dt
            pool.accelerationSquares += (acceleration * acceleration).sum()
            pool.accelerationSamples += 1
        }

        // Jitter.
        if analysed.count >= 16 {
            let spectrum = GaitSpectrum(count: analysed.count, timestep: dt)
            let cutoff = options.jitterCutoff * scales.frequency
            let actionCount = analysed.map(\.actions.count).min() ?? 0
            if actionCount > 0 { pool.actionSpectra += 1 }
            for channel in 0..<actionCount {
                pool.actionPower.add(spectrum.power(analysed.map { Double($0.actions[channel]) }, cutoff: cutoff))
            }
            let torqueCount = analysed.map(\.torques.count).min() ?? 0
            if torqueCount > 0 { pool.torqueSpectra += 1 }
            for channel in 0..<torqueCount {
                pool.torquePower.add(spectrum.power(analysed.map { $0.torques[channel] }, cutoff: cutoff))
            }
        }
    }

    private func finish(_ pool: Pool) -> [GaitMetric: Double] {
        let L = scales.legLength, g = scales.gravity
        var m: [GaitMetric: Double] = [.strides: Double(pool.strides)]
        if pool.analysedSeconds > 0 { m[.flightFraction] = pool.flightSeconds / pool.analysedSeconds }
        if pool.seconds > 0 {
            let speed = pool.distance / pool.seconds
            m[.froude] = speed * speed / (g * L)
        }
        if pool.distance > 0.05 * L, scales.weight > 0 { m[.costOfTransport] = pool.work / (scales.weight * pool.distance) }
        if let duration = Self.mean(pool.strideDurations), duration > 0 {
            m[.strideFrequency] = 1 / duration / scales.frequency
        }
        m[.strideLength] = Self.mean(pool.strideLengths).map { $0 / L }
        m[.dutyFactor] = Self.mean(pool.dutyRatios)
        if pool.windowSeconds > 0 { m[.doubleSupportFraction] = pool.doubleSupportSeconds / pool.windowSeconds }
        m[.stepLengthAsymmetry] = Self.asymmetry(pool.stepLengths)
        m[.stepTimeAsymmetry] = Self.asymmetry(pool.stepTimes)
        m[.stepWidth] = Self.mean(pool.stepWidths).map { $0 / L }
        m[.swingClearance] = Self.mean(pool.clearances).map { $0 / L }
        m[.stanceSlip] = Self.mean(pool.slips).map { $0 / L }
        m[.touchdownSpeed] = Self.mean(pool.touchdowns).map { $0 / scales.speed }
        m[.comExcursion] = Self.mean(pool.comRanges).map { $0 / L }
        if pool.accelerationSamples > 0 {
            m[.headAcceleration] = (pool.accelerationSquares / Double(pool.accelerationSamples)).squareRoot() / g
        }
        m[.trunkPitchRange] = Self.mean(pool.pitchRanges)
        m[.trunkRollRange] = Self.mean(pool.rollRanges)
        m[.armSwing] = Self.mean(pool.armRanges)
        if pool.correlationWeight > 0 { m[.armLegCoordination] = pool.correlation / pool.correlationWeight }
        if pool.actionSpectra > 0 { m[.actionJitter] = pool.actionPower.highFraction }
        if pool.torqueSpectra > 0 { m[.torqueJitter] = pool.torquePower.highFraction }
        if pool.strideDurations.count >= 3, let mean = Self.mean(pool.strideDurations), mean > 0 {
            let variance = pool.strideDurations.map { ($0 - mean) * ($0 - mean) }.reduce(0, +)
                / Double(pool.strideDurations.count - 1)
            m[.strideTimeVariability] = variance.squareRoot() / mean
        }
        return m.filter { $0.value.isFinite }
    }

    static func mean(_ values: [Double]) -> Double? {
        values.isEmpty ? nil : values.reduce(0, +) / Double(values.count)
    }

    static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted(), mid = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid])
    }

    /// `|mean(a) − mean(b)| / ((mean(a) + mean(b)) / 2)` of two feet's values, or `nil` without both.
    static func asymmetry(_ perFoot: [[Double]]) -> Double? {
        guard perFoot.count == 2, let a = mean(perFoot[0]), let b = mean(perFoot[1]), a + b > 1e-12 else { return nil }
        return abs(a - b) / (0.5 * (a + b))
    }

    /// Pearson correlation, or `nil` when either series is (nearly) constant.
    static func correlation(_ x: [Double], _ y: [Double]) -> Double? {
        guard x.count == y.count, x.count >= 2, let mx = mean(x), let my = mean(y) else { return nil }
        var sxy = 0.0, sxx = 0.0, syy = 0.0
        for (a, b) in zip(x, y) {
            sxy += (a - mx) * (b - my)
            sxx += (a - mx) * (a - mx)
            syy += (b - my) * (b - my)
        }
        let n = Double(x.count)
        guard sxx / n > 1e-8, syy / n > 1e-8 else { return nil }
        return min(1, max(-1, sxy / (sxx * syy).squareRoot()))
    }
}
