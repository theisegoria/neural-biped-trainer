import NeuralBipedKit
import simd

/// Every body's pose in stage coordinates. Sized once per character and overwritten in place.
struct StagePose: Equatable, Sendable {
    var positions: [SIMD3<Float>]
    var orientations: [simd_quatf]

    init(bodyCount: Int) {
        positions = Array(repeating: .zero, count: bodyCount)
        orientations = Array(repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: bodyCount)
    }

    var bodyCount: Int { positions.count }

    /// Resizes for a new character; a no-op (no allocation) when the count is unchanged.
    mutating func resize(_ bodyCount: Int) {
        guard bodyCount != positions.count else { return }
        self = StagePose(bodyCount: bodyCount)
    }
}

/// Interpolation helpers, shared by the live interpolator and offscreen clip rendering.
enum StageBlend {
    /// Spherical interpolation along the shorter arc; falls back to normalised lerp for nearly equal rotations.
    @inline(__always)
    static func slerp(_ a: simd_quatf, _ b: simd_quatf, _ t: Float) -> simd_quatf {
        var bv = b.vector
        var d = simd_dot(a.vector, bv)
        if d < 0 { bv = -bv; d = -d }
        if d > 0.9995 {
            let v = a.vector + (bv - a.vector) * t
            return simd_quatf(vector: simd_normalize(v))
        }
        let theta = acos(min(d, 1))
        let s = sin(theta)
        let wa = sin((1 - t) * theta) / s, wb = sin(t * theta) / s
        return simd_quatf(vector: a.vector * wa + bv * wb)
    }

    @inline(__always)
    static func lerp(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ t: Float) -> SIMD3<Float> { a + (b - a) * t }

    /// Writes the blend of `a` and `b` at `t` (0 is `a`) into `out`. All three must have the same body count.
    static func blend(_ a: StagePose, _ b: StagePose, _ t: Float, into out: inout StagePose) {
        let n = min(a.bodyCount, b.bodyCount, out.bodyCount)
        for i in 0..<n {
            out.positions[i] = lerp(a.positions[i], b.positions[i], t)
            out.orientations[i] = slerp(a.orientations[i], b.orientations[i], t)
        }
    }
}

/// Turns a stream of frames arriving at 30–60 Hz with jitter into a smooth pose at display rate.
///
/// Frames are kept in a small ring, stamped with their simulation time. A playhead runs a little behind the newest
/// frame — by an adaptive delay of about one arrival interval plus twice the arrival jitter — and the displayed pose
/// is the blend of the two frames around it (position lerp, shortest-arc slerp). The playhead's rate tracks the
/// stream's simulation-to-wall rate and is nudged to hold the delay, and it snaps when it falls too far behind.
/// A frame that goes back in time, skips ahead by more than `maximumTimeGap`, moves any body further than
/// `teleportDistance`, or changes the body count starts afresh: nothing is interpolated across an episode reset.
///
/// `push` and `advance` do not allocate once the ring has been filled for a character.
struct StageInterpolator: Sendable {
    struct Settings: Equatable, Sendable {
        var minimumDelay: Double = 1.0 / 120
        var maximumDelay: Double = 0.2
        /// A body moving further than this between consecutive frames is a teleport, in metres.
        var teleportDistance: Float = 0.6
        /// A forward jump in simulation time larger than this is a discontinuity, in seconds.
        var maximumTimeGap: Double = 0.5
    }

    enum PushResult: Equatable, Sendable {
        /// The frame joined the stream.
        case appended
        /// The frame started a new stream (first frame, reset, teleport or a new body count).
        case discontinuity
        /// The frame repeats the newest one and was dropped.
        case duplicate
        /// The frame's arrays do not match its body count and was dropped.
        case invalid
    }

    private struct Slot: Sendable {
        var time: Double = 0
        var step: UInt64 = 0
        var pose: StagePose
    }

    static let capacity = 16

    var settings: Settings
    /// When false, `sample` shows the newest frame as it is.
    var smoothing = true

    private var slots: [Slot] = []
    private var head = 0
    private(set) var count = 0
    private(set) var bodyCount = 0
    /// Simulation time being shown.
    private(set) var playhead: Double = 0
    /// Current delay behind the newest frame, in wall-clock seconds.
    private(set) var delay: Double
    /// Smoothed wall-clock interval between arrivals.
    private(set) var arrivalInterval: Double = 1.0 / 30
    /// Smoothed absolute deviation of the arrival interval.
    private(set) var arrivalJitter: Double = 0
    /// Smoothed simulation seconds per wall-clock second.
    private(set) var simulationRate: Double = 1
    private var lastArrival: Double?

    init(settings: Settings = Settings()) {
        self.settings = settings
        delay = 1.0 / 30
    }

    /// Simulation time of the newest frame, or nil when empty.
    var newestTime: Double? { count > 0 ? slots[index(count - 1)].time : nil }
    var oldestTime: Double? { count > 0 ? slots[index(0)].time : nil }

    /// The delay the arrival statistics ask for, in wall-clock seconds.
    var targetDelay: Double {
        min(max(arrivalInterval + 2 * arrivalJitter + 0.002, settings.minimumDelay), settings.maximumDelay)
    }

    private func index(_ i: Int) -> Int { (head + i) % Self.capacity }

    /// Forgets every frame (for example when the character changes).
    mutating func reset() {
        count = 0
        head = 0
        lastArrival = nil
    }

    /// Adds a frame that arrived at wall-clock time `arrival` (seconds, any monotonic origin).
    @discardableResult
    mutating func push(_ frame: FramePacket, arrival: Double) -> PushResult {
        let n = frame.bodyCount
        guard frame.bodyPositions.count == 3 * n, frame.bodyOrientations.count == 4 * n else { return .invalid }
        if n != bodyCount || slots.isEmpty {
            bodyCount = n
            slots = (0..<Self.capacity).map { _ in Slot(pose: StagePose(bodyCount: n)) }
            count = 0
            head = 0
        }
        if count > 0 {
            let newest = slots[index(count - 1)]
            if frame.time == newest.time && frame.step == newest.step { return .duplicate }
        }
        let discontinuous = count == 0 || isDiscontinuous(frame)
        if discontinuous {
            count = 0
            head = 0
        } else {
            updateArrivalStatistics(frame: frame, arrival: arrival)
        }
        lastArrival = arrival

        // Write into the next slot in place, overwriting the oldest when full.
        if count == Self.capacity {
            head = (head + 1) % Self.capacity
            count -= 1
        }
        let s = index(count)
        slots[s].time = frame.time
        slots[s].step = frame.step
        for b in 0..<n {
            let (p, q) = StageAxes.bodyPose(positions: frame.bodyPositions, orientations: frame.bodyOrientations, index: b)
            slots[s].pose.positions[b] = p
            slots[s].pose.orientations[b] = q
        }
        count += 1
        if discontinuous { playhead = frame.time }
        return discontinuous ? .discontinuity : .appended
    }

    /// Whether `frame` cannot follow the newest frame smoothly.
    private func isDiscontinuous(_ frame: FramePacket) -> Bool {
        let newest = slots[index(count - 1)]
        let dt = frame.time - newest.time
        if !(dt > 0) || dt > settings.maximumTimeGap || frame.step < newest.step { return true }
        let limit = settings.teleportDistance * settings.teleportDistance
        for b in 0..<bodyCount {
            let p = StageAxes.stage(SIMD3(frame.bodyPositions[3 * b], frame.bodyPositions[3 * b + 1], frame.bodyPositions[3 * b + 2]))
            let d = simd_length_squared(p - newest.pose.positions[b])
            if !(d <= limit) { return true }
        }
        return false
    }

    private mutating func updateArrivalStatistics(frame: FramePacket, arrival: Double) {
        guard let last = lastArrival, let newest = newestTime else { return }
        let interval = arrival - last
        guard interval > 1e-4, interval < 1 else { return }
        let deviation = abs(interval - arrivalInterval)
        arrivalInterval += 0.1 * (interval - arrivalInterval)
        arrivalJitter += 0.1 * (deviation - arrivalJitter)
        let rate = (frame.time - newest) / interval
        if rate.isFinite { simulationRate += 0.1 * (min(max(rate, 0.02), 50) - simulationRate) }
        delay += 0.1 * (targetDelay - delay)
    }

    /// Moves the playhead on by `dt` wall-clock seconds. A paused stage holds its pose.
    mutating func advance(dt: Double, paused: Bool) {
        guard count > 0, !paused, dt > 0, let newest = newestTime, let oldest = oldestTime else { return }
        let delaySim = delay * simulationRate
        let lag = newest - playhead
        let maximumLag = delaySim + max(0.25 * simulationRate, 4 * arrivalInterval * simulationRate)
        if lag > maximumLag || lag < -1e-9 {
            playhead = max(newest - delaySim, oldest)
            return
        }
        // Proportional correction toward the target lag, bounded to ±30 % of the stream rate so speed never jumps.
        let correction = min(max((lag - delaySim) * 4, -0.3 * simulationRate), 0.3 * simulationRate)
        playhead = min(playhead + dt * (simulationRate + correction), newest)
    }

    /// Writes the pose at the playhead into `out` (resized if the body count changed). Returns false when empty.
    @discardableResult
    func sample(into out: inout StagePose) -> Bool {
        guard count > 0 else { return false }
        out.resize(bodyCount)
        let newest = slots[index(count - 1)]
        if !smoothing || count == 1 || playhead >= newest.time {
            copy(newest.pose, into: &out)
            return true
        }
        let oldest = slots[index(0)]
        if playhead <= oldest.time {
            copy(oldest.pose, into: &out)
            return true
        }
        var i = count - 2
        while i > 0, slots[index(i)].time > playhead { i -= 1 }
        let a = slots[index(i)], b = slots[index(i + 1)]
        let span = b.time - a.time
        let t = span > 0 ? Float((playhead - a.time) / span) : 1
        StageBlend.blend(a.pose, b.pose, min(max(t, 0), 1), into: &out)
        return true
    }

    private func copy(_ pose: StagePose, into out: inout StagePose) {
        for i in 0..<min(pose.bodyCount, out.bodyCount) {
            out.positions[i] = pose.positions[i]
            out.orientations[i] = pose.orientations[i]
        }
    }
}
