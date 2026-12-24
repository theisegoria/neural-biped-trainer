import Foundation
import simd

/// Matched kinematic measurements, deliberately separate from contact-force,
/// centre-of-mass and torque metrics. Mocap offers none of those signals.
struct ComparableGait {
    struct Frame {
        let pelvis: SIMD3<Double>
        let ankles: [SIMD3<Double>]
        let contacts: [Bool]
        let hipFlexion: [Double]?
    }

    let length: Double
    let gravity: Double
    private var durations = [Double](), excursions = [Double](), slides = [Double](), lifts = [Double]()
    private var times: [[Double]] = [[], []]
    private var travel = 0.0, seconds = 0.0
    private var counts = [0, 0]

    init(length: Double, gravity: Double = 9.81) {
        self.length = length
        self.gravity = gravity
    }

    /// The same detector, durations and ground-relative definitions apply on
    /// both sides. No artificial cycle is closed at a file or episode cut.
    mutating func append(_ frames: [Frame], dt: Double) {
        guard frames.count > 2, length > 0, dt > 0 else { return }
        func horizontal(_ v: SIMD3<Double>) -> Double { hypot(v.x, v.y) }
        let gap = max(1, Int((0.25/dt).rounded()))
        for i in stride(from: 0, to: frames.count-1, by: gap) {
            let j = min(i+gap, frames.count-1)
            travel += horizontal(frames[j].pelvis - frames[i].pelvis)
            seconds += Double(j-i)*dt
        }
        var lastStep: (Int, Int)?
        var steps = [(Int, Int)]()
        for foot in 0..<2 {
            var contact = frames.map { $0.contacts[foot] }
            let minimum = max(2, Int((0.15*sqrt(length/gravity)/dt).rounded()))
            GaitEventDetector.removeShortRuns(of: false, in: &contact, shorterThan: minimum)
            GaitEventDetector.removeShortRuns(of: true, in: &contact, shorterThan: minimum)
            var strike: Int?, off: Int?
            for i in 1..<frames.count where contact[i] != contact[i-1] {
                if contact[i] {
                    steps.append((i,foot))
                    if let strike {
                        counts[foot] += 1
                        durations.append(Double(i-strike)*dt)
                        let flex = frames[strike..<i].compactMap { $0.hipFlexion?[foot] }
                        if flex.count == i-strike, let high = flex.max(), let low = flex.min() {
                            excursions.append(high-low)
                        }
                    }
                    if let off, i-off >= 3 {
                        // Measure the middle third against the interpolated
                        // support heights at lift-off and touchdown. This is
                        // ankle lift, not shoe clearance over an unknown mesh.
                        let y0 = frames[off-1].ankles[foot].z, y1 = frames[i].ankles[foot].z
                        let third = (i-off)/3
                        var low = Double.infinity
                        for j in (off+third)...(i-third) {
                            let base = y0 + (y1-y0)*Double(j-off+1)/Double(i-off+1)
                            low = min(low, frames[j].ankles[foot].z-base)
                        }
                        lifts.append(low/length)
                    }
                    strike = i
                } else {
                    if let strike {
                        var distance = 0.0
                        for j in (strike+1)..<i {
                            distance += horizontal(frames[j].ankles[foot] - frames[j-1].ankles[foot])
                        }
                        slides.append(distance/length)
                    }
                    off = i
                }
            }
        }
        for (frame, side) in steps.sorted(by: { $0.0 < $1.0 }) {
            if let (previous, other) = lastStep, previous < frame, other != side {
                times[side].append(Double(frame-previous)*dt)
            }
            lastStep = (frame,side)
        }
    }

    var metrics: [String: Double] {
        var values = ["gait.measured.leftStrides": Double(counts[0]), "gait.measured.rightStrides": Double(counts[1]),
                      "gait.measured.legMeters": length, "gait.measured.seconds": seconds]
        func mean(_ v: [Double]) -> Double? { v.isEmpty ? nil : v.reduce(0,+)/Double(v.count) }
        if seconds > 0 { values["gait.measured.speed"] = travel/seconds/sqrt(gravity*length) }
        values["gait.measured.strideTime"] = mean(durations).map { $0 * sqrt(gravity/length) }
        values["gait.measured.ankleDrift"] = mean(slides)
        values["gait.measured.ankleLift"] = mean(lifts)
        values["gait.measured.hipRange"] = mean(excursions)
        if let a = mean(times[0]), let b = mean(times[1]) {
            values["gait.measured.stepAsymmetry"] = 2*abs(a-b)/(a+b)
        }
        return values
    }

    mutating func append(_ trace: GaitTrace, scales: GaitScales) {
        guard trace.frames.allSatisfy({ $0.feet.count == 2 && $0.pelvis != nil }) else { return }
        let states = GaitEventDetector().detect(trace, scales: scales).contact
        guard states.count == 2 else { return }
        let frames = trace.frames.enumerated().map { i, f in
            Frame(pelvis: f.pelvis!, ankles: f.feet.map(\.position), contacts: states.map { $0[i] },
                  hipFlexion: f.limbs.map { [$0.leftHip,$0.rightHip] })
        }
        append(frames, dt: trace.timestep)
    }
}

extension ReferencePlayback {
    /// Measurements from the actual source skeleton, before clamping or retargeting.
    public static func measurements(source: URL) throws -> [String: Double] {
        let ref = try MotionReference.read(Data(contentsOf: source, options: .mappedIfSafe))
        guard let left = ref.chains["leftLeg"], let right = ref.chains["rightLeg"] else {
            throw BipedError("Missing leg chains.")
        }
        func xyz(_ row: [Float], _ joint: Int) -> SIMD3<Double> {
            let i = 7*joint
            return .init(Double(row[i]), Double(row[i+1]), Double(row[i+2]))
        }
        func world(_ p: SIMD3<Double>) -> SIMD3<Double> { SIMD3(p.z,-p.x,p.y) }
        let legs = [left,right]
        let length = legs.flatMap { $0.dropFirst() }.map { simd_length(xyz(ref.rest,$0)) }.reduce(0,+)/2
        guard (0.05...5).contains(length) else { throw BipedError("Check the recorded leg length and scale.") }
        var result = ComparableGait(length: length)
        var start = 0
        for end in ref.clipEndExclusive {
            var frames = [ComparableGait.Frame]()
            for i in start..<end {
                let row = ref.poses[i]
                var rotations = [simd_quatd](), points = [SIMD3<Double>]()
                for j in ref.names.indices {
                    let parent = ref.parents[j]
                    let q = MotionReference.rotation(row,j).normalized
                    rotations.append(j == 0 ? q : rotations[parent] * q)
                    points.append(j == 0 ? xyz(row,j) : points[parent]+rotations[parent].act(xyz(row,j)))
                }
                let deltas = ref.rotations(row)
                let hip = legs.map { chain in
                    let q = deltas[chain[0]]
                    let flexion = -2*atan2(q.imag.y,q.real)
                    return atan2(sin(flexion),cos(flexion))
                }
                frames.append(.init(pelvis: world(points[0]), ankles: legs.map { world(points[$0[2]]) },
                                    contacts: [1,2].map { ref.contacts[i] & $0 != 0 }, hipFlexion: hip))
            }
            result.append(frames, dt: 1/Double(ref.fps))
            start = end
        }
        return result.metrics
    }
}
