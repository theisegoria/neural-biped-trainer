import CMuJoCo
import Foundation

/// The natural-motion options resolved against a character: scales, per-joint muscle constants and per-foot standing
/// heights. Shared read-only by every environment. Inactive (and empty) for the default configuration.
struct NaturalMotionSettings: Sendable {
    /// Whether anything natural-motion is on: a new reward term with a non-zero weight, the gait clock or muscle
    /// actuation. When false the step path is exactly the original one.
    let isActive: Bool
    /// Which new terms have a non-zero weight.
    let on: TermSwitches
    let shaping: BipedEnvironmentConfiguration.MotionShaping
    let clock: BipedEnvironmentConfiguration.GaitClock?
    let muscle: BipedEnvironmentConfiguration.MuscleActuation?
    /// Leg length `L`: the nominal root height.
    let legLength: Double
    /// `√(g L)`.
    let speedScale: Double
    /// `m g` of the unrandomised character.
    let weight: Double
    /// Target swing clearance in metres.
    let clearanceTarget: Double
    /// Low-pass coefficient per control step, or nil without the filter.
    let lowPassAlpha: Double?
    /// Whether the step measures foot contact forces (for `gaitPhaseContact` under a gait clock).
    let measuresFootLoads: Bool
    /// Per actuated joint: peak servo force in each direction (magnitudes) and maximum speed.
    let peakPositive: [Double]
    let peakNegative: [Double]
    let maximumSpeed: [Double]
    /// Per foot: the foot body's origin height above the ground in the default standing pose.
    let footRestHeight: [Double]
    let upBody: Int
    let upAxis: SIMD3<Double>

    init(model: MuJoCoModel, roles: CharacterRoles, topology: CharacterTopology,
         configuration: BipedEnvironmentConfiguration, weights: [Double], controlTimestep: Double,
         gravity: Double) throws {
        let m = model.pointer.pointee
        on = TermSwitches(weights: weights)
        shaping = configuration.motionShaping ?? .init()
        clock = configuration.gaitClock
        muscle = configuration.muscleActuation
        isActive = on.any || clock != nil || muscle != nil
        measuresFootLoads = on.gaitPhaseContact && clock != nil
        legLength = topology.nominalHeight
        speedScale = (gravity * legLength).squareRoot()
        weight = topology.totalMass * gravity
        clearanceTarget = shaping.swingClearance * legLength
        lowPassAlpha = muscle?.lowPassCutoffHertz.map {
            MotionMath.lowPassCoefficient(cutoff: $0, timestep: controlTimestep)
        }

        var peakPositive: [Double] = [], peakNegative: [Double] = [], maximumSpeed: [Double] = []
        if let muscle {
            var overrides: [Int: Double] = [:]
            for (name, speed) in muscle.maximumSpeeds {
                overrides[try model.requireID(of: .joint, named: name)] = speed
            }
            for (actuator, joint) in topology.actuatedJoints.enumerated() {
                if m.actuator_forcelimited[actuator] {
                    peakPositive.append(max(m.actuator_forcerange[2 * actuator + 1], 0))
                    peakNegative.append(max(-m.actuator_forcerange[2 * actuator], 0))
                } else {
                    // No force limit: the force a full-range target error would ask for.
                    let kp = m.actuator_gainprm[Int(mjNGAIN) * actuator]
                    let nominal = kp * 0.5 * (joint.upper - joint.lower)
                    peakPositive.append(nominal)
                    peakNegative.append(nominal)
                }
                let jointID = Int(m.actuator_trnid[2 * actuator])
                if let speed = overrides[jointID] {
                    maximumSpeed.append(speed)
                } else {
                    let length = max(Self.segmentLength(model: model, body: Int(m.jnt_bodyid[jointID])),
                                     0.02 * topology.nominalHeight)
                    let isSlide = m.jnt_type[jointID] == Int32(mjJNT_SLIDE.rawValue)
                    // Hinges: rad/s from the segment's pendulum rate; slides: m/s from the leg's speed scale.
                    maximumSpeed.append(isSlide ? muscle.maximumSpeedScale * (gravity * topology.nominalHeight).squareRoot()
                                                : muscle.maximumSpeedScale * (gravity / length).squareRoot())
                }
            }
        }
        self.peakPositive = peakPositive
        self.peakNegative = peakNegative
        self.maximumSpeed = maximumSpeed

        footRestHeight = isActive ? try Self.footRestHeights(model: model, topology: topology)
                                  : []

        if let name = roles.upReferenceBody {
            upBody = try model.requireID(of: .body, named: name)
        } else {
            upBody = topology.rootBody
        }
        let axis = roles.upReferenceAxis ?? (upBody == topology.rootBody ? topology.upAxis : SIMD3(0, 0, 1))
        let length = (axis * axis).sum().squareRoot()
        guard length > 1e-9, length.isFinite else {
            throw BipedError("Unsupported character: upReferenceAxis must be a non-zero vector.")
        }
        upAxis = axis / length
    }

    /// Length of the segment a joint on `body` moves: the distance to its farthest child body, or for a leaf body the
    /// farthest extent of its geoms.
    static func segmentLength(model: MuJoCoModel, body: Int) -> Double {
        let m = model.pointer.pointee
        var length = 0.0
        for child in 1..<model.bodyCount where Int(m.body_parentid[child]) == body && child != body {
            let p = m.body_pos + 3 * child
            length = max(length, (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).squareRoot())
        }
        if length > 0 { return length }
        for geom in 0..<model.geomCount where Int(m.geom_bodyid[geom]) == body {
            let p = m.geom_pos + 3 * geom
            length = max(length, (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).squareRoot() + m.geom_rbound[geom])
        }
        return length
    }

    /// Each foot body's origin height above the lowest collision point of the character in the default pose.
    static func footRestHeights(model: MuJoCoModel, topology: CharacterTopology) throws -> [Double] {
        let data = try MuJoCoData(model: model)
        data.reset()
        data.forward()
        let m = model.pointer.pointee, d = data.pointer
        var lowest = Double.infinity
        for geom in topology.characterCollisionGeoms {
            let box = m.geom_aabb + 6 * geom, r = d.pointee.geom_xmat + 9 * geom
            let center = d.pointee.geom_xpos[3 * geom + 2] + r[6] * box[0] + r[7] * box[1] + r[8] * box[2]
            let extent = abs(r[6]) * box[3] + abs(r[7]) * box[4] + abs(r[8]) * box[5]
            lowest = min(lowest, center - extent)
        }
        if !lowest.isFinite { lowest = 0 }
        return topology.footBodies.map { max(d.pointee.xpos[3 * $0 + 2] - lowest, 0) }
    }
}

/// Which natural-motion reward terms have a non-zero weight, as plain flags so the step path does no lookups.
struct TermSwitches: Sendable {
    var costOfTransport = false, actionAcceleration = false, jointAcceleration = false, swingFootClearance = false
    var footScuff = false, footContactSlip = false, footImpact = false, angularMomentum = false
    var upperBodyStability = false, stepTimingSymmetry = false, doubleFlight = false, gaitPhaseContact = false

    /// From weights in `RewardTerm.allCases` order.
    init(weights: [Double]) {
        for (index, term) in RewardTerm.allCases.enumerated() where weights[index] != 0 {
            switch term {
            case .costOfTransport: costOfTransport = true
            case .actionAcceleration: actionAcceleration = true
            case .jointAcceleration: jointAcceleration = true
            case .swingFootClearance: swingFootClearance = true
            case .footScuff: footScuff = true
            case .footContactSlip: footContactSlip = true
            case .footImpact: footImpact = true
            case .angularMomentum: angularMomentum = true
            case .upperBodyStability: upperBodyStability = true
            case .stepTimingSymmetry: stepTimingSymmetry = true
            case .doubleFlight: doubleFlight = true
            case .gaitPhaseContact: gaitPhaseContact = true
            case .linearVelocityTracking, .yawRateTracking, .uprightness, .height, .alive, .actionRate, .jointLimit,
                 .energy, .footSlip, .feetAirTime: break
            }
        }
    }

    /// Whether any natural-motion term is on.
    var any: Bool {
        costOfTransport || actionAcceleration || jointAcceleration || swingFootClearance || footScuff
            || footContactSlip || footImpact || angularMomentum || upperBodyStability || stepTimingSymmetry
            || doubleFlight || gaitPhaseContact
    }

    /// Whether any term needs per-foot kinematics.
    var needsFeet: Bool {
        swingFootClearance || footScuff || footContactSlip || footImpact || stepTimingSymmetry || doubleFlight
            || gaitPhaseContact
    }
}
