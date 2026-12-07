import Foundation
import Testing
@testable import NeuralBipedKit

/// Each natural-motion reward term on the tiny biped, in a state set by hand, against a hand-computed value.
@Suite struct MotionRewardTermTests {
    static let base = RewardTerm.legacyCount
    static let g = 9.81
    static let speedScale = (9.81 * TinyBiped.legLength).squareRoot()
    static let dt = 0.01 // 0.005 s physics step × 2

    /// A reset tiny biped with `weights` on, standing exactly on its feet.
    static func instance(_ weights: [RewardTerm: Double], walking: Bool = true,
                         speed: Double = 1) throws -> (BipedVectorEnvironment, EnvironmentInstance) {
        var configuration = TinyBiped.configuration(weights, walking: walking)
        configuration.commands.forwardVelocity = speed...speed
        let env = try TinyBiped.environment(configuration)
        env.reset(seed: 1, into: StepBuffers(environmentCount: 1, observationCount: env.observationCount))
        return (env, env.instance(0))
    }

    static func evaluate(_ instance: EnvironmentInstance) -> [Double] {
        instance.data.forward()
        let root = instance.rootKinematics()
        instance.computeMotionTerms(root: root, velocityWorld: root.toWorld(root.linearVelocityLocal))
        return Array(instance.rawTerms[base...])
    }

    static func value(_ terms: [Double], _ term: RewardTerm) -> Double {
        terms[(RewardTerm.allCases.firstIndex(of: term) ?? 0) - base]
    }

    @Test func footContactSlipAndScuffScaleWithFootSpeed() throws {
        let (_, instance) = try Self.instance([.footContactSlip: 1, .footScuff: 1])
        instance.data.qvel[0] = 0.5 // the whole body slides at 0.5 m/s
        instance.footInContact = [true, true]
        var terms = Self.evaluate(instance)
        #expect(abs(Self.value(terms, .footContactSlip) + 0.5 / Self.speedScale) < 1e-9)
        #expect(Self.value(terms, .footScuff) == 0)
        // The same feet skimming at ground height without contact: lowness 1.
        instance.footInContact = [false, false]
        terms = Self.evaluate(instance)
        #expect(abs(Self.value(terms, .footScuff) + 0.5 / Self.speedScale) < 1e-6)
        #expect(Self.value(terms, .footContactSlip) == 0)
    }

    @Test func swingClearancePeaksAtTargetHeightAtMidSwing() throws {
        let (_, instance) = try Self.instance([.swingFootClearance: 1, .footScuff: 1])
        let target = 0.08 * TinyBiped.legLength
        instance.data.qpos[2] += target
        instance.data.qvel[0] = 0.5
        instance.footInContact = [false, false]
        let clock = BipedEnvironmentConfiguration.GaitClock()
        let frequency = MotionMath.strideFrequency(speed: 1, legLength: TinyBiped.legLength, gravity: Self.g, clock: clock)
        let stance = MotionMath.stanceFraction(speed: 1, legLength: TinyBiped.legLength, gravity: Self.g, clock: clock)
        let swing = (1 - stance) / frequency
        instance.footAirTime = [swing / 2, swing / 2]
        var terms = Self.evaluate(instance)
        #expect(abs(Self.value(terms, .swingFootClearance) - 1) < 1e-9)
        #expect(Self.value(terms, .footScuff) == 0) // above half the target
        // One clearance-width higher: exp(-1); at the start of swing: 0.
        instance.data.qpos[2] += 0.5 * target
        terms = Self.evaluate(instance)
        #expect(abs(Self.value(terms, .swingFootClearance) - exp(-1)) < 1e-9)
        instance.footAirTime = [0, 0]
        terms = Self.evaluate(instance)
        #expect(Self.value(terms, .swingFootClearance) == 0)
    }

    @Test func footImpactPenalisesDownwardSpeedAtTouchdown() throws {
        let (_, instance) = try Self.instance([.footImpact: 1])
        instance.footInContact = [true, true]
        instance.motion.footWasInContact = [false, false]
        instance.motion.footPreviousVerticalSpeed = [-0.6, 0.2] // the second foot was moving up
        let terms = Self.evaluate(instance)
        let expected = -(0.6 / Self.speedScale) * (0.6 / Self.speedScale) / 2
        #expect(abs(Self.value(terms, .footImpact) - expected) < 1e-12)
        // Already in contact: no touchdown, no penalty.
        #expect(Self.value(Self.evaluate(instance), .footImpact) == 0)
    }

    @Test func stepTimingSymmetryComparesAlternateStepDurations() throws {
        let (_, instance) = try Self.instance([.stepTimingSymmetry: 1])
        func step(_ count: Int, _ contact: [Bool]) -> Double {
            instance.stepCount = count
            instance.footInContact = contact
            return Self.value(Self.evaluate(instance), .stepTimingSymmetry)
        }
        #expect(step(5, [false, false]) == 0)
        #expect(step(10, [true, false]) == 0) // left down; no step durations yet
        #expect(step(40, [true, true]) == 0) // right down 30 steps later; left duration unknown
        #expect(step(50, [false, true]) == 0) // left lifts
        // Left down at 60: left step 20, right step 30 → -((20 - 30) / 50)² = -0.04.
        #expect(abs(step(60, [true, true]) + 0.04) < 1e-12)
    }

    @Test func doubleFlightOnlyAtWalkingCommands() throws {
        let (_, walk) = try Self.instance([.doubleFlight: 1], speed: 1) // Fr = 1 / (g · 0.5) = 0.20
        walk.footInContact = [false, false]
        #expect(Self.value(Self.evaluate(walk), .doubleFlight) == -1)
        walk.footInContact = [false, true]
        #expect(Self.value(Self.evaluate(walk), .doubleFlight) == 0)
        let (_, run) = try Self.instance([.doubleFlight: 1], speed: 2) // Fr = 0.82
        run.footInContact = [false, false]
        #expect(Self.value(Self.evaluate(run), .doubleFlight) == 0)
        let (_, stand) = try Self.instance([.doubleFlight: 1], walking: false)
        stand.footInContact = [false, false]
        #expect(Self.value(Self.evaluate(stand), .doubleFlight) == -1)
    }

    @Test func angularMomentumOfARigidSpinMatchesTheInertia() throws {
        let (_, instance) = try Self.instance([.angularMomentum: 1])
        let omega = 2.0
        instance.data.qvel[5] = omega // spin about the vertical, joints still
        instance.data.forward()
        // Independent whole-body Izz about the centre of mass from the bodies' inertias and positions.
        let m = instance.model.pointer.pointee, d = instance.data.pointer.pointee
        var mass = 0.0, com = SIMD3<Double>.zero
        for body in 1..<instance.model.bodyCount {
            mass += m.body_mass[body]
            com += m.body_mass[body] * SIMD3(d.xipos[3 * body], d.xipos[3 * body + 1], d.xipos[3 * body + 2])
        }
        com /= mass
        var izz = 0.0
        for body in 1..<instance.model.bodyCount {
            for k in 0..<3 { izz += d.ximat[9 * body + 6 + k] * d.ximat[9 * body + 6 + k] * m.body_inertia[3 * body + k] }
            let dx = d.xipos[3 * body] - com.x, dy = d.xipos[3 * body + 1] - com.y
            izz += m.body_mass[body] * (dx * dx + dy * dy)
        }
        let scale = TinyBiped.mass * TinyBiped.legLength * Self.speedScale
        let expected = -2 * (izz * omega) * (izz * omega) / (scale * scale) // vertical weight 2
        let terms = Self.evaluate(instance)
        #expect(abs(Self.value(terms, .angularMomentum) - expected) < 1e-9 * abs(expected))
        #expect(expected < 0)
    }

    @Test func upperBodyStabilityPenalisesAccelerationAndTilt() throws {
        let (_, instance) = try Self.instance([.upperBodyStability: 1])
        instance.motion.previousUpVelocity = SIMD3(1, 0, 0) // stopped from 1 m/s in one control step
        var terms = Self.evaluate(instance)
        let expected = -(1 / Self.dt) * (1 / Self.dt) / (Self.g * Self.g)
        #expect(abs(Self.value(terms, .upperBodyStability) - expected) < 1e-6)
        // Still, tilted 60° about x: tilt part 1 - cos 60° = 0.5.
        let half = Double.pi / 6
        instance.data.qpos[3] = cos(half)
        instance.data.qpos[4] = sin(half)
        instance.data.qpos[5] = 0
        instance.data.qpos[6] = 0
        terms = Self.evaluate(instance)
        #expect(abs(Self.value(terms, .upperBodyStability) + 0.5) < 1e-9)
    }

    @Test func jointAndActionAccelerationPenalties() throws {
        let (_, instance) = try Self.instance([.jointAcceleration: 1, .actionAcceleration: 1])
        instance.motion.previousJointVelocity = [0, 0]
        instance.data.qvel[6] = 0.3 // left hip
        instance.actionHistory = [1, 0, 0, 0, 1, 0] // newest, previous, before
        let terms = Self.evaluate(instance)
        let normalized = 0.3 * TinyBiped.legLength / (Self.g * Self.dt)
        #expect(abs(Self.value(terms, .jointAcceleration) + normalized * normalized / 2) < 1e-9)
        #expect(Self.value(terms, .actionAcceleration) == -2) // jerk (1 - 0 + 1)² = 4, mean over 2 actions
    }

    @Test func costOfTransportUsesPositivePowerOverWeightAndSpeed() throws {
        let (_, instance) = try Self.instance([.costOfTransport: 1])
        instance.data.ctrl[0] = 0.5
        instance.data.ctrl[1] = 0.5
        instance.data.qvel[6] = 1 // left hip moving with its force: positive power
        instance.data.qvel[7] = -1 // right hip against its force: negative power, not counted
        instance.data.qvel[0] = 2 // root at 2 m/s, above the floor 0.1 √(g L)
        instance.data.forward()
        let force = instance.data.actuatorForce
        #expect(force[0] > 0 && force[1] > 0)
        let expected = -force[0] * 1 / (TinyBiped.mass * Self.g * 2)
        let terms = Self.evaluate(instance)
        #expect(abs(Self.value(terms, .costOfTransport) - expected) < 1e-9)
    }

    @Test func termsWithZeroWeightStayZero() throws {
        let (_, instance) = try Self.instance([.footImpact: 1])
        instance.data.qvel[0] = 0.5
        instance.data.qvel[5] = 3
        instance.footInContact = [false, false]
        let terms = Self.evaluate(instance)
        #expect(terms.allSatisfy { $0 == 0 })
    }
}
