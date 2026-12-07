import Foundation
import Testing
@testable import NeuralBipedKit

/// The closed-form pieces against hand-computed values.
@Suite struct MotionMathTests {
    let clock = BipedEnvironmentConfiguration.GaitClock()

    @Test func strideFrequencyFollowsTheFroudeRule() {
        // v = 1 m/s, L = 0.9523 m: Fr = 0.10704, λ = 2.3 · 0.9523 · Fr^0.3 = 1.1204 m, f = v / λ = 0.8926 Hz.
        let f = MotionMath.strideFrequency(speed: 1, legLength: 0.9523, gravity: 9.81, clock: clock)
        #expect(abs(f - 0.8926) < 1e-3)
        // Faster means higher frequency; a longer leg means lower frequency at the same speed.
        #expect(MotionMath.strideFrequency(speed: 2, legLength: 0.9523, gravity: 9.81, clock: clock) > f)
        #expect(MotionMath.strideFrequency(speed: 1, legLength: 1.5, gravity: 9.81, clock: clock) < f)
        // Slow commands sit on the floor 0.6 √(g / L) / 2π.
        let floor = 0.6 * (9.81 / 0.9523).squareRoot() / (2 * .pi)
        #expect(abs(MotionMath.strideFrequency(speed: 0, legLength: 0.9523, gravity: 9.81, clock: clock) - floor) < 1e-12)
        #expect(abs(MotionMath.strideFrequency(speed: 0.01, legLength: 0.9523, gravity: 9.81, clock: clock) - floor) < 1e-12)
    }

    @Test func stanceFractionFallsWithSpeed() {
        #expect(MotionMath.stanceFraction(speed: 0, legLength: 1, gravity: 9.81, clock: clock) == 0.65)
        // Fr = 0.5 at v = √(0.5 g L): stance = 0.65 - 0.2 √0.5 = 0.5086.
        let v = (0.5 * 9.81).squareRoot()
        #expect(abs(MotionMath.stanceFraction(speed: v, legLength: 1, gravity: 9.81, clock: clock) - 0.508579) < 1e-5)
        #expect(MotionMath.stanceFraction(speed: 100, legLength: 1, gravity: 9.81, clock: clock) == 0.35)
    }

    @Test func stanceWindowIsSmoothAndPeriodic() {
        let w = { (phase: Double) in MotionMath.stanceWeight(phase: phase, stance: 0.6, edge: 0.04) }
        #expect(abs(w(0.3) - 0.5 * (1 + tanh(0.3 / 0.04))) < 1e-12) // window centre
        #expect(abs(w(0.0) - 0.5) < 1e-12 && abs(w(0.6) - 0.5) < 1e-12) // edges
        #expect(w(0.8) < 1e-3) // mid-swing
        #expect(abs(w(1.3) - w(0.3)) < 1e-12 && abs(w(-0.2) - w(0.8)) < 1e-12)
        #expect(MotionMath.swingProgress(phase: 0.3, stance: 0.6) == nil)
        #expect(abs((MotionMath.swingProgress(phase: 0.8, stance: 0.6) ?? -1) - 0.5) < 1e-12)
        #expect(MotionMath.phaseContact(stanceWeight: 1, load: 1) == 1)
        #expect(MotionMath.phaseContact(stanceWeight: 0, load: 0) == 1)
        #expect(MotionMath.phaseContact(stanceWeight: 0, load: 2) == -1)
        #expect(MotionMath.phaseContact(stanceWeight: 0.5, load: 1) == 0)
    }

    @Test func torqueFallsToZeroAtMaximumSpeedInTheDirectionOfMotion() {
        let atMax = MotionMath.torqueBounds(speed: 10, maximumSpeed: 10, peakPositive: 50, peakNegative: 40)
        #expect(atMax.upper == 0 && atMax.lower == -40)
        let reverse = MotionMath.torqueBounds(speed: -10, maximumSpeed: 10, peakPositive: 50, peakNegative: 40)
        #expect(reverse.upper == 50 && reverse.lower == 0)
        let half = MotionMath.torqueBounds(speed: 5, maximumSpeed: 10, peakPositive: 50, peakNegative: 40)
        #expect(half.upper == 25 && half.lower == -40)
        let rest = MotionMath.torqueBounds(speed: 0, maximumSpeed: 10, peakPositive: 50, peakNegative: 40)
        #expect(rest.upper == 50 && rest.lower == -40)
        // A servo kp 100, kv 2 at q 0.1, q̇ 1 with bounds ±10: ctrl within [0.1 + (2 - 10)/100, 0.1 + (2 + 10)/100].
        let bounds = (lower: -10.0, upper: 10.0)
        #expect(abs(MotionMath.boundedControl(target: 5, position: 0.1, velocity: 1, kp: 100, kv: 2, bounds: bounds) - 0.22) < 1e-12)
        #expect(abs(MotionMath.boundedControl(target: -5, position: 0.1, velocity: 1, kp: 100, kv: 2, bounds: bounds) - 0.02) < 1e-12)
        #expect(MotionMath.boundedControl(target: 0.15, position: 0.1, velocity: 1, kp: 100, kv: 2, bounds: bounds) == 0.15)
    }

    @Test func lowPassStepResponse() {
        let alpha = MotionMath.lowPassCoefficient(cutoff: 8, timestep: 1.0 / 60)
        #expect(abs(alpha - (1 - exp(-2 * Double.pi * 8 / 60))) < 1e-15)
        var y = 0.0
        for k in 1...10 {
            y += alpha * (1 - y)
            #expect(abs(y - (1 - pow(1 - alpha, Double(k)))) < 1e-12)
        }
        // After one time constant (τ = 1 / (2π f_c)), the response reaches 1 - 1/e.
        let tau = 1 / (2 * Double.pi * 8), dt = tau / 50
        let a = MotionMath.lowPassCoefficient(cutoff: 8, timestep: dt)
        y = 0
        for _ in 0..<50 { y += a * (1 - y) }
        #expect(abs(y - (1 - exp(-1))) < 1e-9)
    }

    @Test func rewardPiecesMatchHandValues() {
        // 70 W positive power, 700 N weight, 0.5 m/s: COT 0.2; below the 1 m/s floor it uses the floor.
        #expect(abs(MotionMath.costOfTransport(positivePower: 70, weight: 700, speed: 0.5, minimumSpeed: 0.1) - 0.2) < 1e-12)
        #expect(abs(MotionMath.costOfTransport(positivePower: 70, weight: 700, speed: 0.5, minimumSpeed: 1) - 0.1) < 1e-12)
        #expect(abs(MotionMath.midSwingWeight(progress: 0.5) - 1) < 1e-12 && MotionMath.midSwingWeight(progress: 0) == 0)
        #expect(MotionMath.clearanceKernel(height: 0.08, target: 0.08, width: 0.04) == 1)
        #expect(abs(MotionMath.clearanceKernel(height: 0.12, target: 0.08, width: 0.04) - exp(-1)) < 1e-12)
        #expect(MotionMath.lowness(height: 0, limit: 0.04) == 1 && MotionMath.lowness(height: 0.02, limit: 0.04) == 0.5)
        #expect(MotionMath.lowness(height: 0.05, limit: 0.04) == 0)
        #expect(abs(MotionMath.timingAsymmetry(0.4, 0.6) - 0.04) < 1e-12 && MotionMath.timingAsymmetry(0.5, 0.5) == 0)
        #expect(MotionMath.froude(speed: 2, legLength: 1, gravity: 4) == 1)
        #expect(MotionMath.wrap(1.25) == 0.25 && MotionMath.wrap(-0.25) == 0.75)
    }
}
