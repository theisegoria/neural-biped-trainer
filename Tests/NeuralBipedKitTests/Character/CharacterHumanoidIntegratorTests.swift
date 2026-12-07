import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// Semi-implicit Euler against `implicitfast` at 120, 240 and 500 Hz for the realistic humanoid: standing, the
/// chest push, the heel-to-toe roll, the energy drift of a passive drop, and the cost of a step. Prints the table;
/// asserts the recommended defaults.
@Suite struct CharacterHumanoidIntegratorTests {
    struct Row {
        var damping: HumanoidOptions.ServoDamping
        var integrator: SimulationOptions.Integrator
        var hertz: Int
        var standDrift: Double
        var standStable: Bool
        var push: CharacterHumanoidRealisticTests.PushResult
        var rollTravel: Double
        var rollJump: Double
        var rollStable: Bool
        var energyDrift: Double
        var microsecondsPerStep: Double

        var pushPasses: Bool {
            push.stable && push.tilt < 6 && push.forward < 0.06 && push.back > -0.04 && push.finalTilt < 2 && push.feet < 0.005
        }
    }

    static func world(_ integrator: SimulationOptions.Integrator, _ hertz: Int) -> SimulationOptions {
        var world = SimulationOptions.realistic
        world.integrator = integrator
        world.timestep = 1 / Double(hertz)
        return world
    }

    /// Five seconds of standing: the largest pelvis height change, and whether the state stayed finite and quiet.
    static func stand(_ options: HumanoidOptions, world: SimulationOptions) throws -> (Double, Bool, Double) {
        let sim = try CharacterSimulation(try CharacterDescription.humanoid(options), options: world)
        try sim.pose()
        sim.holdDefaultPose()
        let start = try sim.position("pelvis").z
        var drift = 0.0
        let steps = Int(5 / world.timestep)
        var elapsed = Duration.zero
        for step in 0..<steps {
            let before = ContinuousClock.now
            sim.data.step()
            if step >= steps / 2 { elapsed += ContinuousClock.now - before }
            drift = max(drift, abs(try sim.position("pelvis").z - start))
        }
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        return (drift, sim.data.hasFiniteState && !sim.data.hasInstabilityWarning,
                seconds * 1e6 / Double(steps - steps / 2))
    }

    /// Free flight with every dissipative or actuated force switched off (contacts, limits, damping, actuators):
    /// joints spinning at up to 2 rad/s for one second. The relative change of total energy measures the
    /// integrator alone.
    static func energyDrift(_ options: HumanoidOptions, world: SimulationOptions) throws -> Double {
        let sim = try CharacterSimulation(try CharacterDescription.humanoid(options), options: world)
        let m = sim.model.pointer
        m.pointee.opt.disableflags |= Int32(mjDSBL_CONTACT.rawValue | mjDSBL_LIMIT.rawValue | mjDSBL_DAMPER.rawValue
            | mjDSBL_ACTUATION.rawValue)
        m.pointee.opt.enableflags |= Int32(mjENBL_ENERGY.rawValue)
        try sim.pose()
        sim.data.qpos[2] += 2
        for dof in 6..<sim.model.velocityCount { sim.data.qvel[dof] = dof % 2 == 0 ? 2 : -1.5 }
        sim.data.forward()
        func energy() -> Double { sim.data.pointer.pointee.energy.0 + sim.data.pointer.pointee.energy.1 }
        let start = energy(), kinetic = sim.data.pointer.pointee.energy.1
        for _ in 0..<Int(1 / world.timestep) { sim.data.step() }
        sim.data.forward()
        return (energy() - start) / kinetic
    }

    @Test func compareIntegratorsAndTimesteps() throws {
        var rows: [Row] = []
        for damping in [HumanoidOptions.ServoDamping.actuator, .passive] {
            var options = HumanoidOptions.realistic
            options.servoDamping = damping
            for integrator in [SimulationOptions.Integrator.euler, .implicitFast] {
                for hertz in [120, 240, 500] {
                    let world = Self.world(integrator, hertz)
                    let (drift, stable, cost) = try Self.stand(options, world: world)
                    let push = try CharacterHumanoidRealisticTests.push(options, world: world)
                    let roll = try HumanoidRealism.roll(try CharacterDescription.humanoid(options), options: world)
                    let pressure = roll.samples.map(\.pressure)
                    let jump = zip(pressure, pressure.dropFirst()).map { abs($1 - $0) }.max() ?? 0
                    rows.append(Row(damping: damping, integrator: integrator, hertz: hertz, standDrift: drift,
                                    standStable: stable, push: push,
                                    rollTravel: ((pressure.max() ?? 0) - (pressure.min() ?? 0)) / roll.foot.length,
                                    rollJump: jump / roll.foot.length, rollStable: roll.stable,
                                    energyDrift: try Self.energyDrift(options, world: world), microsecondsPerStep: cost))
                }
            }
        }
        print("damping   integrator   Hz  stand drift   push (tilt, CoM back…fwd, feet)        roll (travel, jump)  energy  µs/step  µs/sim s")
        for row in rows {
            print(String(format: "%-9@ %-12@ %3d  %6.2f mm %@  %@ %5.1f° %6.3f…%5.3f m %6.1f mm  %4.0f%% %4.1f%% %@  %+5.0f%%  %6.1f  %7.0f",
                         row.damping.rawValue, row.integrator.rawValue, row.hertz, row.standDrift * 1000, row.standStable ? "ok" : "UNSTABLE",
                         row.pushPasses ? "pass" : "FAIL", row.push.tilt, row.push.back, row.push.forward,
                         row.push.feet * 1000, row.rollTravel * 100, row.rollJump * 100, row.rollStable ? "ok" : "UNSTABLE",
                         row.energyDrift * 100, row.microsecondsPerStep, row.microsecondsPerStep * Double(row.hertz)))
        }
        // The realistic preset (servo damping in the actuators) holds on implicitfast at every rate.
        for row in rows where row.integrator == .implicitFast && row.damping == .actuator {
            #expect(row.standStable && row.standDrift < 0.003, "implicitfast \(row.hertz) Hz stand")
            #expect(row.pushPasses, "implicitfast \(row.hertz) Hz push")
            #expect(row.rollStable && row.rollTravel > 0.6, "implicitfast \(row.hertz) Hz roll")
        }
    }
}
