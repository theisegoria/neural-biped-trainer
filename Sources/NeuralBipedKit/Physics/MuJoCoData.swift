import CMuJoCo
import Foundation

/// MuJoCo's warning kinds (`mjtWarning`). A warning is counted in the data; the bad-state ones also make MuJoCo
/// reset the data to the default pose.
public enum MuJoCoWarning: Int, CaseIterable, Sendable {
    case inertia = 0, contactFull, constraintFull, badPosition, badVelocity, badAcceleration, badControl

    /// Warnings after which the simulation state can no longer be trusted.
    public static let instability: [MuJoCoWarning] =
        [.contactFull, .constraintFull, .badPosition, .badVelocity, .badAcceleration, .badControl]
}

/// The simulation state of one model (`mjData`), freed when the wrapper is released. Keeps its model alive.
///
/// Concurrency rule: as for `MuJoCoModel`, a data belongs to one thread at a time and is not `Sendable`. Stepping a
/// data reads its model, so the model must not be written while any of its datas is stepping.
///
/// The buffer accessors return views straight into MuJoCo's memory, without copying. They are valid until the data
/// is released; their contents change on every step.
public final class MuJoCoData {
    public let model: MuJoCoModel
    /// The underlying data. Valid for the wrapper's lifetime.
    public let pointer: UnsafeMutablePointer<mjData>

    public init(model: MuJoCoModel) throws {
        guard let data = mj_makeData(model.pointer) else {
            throw BipedError("MuJoCo could not allocate simulation data (out of memory).")
        }
        self.model = model
        pointer = data
    }

    deinit { mj_deleteData(pointer) }

    private var m: UnsafeMutablePointer<mjModel> { model.pointer }

    // MARK: Simulation

    /// Resets to the model's default state (`qpos0`, zero velocity, zero controls and forces).
    public func reset() { mj_resetData(m, pointer) }

    /// Computes every derived quantity (kinematics, contacts, forces, accelerations) without advancing time.
    public func forward() { mj_forward(m, pointer) }

    /// Advances one physics step.
    public func step() { mj_step(m, pointer) }

    /// First half of a step: positions, velocities, contacts and sensors for the current state. After it, the
    /// kinematic buffers describe the current state; set controls and applied forces, then call `step2()`.
    public func step1() { mj_step1(m, pointer) }

    /// Second half of a step: actuation, accelerations and integration. `step1(); step2()` equals `step()` for the
    /// Euler and implicit integrators.
    public func step2() { mj_step2(m, pointer) }

    /// Simulation time in seconds.
    public var time: Double {
        get { pointer.pointee.time }
        set { pointer.pointee.time = newValue }
    }

    // MARK: State and inputs

    public var qpos: UnsafeMutableBufferPointer<Double> { .init(start: pointer.pointee.qpos, count: model.positionCount) }
    public var qvel: UnsafeMutableBufferPointer<Double> { .init(start: pointer.pointee.qvel, count: model.velocityCount) }
    public var ctrl: UnsafeMutableBufferPointer<Double> { .init(start: pointer.pointee.ctrl, count: model.actuatorCount) }
    /// Applied Cartesian force and torque per body, `[fx fy fz tx ty tz]` in world coordinates at the body's centre of
    /// mass (`nbody x 6`).
    public var xfrcApplied: UnsafeMutableBufferPointer<Double> {
        .init(start: pointer.pointee.xfrc_applied, count: model.bodyCount * 6)
    }

    // MARK: Derived quantities

    /// Body frame positions (`nbody x 3`).
    public var bodyPositions: UnsafeBufferPointer<Double> { .init(start: pointer.pointee.xpos, count: model.bodyCount * 3) }
    /// Body frame orientations as quaternions `w x y z` (`nbody x 4`).
    public var bodyOrientations: UnsafeBufferPointer<Double> { .init(start: pointer.pointee.xquat, count: model.bodyCount * 4) }
    /// Body frame rotation matrices, row-major, local to world (`nbody x 9`).
    public var bodyRotations: UnsafeBufferPointer<Double> { .init(start: pointer.pointee.xmat, count: model.bodyCount * 9) }
    /// Centre of mass of each body's subtree (`nbody x 3`); entry 0 is the whole model's.
    public var subtreeCentersOfMass: UnsafeBufferPointer<Double> {
        .init(start: pointer.pointee.subtree_com, count: model.bodyCount * 3)
    }
    /// Force output of each actuator, indexed through `actuator_outadr`.
    public var actuatorForce: UnsafeBufferPointer<Double> {
        .init(start: pointer.pointee.actuator_force, count: Int(model.pointer.pointee.nout))
    }
    /// The contacts found by the last collision pass.
    public var contacts: UnsafeBufferPointer<mjContact> { .init(start: pointer.pointee.contact, count: Int(pointer.pointee.ncon)) }
    public var sensorData: UnsafeBufferPointer<Double> { .init(start: pointer.pointee.sensordata, count: model.sensorDataCount) }

    /// The 6D velocity `[angular, linear]` of a body at its frame origin, in the body's frame (`local`) or world axes.
    public func bodyVelocity(_ body: Int, local: Bool, into result: UnsafeMutablePointer<Double>) {
        mj_objectVelocity(m, pointer, Int32(mjOBJ_BODY.rawValue), Int32(body), result, local ? 1 : 0)
    }

    // MARK: Health

    /// How many times a warning has been raised since the data was made or the warnings were cleared.
    public func warningCount(_ warning: MuJoCoWarning) -> Int {
        withUnsafeMutablePointer(to: &pointer.pointee.warning) { tuple in
            tuple.withMemoryRebound(to: mjWarningStat.self, capacity: Int(mjNWARNING.rawValue)) {
                Int($0[warning.rawValue].number)
            }
        }
    }

    /// True if any of `MuJoCoWarning.instability` has been raised since the last `clearWarnings()`.
    public var hasInstabilityWarning: Bool {
        withUnsafeMutablePointer(to: &pointer.pointee.warning) { tuple in
            tuple.withMemoryRebound(to: mjWarningStat.self, capacity: Int(mjNWARNING.rawValue)) { stats in
                MuJoCoWarning.instability.contains { stats[$0.rawValue].number > 0 }
            }
        }
    }

    /// Zeroes every warning counter.
    public func clearWarnings() {
        withUnsafeMutablePointer(to: &pointer.pointee.warning) { tuple in
            tuple.withMemoryRebound(to: mjWarningStat.self, capacity: Int(mjNWARNING.rawValue)) { stats in
                for index in 0..<Int(mjNWARNING.rawValue) { stats[index] = mjWarningStat() }
            }
        }
    }

    /// True if every position and velocity is finite.
    public var hasFiniteState: Bool {
        qpos.allSatisfy(\.isFinite) && qvel.allSatisfy(\.isFinite)
    }
}
