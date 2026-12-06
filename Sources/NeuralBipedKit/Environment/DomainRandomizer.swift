import CMuJoCo
import Foundation

/// Applies `BipedEnvironmentConfiguration.DomainRandomization` to a per-environment model copy, always starting from
/// the original values so scales do not compound across episodes.
struct DomainRandomizer: Sendable {
    private let bodyMass: [Double]
    private let bodyInertia: [Double]
    private let geomFriction: [Double]
    private let stiffness: [Double]
    private let damping: [Double]
    let ranges: BipedEnvironmentConfiguration.DomainRandomization

    init(original model: MuJoCoModel, ranges: BipedEnvironmentConfiguration.DomainRandomization) {
        let m = model.pointer.pointee
        bodyMass = Array(UnsafeBufferPointer(start: m.body_mass, count: model.bodyCount))
        bodyInertia = Array(UnsafeBufferPointer(start: m.body_inertia, count: model.bodyCount * 3))
        geomFriction = (0..<model.geomCount).map { m.geom_friction[3 * $0] }
        stiffness = (0..<model.actuatorCount).map { m.actuator_gainprm[Int(mjNGAIN) * $0] }
        damping = Array(UnsafeBufferPointer(start: m.dof_damping, count: model.velocityCount))
        self.ranges = ranges
    }

    /// Draws new scales and writes them into `model`, then recomputes the model's derived constants with `data`
    /// (which is left in an arbitrary state; reset it afterwards).
    func apply(to model: MuJoCoModel, data: MuJoCoData, using generator: inout SeededGenerator) {
        let m = model.pointer
        let massScale = Double.random(in: ranges.massScale, using: &generator)
        let frictionScale = Double.random(in: ranges.frictionScale, using: &generator)
        let stiffnessScale = Double.random(in: ranges.stiffnessScale, using: &generator)
        let dampingScale = Double.random(in: ranges.dampingScale, using: &generator)
        for body in bodyMass.indices {
            m.pointee.body_mass[body] = bodyMass[body] * massScale
            for axis in 0..<3 { m.pointee.body_inertia[3 * body + axis] = bodyInertia[3 * body + axis] * massScale }
        }
        for geom in geomFriction.indices { m.pointee.geom_friction[3 * geom] = geomFriction[geom] * frictionScale }
        for actuator in stiffness.indices {
            let kp = stiffness[actuator] * stiffnessScale
            m.pointee.actuator_gainprm[Int(mjNGAIN) * actuator] = kp
            m.pointee.actuator_biasprm[Int(mjNBIAS) * actuator + 1] = -kp
        }
        for dof in damping.indices { m.pointee.dof_damping[dof] = damping[dof] * dampingScale }
        // Masses feed subtree masses and the solver's inverse weights; recompute them.
        mj_setConst(m, data.pointer)
    }
}
