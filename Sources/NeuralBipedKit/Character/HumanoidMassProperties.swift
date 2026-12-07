import Foundation

/// A solid piece of a body: its mass, centre and principal moments about that centre, in the body frame.
struct HumanoidMassElement {
    var mass: Double
    var center: SIMD3<Double>
    var inertia: SIMD3<Double>

    /// A uniform solid capsule whose axis is the body-frame axis `axis` (0 = x, 1 = y, 2 = z), with cylinder length
    /// `length` between the hemisphere centres.
    static func capsule(mass: Double, radius r: Double, length h: Double, axis: Int,
                        center: SIMD3<Double>) -> HumanoidMassElement {
        let cylinder = Double.pi * r * r * h, sphere = 4.0 / 3.0 * Double.pi * r * r * r
        let mc = mass * cylinder / (cylinder + sphere), ms = mass - mc
        let axial = mc * r * r / 2 + ms * 2 * r * r / 5
        let transverse = mc * (r * r / 4 + h * h / 12) + ms * (2 * r * r / 5 + h * h / 4 + 3 * h * r / 8)
        var inertia = SIMD3(repeating: transverse)
        inertia[axis] = axial
        return HumanoidMassElement(mass: mass, center: center, inertia: inertia)
    }

    /// A uniform solid box with the given half extents.
    static func box(mass: Double, halfExtents e: SIMD3<Double>, center: SIMD3<Double>) -> HumanoidMassElement {
        let s = 4 * e * e
        return HumanoidMassElement(mass: mass, center: center,
                                   inertia: mass / 12 * SIMD3(s.y + s.z, s.x + s.z, s.x + s.y))
    }

    /// A uniform solid sphere.
    static func sphere(mass: Double, radius r: Double, center: SIMD3<Double>) -> HumanoidMassElement {
        HumanoidMassElement(mass: mass, center: center, inertia: SIMD3(repeating: 0.4 * mass * r * r))
    }

    /// The same element with its centre moved to `center` (the anthropometric centre of mass) and its moments kept.
    func centered(at center: SIMD3<Double>) -> HumanoidMassElement {
        HumanoidMassElement(mass: mass, center: center, inertia: inertia)
    }

    /// Combines axis-aligned elements into one body inertial: total mass, combined centre of mass, and moments
    /// about it by the parallel-axis theorem. Every element is aligned with the body axes; products of inertia, which
    /// only offsets along two axes at once would create (the skeleton never combines such elements), are dropped.
    static func inertial(of elements: [HumanoidMassElement]) -> CharacterDescription.Inertial {
        let mass = elements.reduce(0) { $0 + $1.mass }
        let com = elements.reduce(SIMD3<Double>.zero) { $0 + $1.mass * $1.center } / mass
        var inertia = SIMD3<Double>.zero
        for element in elements {
            let d = element.center - com
            let s = d * d
            let shift = SIMD3(s.y + s.z, s.x + s.z, s.x + s.y)
            inertia += element.inertia + element.mass * shift
        }
        return CharacterDescription.Inertial(mass: mass, centerOfMass: com, diagonalInertia: inertia)
    }
}
